"""Minimal stdlib async JSON-RPC 2.0 stdio client for the Agent Client Protocol (ACP).

Enforces a strict read-only firewall:
- Runs the subprocess inside an empty temporary directory.
- Advertises no client capabilities (no fs/terminal tools).
- Rejects all server->client permission requests and disables any invoked tool capability.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_ALLOWED_UPDATE_KINDS = frozenset({
    "agent_message_chunk",
    "agent_message",
    "message_chunk",
    "text_chunk",
    "content_block_delta",
    "delta",
})


class ACPError(RuntimeError):
    """Raised when an ACP subprocess fails, closes unexpectedly, or returns an RPC error."""


def find_binary(name: str) -> str | None:
    """Resolve an executable from PATH, falling back to ~/.local/bin/<name>."""
    found = shutil.which(name)
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def _extract_block_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        btype = obj.get("type")
        if btype in (None, "text"):
            text = obj.get("text")
            if isinstance(text, str):
                return text
        return ""
    if isinstance(obj, list):
        return "".join(_extract_block_text(item) for item in obj)
    return ""


def _extract_acp_update_text(update: dict[str, Any]) -> str:
    """Extract only assistant message text from an ACP session/update payload."""
    if not isinstance(update, dict):
        return ""
    kind = update.get("sessionUpdate") or update.get("type")
    if kind is not None and kind not in _ALLOWED_UPDATE_KINDS:
        return ""
    if "content" in update:
        text = _extract_block_text(update.get("content"))
        if text:
            return text
    if "delta" in update:
        text = _extract_block_text(update.get("delta"))
        if text:
            return text
    text = update.get("text")
    return text if isinstance(text, str) else ""


def _extract_acp_result_text(result: Any) -> str:
    """Fallback extraction of text from the final session/prompt RPC result."""
    if not isinstance(result, dict):
        return ""
    for key in ("text", "response", "output"):
        val = result.get(key)
        if isinstance(val, str) and val:
            return val
    for key in ("content", "message", "messages"):
        val = result.get(key)
        if isinstance(val, dict):
            if "content" in val:
                txt = _extract_block_text(val.get("content"))
                if txt:
                    return txt
            txt = _extract_block_text(val)
            if txt:
                return txt
        elif isinstance(val, list):
            parts = []
            for item in val:
                if isinstance(item, dict) and "content" in item:
                    parts.append(_extract_block_text(item.get("content")))
                else:
                    parts.append(_extract_block_text(item))
            joined = "".join(parts)
            if joined:
                return joined
    return ""


def _extract_usage_dict(result: Any) -> dict[str, int]:
    if not isinstance(result, dict):
        return {}
    meta = result.get("_meta")
    candidates: list[Any] = [result.get("usage")]
    if isinstance(meta, dict):
        candidates.append(meta.get("usage"))
        ag = meta.get("antigravity")
        if isinstance(ag, dict):
            candidates.append(ag.get("turnUsage"))
    for raw in candidates:
        if not isinstance(raw, dict):
            continue
        in_tok = raw.get("inputTokens")
        if in_tok is None:
            in_tok = raw.get("input_tokens")
        if in_tok is None:
            in_tok = raw.get("promptTokens")
        if in_tok is None:
            in_tok = raw.get("prompt_tokens")
        out_tok = raw.get("outputTokens")
        if out_tok is None:
            out_tok = raw.get("output_tokens")
        if out_tok is None:
            out_tok = raw.get("completionTokens")
        if out_tok is None:
            out_tok = raw.get("completion_tokens")
        usage: dict[str, int] = {}
        if in_tok is not None:
            try:
                usage["input_tokens"] = int(in_tok)
            except (TypeError, ValueError):
                pass
        if out_tok is not None:
            try:
                usage["output_tokens"] = int(out_tok)
            except (TypeError, ValueError):
                pass
        if usage:
            return usage
    return {}


class ACPClient:
    """Async JSON-RPC 2.0 client over stdio for ACP-compatible subscription agents."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
    ):
        if not command:
            raise ACPError("ACP command must not be empty")
        self.command = tuple(command)
        self.timeout = float(timeout)
        self.env = dict(env) if env is not None else None

        self._lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._sandbox_dir: tempfile.TemporaryDirectory[str] | None = None
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=64)
        self._stderr_bytes = 0

        self._next_id = 1
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._session_chunks: dict[str, list[str]] = {}
        self._supports_close = False
        self._closed = False

    def _stderr_summary(self) -> str:
        text = "".join(self._stderr_tail).strip()
        if len(text) > 4096:
            text = text[-4096:]
        return text

    async def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        async with self._lock:
            if self._proc is not None and self._proc.returncode is None:
                return
            await self._cleanup_process()
            self._closed = False

            exe = self.command[0]
            if not os.path.isabs(exe):
                resolved = find_binary(exe)
                if not resolved:
                    raise ACPError(f"ACP binary not found: {exe}")
                resolved_cmd = [resolved, *self.command[1:]]
            else:
                if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
                    raise ACPError(f"ACP binary not executable: {exe}")
                resolved_cmd = list(self.command)

            self._sandbox_dir = tempfile.TemporaryDirectory(prefix="pte_acp_ro_")
            merged_env = os.environ.copy()
            if self.env:
                merged_env.update(self.env)

            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *resolved_cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=self._sandbox_dir.name,
                    env=merged_env,
                    limit=8 * 1024 * 1024,
                )
            except OSError as exc:
                await self._cleanup_process()
                raise ACPError(f"Failed to start ACP process {resolved_cmd[0]}: {exc}") from exc

            self._stdout_task = asyncio.create_task(self._read_stdout())
            self._stderr_task = asyncio.create_task(self._read_stderr())

            try:
                init_res = await self._request(
                    "initialize",
                    {
                        "protocolVersion": 1,
                        "clientCapabilities": {},
                        "clientInfo": {"name": "product-truth-engine", "version": "0.3.0"},
                    },
                    timeout=self.timeout,
                )
            except Exception:
                await self._cleanup_process()
                raise

            caps = init_res.get("agentCapabilities") if isinstance(init_res, dict) else None
            sess_caps = caps.get("sessionCapabilities") if isinstance(caps, dict) else None
            self._supports_close = bool(isinstance(sess_caps, dict) and sess_caps.get("close"))

    async def _write_json(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise ACPError("ACP process is not running")
        line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            try:
                proc.stdin.write(line)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise ACPError(f"Failed writing to ACP stdin: {exc}") from exc

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write_json({"jsonrpc": "2.0", "method": method, "params": params})

    async def _request(self, method: str, params: dict[str, Any], *, timeout: float) -> Any:
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        try:
            await self._write_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(req_id, None)

    def _fail_all_pending(self, reason: str) -> None:
        tail = self._stderr_summary()
        msg = f"{reason}: {tail}" if tail else reason
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(ACPError(msg))
        self._pending.clear()

    async def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                chunk = await proc.stderr.read(1024)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                self._stderr_tail.append(text)
                self._stderr_bytes += len(text)
                while self._stderr_bytes > 4096 and len(self._stderr_tail) > 1:
                    removed = self._stderr_tail.popleft()
                    self._stderr_bytes -= len(removed)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _handle_server_request(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "session/request_permission":
            params = msg.get("params") or {}
            options = params.get("options") if isinstance(params, dict) else None
            reject_id: str | None = None
            if isinstance(options, list):
                for opt in options:
                    if not isinstance(opt, dict):
                        continue
                    kind = str(opt.get("kind") or "").lower()
                    oid = str(opt.get("optionId") or "")
                    if "reject" in kind or "deny" in kind or "reject" in oid.lower() or "deny" in oid.lower():
                        reject_id = oid
                        break
            if reject_id:
                outcome: dict[str, Any] = {"outcome": "selected", "optionId": reject_id}
            else:
                outcome = {"outcome": "cancelled"}
            try:
                await self._write_json({"jsonrpc": "2.0", "id": req_id, "result": {"outcome": outcome}})
            except ACPError:
                pass
            return

        try:
            await self._write_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": f"Capability '{method}' disabled in read-only mode",
                },
            })
        except ACPError:
            pass

    async def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    # Ignore non-JSON banner/log lines emitted on startup.
                    continue
                if not isinstance(msg, dict):
                    continue

                if "method" in msg and msg.get("id") is not None:
                    await self._handle_server_request(msg)
                    continue

                if "method" in msg and msg.get("id") is None:
                    if msg.get("method") == "session/update":
                        params = msg.get("params") or {}
                        if isinstance(params, dict):
                            sid = params.get("sessionId")
                            update = params.get("update")
                            if isinstance(sid, str) and sid in self._session_chunks and isinstance(update, dict):
                                chunk = _extract_acp_update_text(update)
                                if chunk:
                                    self._session_chunks[sid].append(chunk)
                    continue

                msg_id = msg.get("id")
                if msg_id in self._pending:
                    fut = self._pending.pop(msg_id)
                    if not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            detail = err.get("message") if isinstance(err, dict) else str(err)
                            fut.set_exception(ACPError(f"ACP RPC error: {detail}"))
                        else:
                            fut.set_result(msg.get("result"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fail_all_pending(f"ACP stdout reader error ({exc})")
        else:
            self._fail_all_pending("ACP subprocess closed stdout")

    async def prompt(
        self,
        text: str,
        *,
        model: str | None = None,
        timeout: float | None = None,
    ) -> tuple[str, dict[str, int]]:
        await self._ensure_started()
        eff_timeout = float(self.timeout if timeout is None else timeout)
        assert self._sandbox_dir is not None

        sess_res = await self._request(
            "session/new",
            {"cwd": self._sandbox_dir.name, "mcpServers": []},
            timeout=eff_timeout,
        )
        sid = sess_res.get("sessionId") if isinstance(sess_res, dict) else None
        if not isinstance(sid, str) or not sid:
            raise ACPError("ACP session/new did not return a valid sessionId")

        if model:
            try:
                await self._request(
                    "session/set_model",
                    {"sessionId": sid, "modelId": model},
                    timeout=min(eff_timeout, 10.0),
                )
            except ACPError:
                pass

        self._session_chunks[sid] = []
        prompt_res: Any = None
        try:
            try:
                prompt_res = await self._request(
                    "session/prompt",
                    {"sessionId": sid, "prompt": [{"type": "text", "text": text}]},
                    timeout=eff_timeout,
                )
            except asyncio.TimeoutError:
                try:
                    await self._notify("session/cancel", {"sessionId": sid})
                except ACPError:
                    pass
                raise

            chunks = self._session_chunks.get(sid) or []
            out_text = "".join(chunks)
            if not out_text.strip():
                out_text = _extract_acp_result_text(prompt_res)
            usage = _extract_usage_dict(prompt_res)
            return out_text, usage
        finally:
            self._session_chunks.pop(sid, None)
            if self._supports_close:
                try:
                    await self._request("session/close", {"sessionId": sid}, timeout=1.0)
                except (ACPError, asyncio.TimeoutError, Exception):
                    pass

    async def _cleanup_process(self) -> None:
        proc = self._proc
        self._proc = None

        if proc is not None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.returncode is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                    except (asyncio.TimeoutError, ProcessLookupError):
                        pass

        for task in (self._stdout_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._stdout_task = None
        self._stderr_task = None

        self._fail_all_pending("ACP client closed")
        self._session_chunks.clear()

        if self._sandbox_dir is not None:
            try:
                self._sandbox_dir.cleanup()
            except Exception:
                pass
            self._sandbox_dir = None

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        async with self._lock:
            await self._cleanup_process()
