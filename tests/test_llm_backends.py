"""Offline unit and integration tests for LLM backends (HTTP 2026, ACP, CLI, MCP sampling)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import httpx
import pytest

from pte.connectors.base import ConnectorRegistry
from pte.extract import llm as llm_mod
from pte.extract.acp import ACPClient
from pte.extract.llm import (
    MODEL_PRICING,
    PROVIDERS,
    STRICT_OUTPUT_SCHEMA,
    LLMExtractor,
)
from pte.fetch import Fetcher
from pte.guard import evidence_grounded
from pte.models import Anchor, Identifiers, Lead, Page, QueryVariant
from pte.ontology import spec_index
from pte.pipeline import Pipeline, Trace
from pte.policy import DomainPolicy, normalize_domain

SPECS = spec_index("tools/power_tools")

_ENV_KEYS = (
    "PTE_LLM_PROVIDER",
    "PTE_LLM_API_KEY",
    "PTE_LLM_MODEL",
    "PTE_LLM_BASE_URL",
    "PTE_LLM_TIMEOUT",
    "PTE_LLM_COST_INPUT_1M",
    "PTE_LLM_COST_OUTPUT_1M",
    "PTE_ACP_CMD",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
)


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in _ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def _page(
    url: str = "https://maker.example/p",
    text: str = "Bosch GSR 12V-35 FC Professional drill driver. Operating voltage is 12 V.",
    html: str | None = None,
    mime: str = "text/html",
) -> Page:
    return Page(
        url=url,
        final_url=url,
        domain=normalize_domain(url),
        status=200,
        mime=mime,
        text=text,
        html=html,
        fetched_at="2026-09-04T00:00:00Z",
        snapshot="sha256:" + hashlib.sha256((html or text).encode("utf-8")).hexdigest(),
    )


def _anchor() -> Anchor:
    return Anchor(
        brand="Bosch",
        model="GSR 12V-35 FC",
        model_normalized="GSR12V35FC",
        identifiers=Identifiers(),
        category="tools/power_tools",
        variant_axes={},
        canonical_name="Bosch GSR 12V-35 FC",
        confidence=0.9,
    )


# ---------------------------------------------------------------------------
# 1. 2026 defaults, pricing, legacy fallbacks & OpenRouter prefix strip
# ---------------------------------------------------------------------------

def test_pricing_2026_and_openrouter_prefix_strip(monkeypatch: pytest.MonkeyPatch):
    _clear_llm_env(monkeypatch)

    assert PROVIDERS["anthropic"]["default_model"] == "claude-sonnet-5-6"
    assert PROVIDERS["openai"]["default_model"] == "gpt-5.4-mini"
    assert PROVIDERS["gemini"]["default_model"] == "gemini-3.8-flash"
    assert PROVIDERS["openrouter"]["default_model"] == "openai/gpt-5.4-mini"
    assert PROVIDERS["ollama"]["default_model"] == "qwen3:8b"

    # New 2026 pricing entries
    assert MODEL_PRICING["claude-sonnet-5-6"] == (2.00, 10.00)
    assert MODEL_PRICING["gpt-5.4-mini"] == (0.75, 4.50)
    assert MODEL_PRICING["gemini-3.8-flash"] == (0.75, 3.75)
    assert MODEL_PRICING["openai/gpt-5.4-mini"] == (0.75, 4.50)
    assert MODEL_PRICING["qwen3:8b"] == (0.0, 0.0)

    # Legacy fallbacks preserved
    assert MODEL_PRICING["claude-sonnet-4-6"] == (3.00, 15.00)
    assert MODEL_PRICING["gpt-4.1-mini"] == (0.40, 1.60)
    assert MODEL_PRICING["gemini-2.5-flash"] == (0.15, 0.60)

    # OpenRouter prefix strip: "anthropic/claude-haiku-5-5" -> "claude-haiku-5-5" (0.10, 0.50)
    ext = LLMExtractor(provider="openrouter", api_key="k", model="anthropic/claude-haiku-5-5")
    assert "anthropic/claude-haiku-5-5" not in MODEL_PRICING
    cost = ext.estimate_cost(1_000_000, 2_000_000)
    assert cost == pytest.approx(0.10 + 2 * 0.50)

    # Subscription backends always report 0.0 cost
    sub = LLMExtractor(provider="mcp-sampling", sampling_fn=_noop_sampling)
    assert sub.estimate_cost(1_000_000, 1_000_000) == 0.0


async def _noop_sampling(system: str, user: str, max_tokens: int) -> str:
    return "{}"


# ---------------------------------------------------------------------------
# 2. OpenAI GPT-5 reasoning params vs legacy GPT-4.1
# ---------------------------------------------------------------------------

def test_openai_gpt5_uses_max_completion_tokens_without_temperature(monkeypatch: pytest.MonkeyPatch):
    _clear_llm_env(monkeypatch)
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(200, json={
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "function": {
                            "arguments": json.dumps({
                                "is_about_target": True,
                                "claims": [{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V"}],
                            })
                        }
                    }]
                }
            }],
        })

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            e_gpt5 = LLMExtractor(provider="openai", model="gpt-5.4-mini", api_key="k", http_client=client)
            await e_gpt5.extract("Voltage: 12 V", "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])

            e_legacy = LLMExtractor(provider="openai", model="gpt-4.1-mini", api_key="k", http_client=client)
            await e_legacy.extract("Voltage: 12 V", "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])

    asyncio.run(go())
    assert len(seen_payloads) == 2

    gpt5_payload, legacy_payload = seen_payloads
    assert "max_completion_tokens" in gpt5_payload
    assert "max_tokens" not in gpt5_payload
    assert "temperature" not in gpt5_payload

    assert "max_tokens" in legacy_payload
    assert legacy_payload["temperature"] == 0
    assert "max_completion_tokens" not in legacy_payload


# ---------------------------------------------------------------------------
# 3. Autodetect backward compatibility vs auto / auto-sub / none
# ---------------------------------------------------------------------------

def test_autodetect_backward_compat_vs_auto_and_auto_sub(monkeypatch: pytest.MonkeyPatch):
    _clear_llm_env(monkeypatch)

    # Strict backward compat: without env keys, default LLMExtractor() stays disabled
    assert LLMExtractor().available() is False
    assert LLMExtractor().provider is None

    # auto-sub priority order: agy-acp -> claude-cli -> codex-acp -> codex -> gemini-acp
    available_bins: set[str] = {"agy", "claude", "codex", "gemini"}
    monkeypatch.setattr(llm_mod, "find_binary", lambda name: f"/usr/bin/{name}" if name in available_bins else None)

    assert LLMExtractor(provider="auto-sub").provider == "agy-acp"
    available_bins.remove("agy")
    assert LLMExtractor(provider="auto-sub").provider == "claude-cli"
    available_bins.remove("claude")
    assert LLMExtractor(provider="auto-sub").provider == "codex"
    available_bins.remove("codex")
    assert LLMExtractor(provider="auto-sub").provider == "gemini-acp"

    # auto prefers API key over subscription binaries, falls back to auto-sub without keys
    available_bins.update({"agy", "claude"})
    assert LLMExtractor(provider="auto").provider == "agy-acp"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert LLMExtractor(provider="auto").provider == "openai"

    # none explicitly disables even when keys and binaries are available
    disabled = LLMExtractor(provider="none")
    assert disabled.provider is None
    assert disabled.available() is False


# ---------------------------------------------------------------------------
# 4. ACP client lifecycle, streaming chunks, and thought filtering
# ---------------------------------------------------------------------------

def test_acp_client_lifecycle_streaming_and_thought_filtering():
    server_code = r"""
import json, os, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"sessionCapabilities": {"close": True}},
            },
        })
    elif method == "session/new":
        cwd = params.get("cwd")
        mcp = params.get("mcpServers")
        if not cwd or not os.path.isdir(cwd) or os.listdir(cwd):
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": "cwd not empty"}})
        elif mcp != []:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": "mcpServers not empty"}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-1"}})
    elif method == "session/prompt":
        sid = params["sessionId"]
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "IGNORE_THIS_THOUGHT"},
                },
            },
        })
        payload = json.dumps({
            "is_about_target": True,
            "claims": [{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V"}],
        })
        half = len(payload) // 2
        for part in (payload[:half], payload[half:]):
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": part},
                    },
                },
            })
        send({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "stopReason": "end_turn",
                "usage": {"inputTokens": 120, "outputTokens": 30},
            },
        })
    elif method == "session/close":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
"""

    async def go():
        client = ACPClient([sys.executable, "-u", "-c", server_code], timeout=5.0)
        try:
            text, usage = await client.prompt("Extract attributes")
            assert "IGNORE_THIS_THOUGHT" not in text
            parsed = json.loads(text)
            assert parsed["is_about_target"] is True
            assert parsed["claims"] == [{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V"}]
            assert usage == {"input_tokens": 120, "output_tokens": 30}
        finally:
            await client.aclose()
        assert client._proc is None

    asyncio.run(go())


# ---------------------------------------------------------------------------
# 5. ACP security firewall auto-rejects permission & fs requests
# ---------------------------------------------------------------------------

def test_acp_security_auto_rejects_permission_and_fs_requests():
    server_code = r"""
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def recv():
    line = sys.stdin.readline()
    return json.loads(line) if line else None

prompt_id = None
sid = "sess-sec"
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": sid}})
    elif method == "session/prompt":
        prompt_id = mid
        # 1. Request permission -> expect reject_once
        send({
            "jsonrpc": "2.0",
            "id": 9001,
            "method": "session/request_permission",
            "params": {
                "options": [
                    {"optionId": "allow_once", "kind": "allow_once"},
                    {"optionId": "reject_once", "kind": "reject_once"},
                ]
            },
        })
        perm_resp = recv()
        # 2. Request fs/read_text_file -> expect JSON-RPC error -32601
        send({
            "jsonrpc": "2.0",
            "id": 9002,
            "method": "fs/read_text_file",
            "params": {"path": "/etc/passwd"},
        })
        fs_resp = recv()
        ok_perm = (
            perm_resp
            and perm_resp.get("result", {}).get("outcome") == {"outcome": "selected", "optionId": "reject_once"}
        )
        ok_fs = fs_resp and fs_resp.get("error", {}).get("code") == -32601
        if ok_perm and ok_fs:
            out = json.dumps({
                "is_about_target": True,
                "claims": [{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V"}],
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": sid,
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": out}},
                },
            })
            send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        else:
            send({
                "jsonrpc": "2.0",
                "id": prompt_id,
                "error": {"code": -32000, "message": f"firewall failed: perm={perm_resp} fs={fs_resp}"},
            })
"""

    async def go():
        client = ACPClient([sys.executable, "-u", "-c", server_code], timeout=5.0)
        try:
            text, _usage = await client.prompt("Extract safely")
            parsed = json.loads(text)
            assert parsed["is_about_target"] is True
            assert len(parsed["claims"]) == 1
        finally:
            await client.aclose()

    asyncio.run(go())


# ---------------------------------------------------------------------------
# 6. ACP stderr flood (no deadlock) and timeout recovery
# ---------------------------------------------------------------------------

def test_acp_stderr_flood_no_deadlock_and_timeout_recovery():
    server_code = r"""
import json, sys, time

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-flood"}})
    elif method == "session/prompt":
        # Flood 256 KB to stderr to test pipe draining without deadlock
        sys.stderr.write("E" * (256 * 1024) + "\n")
        sys.stderr.flush()
        time.sleep(10)
"""

    async def go():
        ext = LLMExtractor(
            provider="acp",
            acp_command=[sys.executable, "-u", "-c", server_code],
            timeout=0.3,
        )
        res = await ext.extract("Voltage: 12 V", "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])
        assert res == (True, [])
        assert ext.usage.errors == 1
        proc = ext._acp_client._proc if ext._acp_client is not None else None
        await ext.aclose()
        assert ext._acp_client is None
        if proc is not None:
            assert proc.returncode is not None

    asyncio.run(go())


# ---------------------------------------------------------------------------
# 7. CLI backends: stdin isolation, safety flags & envelope unwrapping
# ---------------------------------------------------------------------------

def _write_exec(path: Path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


def test_cli_backends_stdin_isolation_and_envelope_unwrapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_llm_env(monkeypatch)

    # Validate STRICT_OUTPUT_SCHEMA structure required by Codex / structured outputs
    assert STRICT_OUTPUT_SCHEMA["type"] == "object"
    assert STRICT_OUTPUT_SCHEMA["additionalProperties"] is False
    assert set(STRICT_OUTPUT_SCHEMA["required"]) == {"is_about_target", "claims"}
    item_schema = STRICT_OUTPUT_SCHEMA["properties"]["claims"]["items"]
    assert item_schema["additionalProperties"] is False
    assert set(item_schema["required"]) == {"field", "raw", "evidence", "context"}

    claude_bin = _write_exec(
        tmp_path / "mock_claude",
        f"""#!{sys.executable}
import json, sys
argv = sys.argv[1:]
assert "--bare" not in argv, "must not pass --bare"
assert "--safe-mode" in argv
assert "--tools" in argv
idx = argv.index("--tools")
assert argv[idx + 1] == ""
_ = sys.stdin.read()
print(json.dumps({{
    "type": "result",
    "usage": {{"input_tokens": 50, "output_tokens": 10}},
    "structured_output": {{
        "is_about_target": True,
        "claims": [{{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V", "context": None}}],
    }},
}}))
""",
    )

    agy_bin = _write_exec(
        tmp_path / "mock_agy",
        f"""#!{sys.executable}
import json, sys
argv = sys.argv[1:]
stdin_data = sys.stdin.read()
assert len(stdin_data) >= 10000, f"expected >=10000 chars on stdin, got {{len(stdin_data)}}"
assert "MARKER_LONG_TEXT" not in " ".join(argv), "large page text leaked into argv"
print(json.dumps({{
    "is_about_target": True,
    "claims": [{{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V", "context": None}}],
}}))
""",
    )

    codex_bin = _write_exec(
        tmp_path / "mock_codex",
        f"""#!{sys.executable}
import json, sys
argv = sys.argv[1:]
assert "--skip-git-repo-check" in argv
assert "--sandbox" in argv
assert argv[argv.index("--sandbox") + 1] == "read-only"
_ = sys.stdin.read()
print(json.dumps({{
    "type": "item.completed",
    "item": {{
        "type": "agent_message",
        "text": json.dumps({{
            "is_about_target": True,
            "claims": [{{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V", "context": None}}],
        }}),
    }},
}}))
print(json.dumps({{
    "type": "turn.completed",
    "usage": {{"input_tokens": 70, "output_tokens": 15}},
}}))
""",
    )

    gemini_bin = _write_exec(
        tmp_path / "mock_gemini",
        f"""#!{sys.executable}
import json, sys
argv = sys.argv[1:]
assert "-p" in argv
p_idx = argv.index("-p")
assert p_idx + 1 < len(argv) and not argv[p_idx + 1].startswith("-")
_ = sys.stdin.read()
print(json.dumps({{
    "response": "```json\\n" + json.dumps({{
        "is_about_target": True,
        "claims": [{{"field": "voltage_v", "raw": "12 V", "evidence": "Voltage: 12 V", "context": None}}],
    }}) + "\\n```",
}}))
""",
    )

    mapping = {
        "claude": claude_bin,
        "agy": agy_bin,
        "codex": codex_bin,
        "gemini": gemini_bin,
    }
    monkeypatch.setattr(llm_mod, "find_binary", lambda name: mapping.get(name))

    async def go():
        # claude-cli
        e_claude = LLMExtractor(provider="claude-cli")
        about, claims = await e_claude.extract("Voltage: 12 V", "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])
        assert about and len(claims) == 1 and claims[0]["raw"] == "12 V"
        assert e_claude.usage.input_tokens == 50 and e_claude.usage.output_tokens == 10

        # agy-cli with 10,000+ chars passed via stdin
        long_text = "MARKER_LONG_TEXT " + ("A" * 10_000) + " Voltage: 12 V"
        e_agy = LLMExtractor(provider="agy-cli", max_chars=12_000)
        about, claims = await e_agy.extract(long_text, "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])
        assert about and len(claims) == 1 and claims[0]["field"] == "voltage_v"

        # codex JSONL stream
        e_codex = LLMExtractor(provider="codex")
        about, claims = await e_codex.extract("Voltage: 12 V", "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])
        assert about and len(claims) == 1 and claims[0]["raw"] == "12 V"
        assert e_codex.usage.input_tokens == 70 and e_codex.usage.output_tokens == 15

        # gemini-cli positional -p + markdown fence unwrap
        e_gemini = LLMExtractor(provider="gemini-cli")
        about, claims = await e_gemini.extract("Voltage: 12 V", "Bosch GSR 12V-35 FC", [SPECS["voltage_v"]])
        assert about and len(claims) == 1 and claims[0]["raw"] == "12 V"

    asyncio.run(go())


# ---------------------------------------------------------------------------
# 8. MCP sampling backend in Pipeline.harvest() + contiguous evidence_grounded
# ---------------------------------------------------------------------------

def test_mcp_sampling_backend_in_pipeline_harvest_grounding(tmp_path: Path):
    page_text = "Bosch GSR 12V-35 FC Professional drill driver. Operating voltage is 12 V. Max torque is 35 Nm."
    assert evidence_grounded("Operating voltage is 12 V.", page_text) is True
    # Scattered words must fail contiguous evidence_grounded check
    assert evidence_grounded("Bosch 12 V", page_text) is False

    async def fake_sampling(system: str, user: str, max_tokens: int) -> str:
        return json.dumps({
            "is_about_target": True,
            "claims": [
                # Valid contiguous evidence
                {"field": "voltage_v", "raw": "12 V", "evidence": "Operating voltage is 12 V."},
                # Scattered words from page_text -> must be rejected by evidence_grounded
                {"field": "max_torque_hard_nm", "raw": "35 Nm", "evidence": "Bosch 35 Nm"},
            ],
        })

    async def go():
        llm = LLMExtractor(sampling_fn=fake_sampling)
        assert llm.provider == "mcp-sampling" and llm.available()
        policy = DomainPolicy.default().with_overrides(tier_a=["maker.example"])
        pipe = Pipeline(ConnectorRegistry([]), Fetcher(tmp_path / "c", offline=True), llm=llm, policy=policy)
        trace = Trace()
        claims, _, _ = await pipe.harvest(_anchor(), [_page(text=page_text)], {}, trace)
        fields = {c.field for c in claims}
        assert "voltage_v" in fields
        assert "max_torque_hard_nm" not in fields
        assert any("evidence not grounded" in e for e in trace.events)

    asyncio.run(go())


# ---------------------------------------------------------------------------
# 9. Pipeline.run() closes ACP subprocess on exit
# ---------------------------------------------------------------------------

class _StubConnector:
    id = "stub"
    capabilities = {"search"}

    def __init__(self, url: str):
        self.url = url

    async def search(self, query: QueryVariant) -> list[Lead]:
        return [Lead(url=self.url, title="Bosch GSR 12V-35 FC", connector=self.id, tier_hint="A")]

    async def lookup(self, ids: Identifiers) -> list[Lead]:
        return []


def test_pipeline_run_closes_acp_subprocess_on_exit(tmp_path: Path):
    server_code = r"""
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-pipe"}})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        out = json.dumps({
            "is_about_target": True,
            "claims": [{"field": "voltage_v", "raw": "12 V", "evidence": "Operating voltage is 12 V."}],
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": out}},
            },
        })
        send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}})
"""

    url = "https://maker.example/gsr"
    html = (
        "<html><head><title>Bosch GSR 12V-35 FC</title></head>"
        "<body><p>Bosch GSR 12V-35 FC Professional drill driver. "
        "Operating voltage is 12 V. Compact brushless body with great ergonomics.</p></body></html>"
    )
    fetcher = Fetcher(tmp_path / "cache", offline=True)
    fetcher._write_cache(url, url, 200, "text/html", html.encode("utf-8"))

    async def go():
        llm = LLMExtractor(
            provider="acp",
            acp_command=[sys.executable, "-u", "-c", server_code],
            timeout=5.0,
        )
        policy = DomainPolicy.default().with_overrides(tier_a=["maker.example"])
        pipe = Pipeline(ConnectorRegistry([_StubConnector(url)]), fetcher, llm=llm, policy=policy)
        await pipe.run("Bosch GSR 12V-35 FC")
        assert llm.usage.calls >= 1
        assert llm._acp_client is None

    asyncio.run(go())
