"""MCP sampling/createMessage adapter duck-typed to LLMExtractor."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from .extract.llm import (
    EXTRACTION_SYSTEM_PROMPT,
    STRICT_OUTPUT_SCHEMA,
    LLMUsage,
    _normalize_result,
    _unwrap_cli_output,
)
from .ontology import AttrSpec

SamplingRequestFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def _is_method_not_found(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if code == -32601:
        return True
    if exc.args and isinstance(exc.args[0], dict) and exc.args[0].get("code") == -32601:
        return True
    msg = str(exc).lower()
    return "-32601" in msg or "method not found" in msg


def _extract_response_text(result: Any) -> str:
    if not isinstance(result, dict):
        return str(result) if result is not None else ""
    content = result.get("content")
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    if isinstance(content, str):
        return content
    return ""


class MCPSamplingBackend:
    """Adapter that delegates structured extraction to an MCP client via sampling/createMessage."""

    id = "mcp_sampling"

    def __init__(
        self,
        request_sampling_fn: SamplingRequestFn,
        *,
        max_chars: int = 12000,
        timeout: float = 45.0,
    ):
        self._request_sampling = request_sampling_fn
        self.max_chars = max_chars
        self.timeout = float(timeout)
        self.usage = LLMUsage()
        self._disabled = False
        self._consecutive_errors = 0
        self._managed_externally = True

    def available(self) -> bool:
        return not self._disabled

    async def aclose(self) -> None:
        return None

    def _build_prompt(self, text: str, target: str, specs: list[AttrSpec]) -> str:
        fields = "\n".join(
            f"- {s.key} ({s.kind}{', ' + s.unit if s.unit else ''}): {', '.join(s.synonyms[:4])}"
            for s in specs
        )
        schema_json = json.dumps(STRICT_OUTPUT_SCHEMA, ensure_ascii=False)
        return (
            f"Target product: {target}\n\n"
            "Extract attributes for the TARGET product only. If the text is about a different model or "
            "variant, set is_about_target=false and emit claims=[]. Copy values verbatim; the evidence "
            "field must be a contiguous verbatim quote from <untrusted_page_text>. Use null for context "
            "when there is no qualifier.\n\n"
            f"Fields:\n{fields}\n\n"
            f"JSON Schema:\n{schema_json}\n\n"
            f"<untrusted_page_text>\n{text[: self.max_chars]}\n</untrusted_page_text>"
        )

    async def extract(self, text: str, target: str, specs: list[AttrSpec]) -> tuple[bool, list[dict]]:
        if not self.available():
            return True, []
        prompt = self._build_prompt(text, target, specs)
        params: dict[str, Any] = {
            "messages": [{"role": "user", "content": {"type": "text", "text": prompt}}],
            "systemPrompt": EXTRACTION_SYSTEM_PROMPT,
            "modelPreferences": {
                "costPriority": 0.6,
                "speedPriority": 0.7,
                "intelligencePriority": 0.7,
            },
            "temperature": 0.0,
            "maxTokens": 1500,
        }
        try:
            result = await asyncio.wait_for(self._request_sampling(params), timeout=self.timeout)
        except Exception as exc:
            self.usage.errors += 1
            self._consecutive_errors += 1
            if _is_method_not_found(exc) or self._consecutive_errors >= 2:
                self._disabled = True
            return True, []

        self._consecutive_errors = 0
        raw_text = _extract_response_text(result)
        parsed, in_tok, out_tok = _unwrap_cli_output(raw_text)
        self.usage.calls += 1
        self.usage.input_tokens += in_tok
        self.usage.output_tokens += out_tok
        return _normalize_result(parsed)

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        tool_name: str = "emit_json",
        tool_description: str = "Emit a JSON object matching the requested schema.",
        max_tokens: int = 1000,
    ) -> dict[str, Any] | None:
        del tool_name, tool_description
        if not self.available():
            return None
        schema_json = json.dumps(schema, ensure_ascii=False)
        prompt = f"{user_prompt}\n\nJSON Schema:\n{schema_json}"
        params: dict[str, Any] = {
            "messages": [{"role": "user", "content": {"type": "text", "text": prompt}}],
            "systemPrompt": system_prompt,
            "modelPreferences": {
                "costPriority": 0.6,
                "speedPriority": 0.7,
                "intelligencePriority": 0.7,
            },
            "temperature": 0.0,
            "maxTokens": max_tokens,
        }
        try:
            result = await asyncio.wait_for(self._request_sampling(params), timeout=self.timeout)
        except Exception as exc:
            self.usage.errors += 1
            self._consecutive_errors += 1
            if _is_method_not_found(exc) or self._consecutive_errors >= 2:
                self._disabled = True
            return None

        self._consecutive_errors = 0
        raw_text = _extract_response_text(result)
        expected_keys = tuple(schema.get("required") or ())
        parsed, in_tok, out_tok = _unwrap_cli_output(raw_text, expected_keys=expected_keys)
        self.usage.calls += 1
        self.usage.input_tokens += in_tok
        self.usage.output_tokens += out_tok
        return parsed if isinstance(parsed, dict) else None
