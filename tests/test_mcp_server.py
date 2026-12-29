"""Offline tests for the zero-dependency async JSON-RPC 2.0 MCP server."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from pte import cli, mcp_server
from pte.mcp_sampling import MCPSamplingBackend
from pte.mcp_server import MCPServer, MemoryTransport
from pte.mcp_session import SessionStore
from pte.ontology import specs_for

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "fixtures" / "demo" / "index.json"


async def _send_and_recv(
    client: MemoryTransport,
    msg: dict[str, Any],
    *,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Send a JSON-RPC request and wait for the matching response ID."""
    target_id = msg["id"]
    await client.write_message(msg)
    while True:
        resp = await asyncio.wait_for(client.read_message(), timeout=timeout)
        assert resp is not None, "Server closed transport unexpectedly"
        if resp.get("id") == target_id and "method" not in resp:
            return resp


def _parse_tool_payload(resp: dict[str, Any]) -> dict[str, Any]:
    assert "result" in resp, f"Expected result, got: {resp}"
    result = resp["result"]
    assert result.get("isError") is not True, f"Unexpected tool error: {result}"
    content = result["content"]
    assert content and content[0]["type"] == "text"
    return json.loads(content[0]["text"])


def _start_server(tmp_path: Path, *, store: SessionStore | None = None) -> tuple[MCPServer, MemoryTransport, asyncio.Task[None]]:
    server_t, client_t = MemoryTransport.create_pair()
    server = MCPServer(
        server_t,
        default_config={"cache": str(tmp_path / "cache"), "offline": True, "fixtures": str(FIXTURES)},
        store=store,
    )
    task = asyncio.create_task(server.run())
    return server, client_t, task


async def _stop_server(client: MemoryTransport, task: asyncio.Task[None]) -> None:
    await client.close()
    await asyncio.wait_for(task, timeout=5.0)


async def _initialize(
    client: MemoryTransport,
    *,
    req_id: int = 1,
    protocol_version: str = "2025-03-26",
    capabilities: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resp = await _send_and_recv(
        client,
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "initialize",
            "params": {
                "protocolVersion": protocol_version,
                "capabilities": capabilities or {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        },
    )
    await client.write_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return resp


def test_mcp_protocol_handshake_and_errors(tmp_path: Path) -> None:
    async def scenario() -> None:
        server, client, task = _start_server(tmp_path)
        try:
            # Negotiate 2025-03-26 with sampling capability
            r1 = await _initialize(client, req_id=1, protocol_version="2025-03-26", capabilities={"sampling": {}})
            assert r1["result"]["protocolVersion"] == "2025-03-26"
            assert r1["result"]["serverInfo"]["name"] == "product-truth-engine"
            assert server.client_supports_sampling is True

            # Negotiate 2024-11-05 without sampling capability
            r2 = await _initialize(client, req_id=2, protocol_version="2024-11-05", capabilities={})
            assert r2["result"]["protocolVersion"] == "2024-11-05"
            assert server.client_supports_sampling is False

            # Fallback for unknown/future version
            r3 = await _initialize(client, req_id=3, protocol_version="2099-01-01", capabilities={})
            assert r3["result"]["protocolVersion"] == "2025-03-26"

            # ping & logging/setLevel
            r_ping = await _send_and_recv(client, {"jsonrpc": "2.0", "id": 4, "method": "ping"})
            assert r_ping["result"] == {}

            r_log = await _send_and_recv(
                client,
                {"jsonrpc": "2.0", "id": 5, "method": "logging/setLevel", "params": {"level": "info"}},
            )
            assert r_log["result"] == {}

            # tools/list returns 6 tools with valid JSON Schema objects
            r_tools = await _send_and_recv(client, {"jsonrpc": "2.0", "id": 6, "method": "tools/list"})
            tools = r_tools["result"]["tools"]
            assert len(tools) == 6
            names = {t["name"] for t in tools}
            assert names == {
                "pte_resolve",
                "pte_search_and_fetch",
                "pte_submit_claims",
                "pte_targeted_search",
                "pte_inspect_evidence",
                "pte_list_ontology",
            }
            for t in tools:
                schema = t["inputSchema"]
                assert isinstance(schema, dict)
                assert schema["type"] == "object"
                assert isinstance(schema.get("properties"), dict)

            # Unknown method -> -32601
            r_bad_method = await _send_and_recv(client, {"jsonrpc": "2.0", "id": 7, "method": "unknown/method"})
            assert r_bad_method["error"]["code"] == -32601

            # Unknown tool -> -32602
            r_bad_tool = await _send_and_recv(
                client,
                {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}},
            )
            assert r_bad_tool["error"]["code"] == -32602

            # Non-object arguments -> -32602
            r_bad_args = await _send_and_recv(
                client,
                {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "pte_list_ontology", "arguments": "bad"}},
            )
            assert r_bad_args["error"]["code"] == -32602

            # Broken JSON raw string via MemoryTransport queue -> -32700 Parse error
            await client._outbox.put("{broken json")
            r_parse = await asyncio.wait_for(client.read_message(), timeout=5.0)
            assert r_parse is not None
            assert r_parse["id"] is None
            assert r_parse["error"]["code"] == -32700
        finally:
            await _stop_server(client, task)

    asyncio.run(scenario())


def test_mcp_list_ontology(tmp_path: Path) -> None:
    async def scenario() -> None:
        _server, client, task = _start_server(tmp_path)
        try:
            await _initialize(client)

            # Without category -> returns categories list
            r_all = await _send_and_recv(
                client,
                {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "pte_list_ontology", "arguments": {}}},
            )
            data_all = _parse_tool_payload(r_all)
            assert "categories" in data_all
            cat_ids = {c["id"] for c in data_all["categories"]}
            assert {"generic", "tools/power_tools", "electronics/smartphones"} <= cat_ids

            # With tools/power_tools -> returns category fields
            r_pt = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "pte_list_ontology", "arguments": {"category": "tools/power_tools"}},
                },
            )
            data_pt = _parse_tool_payload(r_pt)
            assert data_pt["category"] == "tools/power_tools"
            assert data_pt["path"] == ["tools", "power_tools"]
            field_keys = {f["key"] for f in data_pt["fields"]}
            assert {"weight_g", "warranty_months", "voltage_v", "max_torque_hard_nm"} <= field_keys

            # Unknown category -> isError: true
            r_unk = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {"name": "pte_list_ontology", "arguments": {"category": "unknown/category"}},
                },
            )
            assert r_unk["result"].get("isError") is True
        finally:
            await _stop_server(client, task)

    asyncio.run(scenario())


def test_mcp_resolve_deterministic(tmp_path: Path) -> None:
    async def scenario() -> None:
        _server, client, task = _start_server(tmp_path)
        try:
            await _initialize(client)
            resp = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_resolve",
                        "arguments": {
                            "name": "Bosch GSR 12V-35 FC",
                            "offline": True,
                            "fixtures": str(FIXTURES),
                            "use_sampling": False,
                        },
                    },
                },
            )
            data = _parse_tool_payload(resp)
            assert data["session_id"].startswith("sess_")
            assert data["meta"]["sampling_used"] is False
            assert data["meta"]["sampling_calls"] == 0
            assert data["identity"]["mpn"] == "06019H3002"
            assert "3165140876643" in data["identity"]["gtins"]
            assert isinstance(data["fields"], dict)
            assert "core.weight_g" in data["fields"]
            assert data["pages"]
            assert isinstance(data["holes"], list)
            assert isinstance(data["warnings"], list)
        finally:
            await _stop_server(client, task)

    asyncio.run(scenario())


def _make_sparse_fixtures(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    p1 = base / "maker1.html"
    p1.write_text(
        "<html><head><title>Bosch GSR 12V-35 FC</title></head>"
        "<body><h1>Bosch GSR 12V-35 FC</h1>"
        "<p>Solo version: without battery and charger. Compact 12 V drill driver.</p>"
        "<p>Order number 06019H3002</p></body></html>",
        encoding="utf-8",
    )
    p2 = base / "maker2.html"
    p2.write_text(
        "<html><head><title>Bosch GSR 12V-35 FC Datasheet</title></head>"
        "<body><h1>Bosch GSR 12V-35 FC</h1>"
        "<p>Professional FlexiClick drill driver for tight spaces. Voltage: 12 V.</p></body></html>",
        encoding="utf-8",
    )
    idx = base / "index.json"
    idx.write_text(
        json.dumps(
            {
                "leads": [
                    {
                        "url": "https://maker1.example/gsr12v35fc",
                        "file": "maker1.html",
                        "title": "Bosch GSR 12V-35 FC",
                        "tier": "A",
                        "match_any": ["GSR 12V-35 FC", "06019H3002"],
                    },
                    {
                        "url": "https://maker2.example/gsr12v35fc-ds",
                        "file": "maker2.html",
                        "title": "Bosch GSR 12V-35 FC Datasheet",
                        "tier": "A",
                        "match_any": ["GSR 12V-35 FC", "06019H3002"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    return idx


def test_mcp_resolve_bidirectional_sampling_and_auto_disable(tmp_path: Path) -> None:
    sparse_fixtures = _make_sparse_fixtures(tmp_path / "sparse_fx")

    async def scenario_sampling_ok() -> None:
        server, client, task = _start_server(tmp_path / "ok")
        sampling_requests: list[dict[str, Any]] = []
        try:
            await _initialize(client, req_id=1, capabilities={"sampling": {}})
            assert server.client_supports_sampling is True

            await client.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_resolve",
                        "arguments": {
                            "name": "Bosch GSR 12V-35 FC",
                            "offline": True,
                            "fixtures": str(sparse_fixtures),
                            "use_sampling": True,
                        },
                    },
                }
            )

            resolve_resp: dict[str, Any] | None = None
            while resolve_resp is None:
                msg = await asyncio.wait_for(client.read_message(), timeout=15.0)
                assert msg is not None, "Server closed unexpectedly during sampling"
                if msg.get("method") == "sampling/createMessage":
                    sampling_requests.append(msg)
                    assert str(msg["id"]).startswith("pte-srv-")
                    params = msg["params"]
                    assert "messages" in params and "systemPrompt" in params
                    prompt = params["messages"][0]["content"]["text"]
                    assert "<untrusted_page_text>" in prompt

                    claims: list[dict[str, Any]] = []
                    if "Solo version: without battery and charger." in prompt:
                        claims.append(
                            {
                                "field": "battery_included",
                                "raw": "without",
                                "evidence": "Solo version: without battery and charger.",
                                "context": None,
                            }
                        )
                    # Always append a hallucinated claim that must be rejected by evidence_grounded
                    claims.append(
                        {
                            "field": "country_of_origin",
                            "raw": "Mars",
                            "evidence": "Manufactured on Mars in 2099",
                            "context": None,
                        }
                    )
                    await client.write_message(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {
                                "role": "assistant",
                                "content": {
                                    "type": "text",
                                    "text": json.dumps({"is_about_target": True, "claims": claims}),
                                },
                            },
                        }
                    )
                elif msg.get("id") == 30 and "method" not in msg:
                    resolve_resp = msg

            data = _parse_tool_payload(resolve_resp)
            assert sampling_requests, "Expected at least one sampling/createMessage request"
            assert data["meta"]["sampling_used"] is True
            assert data["meta"]["sampling_calls"] >= 1

            session = server.store.get(data["session_id"])
            # Hallucinated claim must never enter session claims
            assert not any(c.field == "country_of_origin" and c.raw == "Mars" for c in session.claims)
            # Valid verbatim claim from manufacturer.html must be accepted with extractor="mcp_sampling"
            assert any(
                c.field == "battery_included" and c.value is False and c.extractor == "mcp_sampling"
                for c in session.claims
            )
        finally:
            await _stop_server(client, task)

    async def scenario_sampling_auto_disable() -> None:
        server, client, task = _start_server(tmp_path / "autodisable")
        sampling_attempts = 0
        try:
            await _initialize(client, req_id=1, capabilities={"sampling": {}})
            await client.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": 31,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_resolve",
                        "arguments": {
                            "name": "Bosch GSR 12V-35 FC",
                            "offline": True,
                            "fixtures": str(sparse_fixtures),
                            "use_sampling": True,
                        },
                    },
                }
            )
            resolve_resp: dict[str, Any] | None = None
            while resolve_resp is None:
                msg = await asyncio.wait_for(client.read_message(), timeout=15.0)
                assert msg is not None
                if msg.get("method") == "sampling/createMessage":
                    sampling_attempts += 1
                    await client.write_message(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    )
                elif msg.get("id") == 31 and "method" not in msg:
                    resolve_resp = msg

            data = _parse_tool_payload(resolve_resp)
            assert sampling_attempts == 1, f"Expected auto-disable after first -32601, got {sampling_attempts} attempts"
            assert data["identity"]["canonical_name"] == "Bosch GSR 12V-35 FC"
        finally:
            await _stop_server(client, task)

    async def scenario_backend_unit_auto_disable() -> None:
        calls = 0

        async def fail_32601(_params: dict[str, Any]) -> dict[str, Any]:
            nonlocal calls
            calls += 1

            class _Err(Exception):
                code = -32601

            raise _Err("Method not found")

        backend = MCPSamplingBackend(fail_32601)
        assert backend.available() is True
        ok, claims = await backend.extract("Sample product text", "Bosch GSR", specs_for("tools/power_tools")[:2])
        assert (ok, claims) == (True, [])
        assert backend.available() is False
        assert calls == 1

    asyncio.run(scenario_sampling_ok())
    asyncio.run(scenario_sampling_auto_disable())
    asyncio.run(scenario_backend_unit_auto_disable())


def test_mcp_agent_in_the_loop_full_cycle(tmp_path: Path) -> None:
    async def scenario() -> None:
        server, client, task = _start_server(tmp_path)
        try:
            await _initialize(client)

            # 1. Start session with pte_resolve
            r_res = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 40,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_resolve",
                        "arguments": {
                            "name": "Bosch GSR 12V-35 FC",
                            "mode": "fast",
                            "offline": True,
                            "fixtures": str(FIXTURES),
                            "use_sampling": False,
                        },
                    },
                },
            )
            res = _parse_tool_payload(r_res)
            session_id = res["session_id"]

            # 2. pte_search_and_fetch returns excerpts and holes
            r_sf = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 41,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_search_and_fetch",
                        "arguments": {
                            "session_id": session_id,
                            "max_pages": 4,
                            "excerpt_chars": 1000,
                        },
                    },
                },
            )
            sf = _parse_tool_payload(r_sf)
            assert sf["session_id"] == session_id
            assert isinstance(sf["holes"], list)
            assert isinstance(sf["pages"], list) and sf["pages"]
            assert "excerpt" in sf["pages"][0]

            # 3. pte_inspect_evidence: overview mode and field mode
            r_ov = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 42,
                    "method": "tools/call",
                    "params": {"name": "pte_inspect_evidence", "arguments": {"session_id": session_id}},
                },
            )
            ov = _parse_tool_payload(r_ov)
            assert ov["session_id"] == session_id
            assert ov["total_claims"] > 0
            assert "fields" in ov and "holes" in ov

            r_fld = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 43,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_inspect_evidence",
                        "arguments": {"session_id": session_id, "field": "core.weight_g"},
                    },
                },
            )
            fld = _parse_tool_payload(r_fld)
            assert fld["field"] == "core.weight_g"
            assert isinstance(fld["claims"], list) and fld["claims"]

            # 4. pte_submit_claims validation + anti-vote-stuffing
            mfr_url = "https://www.bosch-professional.example/gb/en/gsr-12v-35-fc-professional"
            session = server.store.get(session_id)
            claims_before = len(session.claims)

            r_sub = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 44,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_submit_claims",
                        "arguments": {
                            "session_id": session_id,
                            "claims": [
                                # Valid verbatim claim
                                {
                                    "url": mfr_url,
                                    "field": "battery_included",
                                    "raw": "without",
                                    "evidence": "Solo version: without battery and charger.",
                                },
                                # Unknown URL
                                {
                                    "url": "https://not-in-session.example/p/1",
                                    "field": "color",
                                    "raw": "Blue",
                                    "evidence": "Color: Blue",
                                },
                                # Fabricated evidence
                                {
                                    "url": mfr_url,
                                    "field": "country_of_origin",
                                    "raw": "Germany",
                                    "evidence": "This sentence does not exist anywhere on the page.",
                                },
                                # raw not grounded in evidence
                                {
                                    "url": mfr_url,
                                    "field": "weight_g",
                                    "raw": "999 kg",
                                    "evidence": "Weight excl. battery: 0.59 kg",
                                },
                                # out_of_range
                                {
                                    "url": mfr_url,
                                    "field": "weight_g",
                                    "raw": "999999 kg",
                                    "evidence": "Weight excl. battery: 0.59 kg",
                                },
                            ],
                        },
                    },
                },
            )
            sub = _parse_tool_payload(r_sub)
            assert len(sub["accepted"]) == 1
            assert sub["accepted"][0]["field"] == "attributes.battery_included"
            assert sub["accepted"][0]["value"] is False

            # Verify extractor metadata in session
            added_claims = [c for c in session.claims[claims_before:]]
            assert len(added_claims) == 1
            assert added_claims[0].extractor == "mcp_client"
            assert added_claims[0].extractor_confidence == 0.75

            reasons = {r["reason"] for r in sub["rejected"]}
            assert "url_not_in_session" in reasons
            assert "evidence_not_grounded_in_page" in reasons
            assert "raw_not_grounded_in_evidence" in reasons
            # Note: out_of_range requires raw to be grounded first; check separately below

            # Duplicate claim (anti-vote-stuffing)
            claims_after_first = len(session.claims)
            r_dup = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 45,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_submit_claims",
                        "arguments": {
                            "session_id": session_id,
                            "claims": [
                                {
                                    "url": mfr_url,
                                    "field": "battery_included",
                                    "raw": "without",
                                    "evidence": "Solo version: without battery and charger.",
                                },
                            ],
                        },
                    },
                },
            )
            dup = _parse_tool_payload(r_dup)
            assert dup["accepted"] == []
            assert dup["rejected"][0]["reason"] == "duplicate_claim"
            assert len(session.claims) == claims_after_first

            # Grounded out_of_range check (inject number directly into page text temporarily)
            mfr_page = session.find_page(mfr_url)
            assert mfr_page is not None
            orig_text = mfr_page.text
            mfr_page.text = orig_text + "\nWeight: 999999 kg"
            try:
                r_oor = await _send_and_recv(
                    client,
                    {
                        "jsonrpc": "2.0",
                        "id": 46,
                        "method": "tools/call",
                        "params": {
                            "name": "pte_submit_claims",
                            "arguments": {
                                "session_id": session_id,
                                "claims": [
                                    {
                                        "url": mfr_url,
                                        "field": "weight_g",
                                        "raw": "999999 kg",
                                        "evidence": "Weight: 999999 kg",
                                    },
                                ],
                            },
                        },
                    },
                )
                oor = _parse_tool_payload(r_oor)
                assert oor["accepted"] == []
                assert oor["rejected"][0]["reason"] == "out_of_range"
            finally:
                mfr_page.text = orig_text

            # 5. pte_targeted_search for warranty_months discovers forum page
            r_ts = await _send_and_recv(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 47,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_targeted_search",
                        "arguments": {
                            "session_id": session_id,
                            "fields": ["warranty_months"],
                        },
                    },
                },
            )
            ts = _parse_tool_payload(r_ts)
            assert ts["session_id"] == session_id
            assert isinstance(ts["queries"], list) and ts["queries"]
            assert "core.warranty_months" in ts["updated_fields"] or "remaining_holes" in ts
        finally:
            await _stop_server(client, task)

    asyncio.run(scenario())


def test_mcp_session_store_lru_and_ttl(tmp_path: Path) -> None:
    async def scenario() -> None:
        # Part 1: LRU eviction when max_sessions=2
        lru_store = SessionStore(max_sessions=2, ttl_seconds=60.0)
        server, client, task = _start_server(tmp_path / "lru", store=lru_store)
        try:
            await _initialize(client)
            sids: list[str] = []
            for idx in range(3):
                resp = await _send_and_recv(
                    client,
                    {
                        "jsonrpc": "2.0",
                        "id": 50 + idx,
                        "method": "tools/call",
                        "params": {
                            "name": "pte_resolve",
                            "arguments": {
                                "name": "Bosch GSR 12V-35 FC",
                                "mode": "fast",
                                "offline": True,
                                "fixtures": str(FIXTURES),
                                "use_sampling": False,
                            },
                        },
                    },
                )
                sids.append(_parse_tool_payload(resp)["session_id"])

            assert len(lru_store) == 2
            with pytest.raises(KeyError):
                lru_store.get(sids[0])
            assert lru_store.get(sids[1]).session_id == sids[1]
            assert lru_store.get(sids[2]).session_id == sids[2]
        finally:
            await _stop_server(client, task)

        # Part 2: TTL expiration returns KeyError and isError: true via pte_inspect_evidence
        ttl_store = SessionStore(max_sessions=4, ttl_seconds=0.05)
        server2, client2, task2 = _start_server(tmp_path / "ttl", store=ttl_store)
        try:
            await _initialize(client2)
            resp = await _send_and_recv(
                client2,
                {
                    "jsonrpc": "2.0",
                    "id": 60,
                    "method": "tools/call",
                    "params": {
                        "name": "pte_resolve",
                        "arguments": {
                            "name": "Bosch GSR 12V-35 FC",
                            "mode": "fast",
                            "offline": True,
                            "fixtures": str(FIXTURES),
                            "use_sampling": False,
                        },
                    },
                },
            )
            sid = _parse_tool_payload(resp)["session_id"]
            await asyncio.sleep(0.08)

            with pytest.raises(KeyError):
                ttl_store.get(sid)

            r_insp = await _send_and_recv(
                client2,
                {
                    "jsonrpc": "2.0",
                    "id": 61,
                    "method": "tools/call",
                    "params": {"name": "pte_inspect_evidence", "arguments": {"session_id": sid}},
                },
            )
            assert r_insp["result"].get("isError") is True
        finally:
            await _stop_server(client2, task2)

    asyncio.run(scenario())


def test_mcp_notifications_cancelled(tmp_path: Path) -> None:
    async def scenario() -> None:
        server, client, task = _start_server(tmp_path)
        started = asyncio.Event()

        async def slow_resolve(_args: dict[str, Any]) -> dict[str, Any]:
            started.set()
            await asyncio.sleep(5.0)
            return server._ok({"unexpected": True})

        server._tool_resolve = slow_resolve  # type: ignore[method-assign]
        try:
            await _initialize(client)
            await client.write_message(
                {
                    "jsonrpc": "2.0",
                    "id": 70,
                    "method": "tools/call",
                    "params": {"name": "pte_resolve", "arguments": {"name": "Slow product"}},
                }
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)

            await client.write_message(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": 70, "reason": "client cancelled"},
                }
            )
            # Send a ping after cancellation; the response must be for ping (71), not 70
            r_ping = await _send_and_recv(client, {"jsonrpc": "2.0", "id": 71, "method": "ping"})
            assert r_ping["id"] == 71
            assert r_ping["result"] == {}
            await asyncio.sleep(0.02)
            assert 70 not in server._inflight_tasks
        finally:
            await _stop_server(client, task)

    asyncio.run(scenario())


def test_cli_mcp_predispatch_vs_product_names(monkeypatch: pytest.MonkeyPatch) -> None:
    mcp_calls: list[list[str]] = []
    pipeline_calls: list[str] = []

    def fake_mcp_main(argv: list[str] | None = None) -> int:
        mcp_calls.append(list(argv or []))
        return 0

    class FakePipeline:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def run(self, name: str, **_kwargs: Any) -> Any:
            pipeline_calls.append(name)
            raise SystemExit(0)

    monkeypatch.setattr(mcp_server, "main", fake_mcp_main)
    monkeypatch.setattr(cli, "Pipeline", FakePipeline)

    # 1. `mcp --offline` routes to mcp_server.main
    rc = cli.main(["mcp", "--offline"])
    assert rc == 0
    assert mcp_calls == [["--offline"]]
    assert pipeline_calls == []

    # 2. Product name starting with "mcp " does NOT route to mcp_server.main
    mcp_calls.clear()
    with pytest.raises(SystemExit):
        cli.main(["mcp router 5G", "--offline", "--no-llm"])
    assert mcp_calls == []
    assert pipeline_calls == ["mcp router 5G"]

    # 3. `--offline --no-llm -- mcp` does NOT route to mcp_server.main
    pipeline_calls.clear()
    with pytest.raises(SystemExit):
        cli.main(["--offline", "--no-llm", "--", "mcp"])
    assert mcp_calls == []
    assert pipeline_calls == ["mcp"]
