"""Offline unit & API tests for PTE MCP installer, desktop entry, doctor, and launcher."""
from __future__ import annotations

import json
import socket
import sys
import tomllib
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from pte import __version__
from pte.api import ApiConfig, create_app
from pte.install_mcp import (
    DEFAULT_SERVER_NAME,
    MCP_TARGETS,
    detect_installed_targets,
    get_mcp_status,
    install_desktop_entry,
    install_mcp_target,
    resolve_target_path,
    run_doctor,
    uninstall_mcp_target,
)
from pte.launcher import find_free_port, is_pte_running

JSON_TARGETS = ["gemini", "antigravity", "claude-desktop", "claude-code", "cursor"]


class _DummyResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


@pytest.mark.parametrize("target", JSON_TARGETS)
def test_json_install_preserves_existing_idempotent_backup_and_uninstall(
    tmp_path: Path, target: str
) -> None:
    cfg_path = resolve_target_path(target, home=tmp_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    initial = {
        "theme": "dark",
        "fontSize": 13,
        "mcpServers": {
            "solidcraft": {"command": "solidcraft-mcp", "args": ["--stdio"]},
        },
    }
    initial_text = json.dumps(initial, indent=2) + "\n"
    cfg_path.write_text(initial_text, encoding="utf-8")

    # dry_run must not modify the existing file or create a backup
    dry = install_mcp_target(target, home=tmp_path, dry_run=True, offline=True)
    assert dry["action"] == "would_install"
    assert dry["dry_run"] is True
    assert dry["backup_path"] is None
    assert "preview" in dry
    assert cfg_path.read_text(encoding="utf-8") == initial_text
    assert not cfg_path.with_name(cfg_path.name + ".bak").exists()

    # First real install
    res = install_mcp_target(target, home=tmp_path, offline=True)
    assert res["action"] == "installed"
    assert res["backup_path"] is not None
    bak_path = Path(res["backup_path"])
    assert bak_path.is_file()
    assert bak_path.read_text(encoding="utf-8") == initial_text

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert data["fontSize"] == 13
    assert data["mcpServers"]["solidcraft"] == initial["mcpServers"]["solidcraft"]
    assert DEFAULT_SERVER_NAME in data["mcpServers"]
    assert "--offline" in data["mcpServers"][DEFAULT_SERVER_NAME]["args"]

    # Idempotent repeat install
    res2 = install_mcp_target(target, home=tmp_path, offline=True)
    assert res2["action"] == "updated"
    data2 = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert set(data2["mcpServers"].keys()) == {"solidcraft", DEFAULT_SERVER_NAME}
    assert data2["theme"] == "dark"
    assert bak_path.read_text(encoding="utf-8") == initial_text

    # Uninstall removes only product-truth-engine
    unres = uninstall_mcp_target(target, home=tmp_path)
    assert unres["removed"] is True
    assert unres["action"] == "removed"
    after = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert after["theme"] == "dark"
    assert after["mcpServers"] == {"solidcraft": initial["mcpServers"]["solidcraft"]}

    # Uninstalling again is a safe no-op
    unres2 = uninstall_mcp_target(target, home=tmp_path)
    assert unres2["removed"] is False
    assert unres2["action"] == "not_installed"


@pytest.mark.parametrize("target", JSON_TARGETS)
def test_json_dry_run_does_not_create_missing_file(tmp_path: Path, target: str) -> None:
    cfg_path = resolve_target_path(target, home=tmp_path)
    assert not cfg_path.exists()

    dry = install_mcp_target(target, home=tmp_path, dry_run=True)
    assert dry["action"] == "would_install"
    assert dry["backup_path"] is None
    assert not cfg_path.exists()


def test_toml_codex_install_idempotent_backup_and_uninstall(tmp_path: Path) -> None:
    cfg_path = resolve_target_path("codex", home=tmp_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    initial_toml = (
        '[model]\n'
        'name = "gpt-5"\n'
        '\n'
        '[mcp_servers.other]\n'
        'command = "other-mcp"\n'
        'args = ["--flag"]\n'
    )
    cfg_path.write_text(initial_toml, encoding="utf-8")

    # dry_run does not alter config.toml
    dry = install_mcp_target("codex", home=tmp_path, dry_run=True, offline=True)
    assert dry["action"] == "would_install"
    assert cfg_path.read_text(encoding="utf-8") == initial_toml
    assert not cfg_path.with_name(cfg_path.name + ".bak").exists()

    # Install
    res = install_mcp_target("codex", home=tmp_path, offline=True)
    assert res["action"] == "installed"
    bak_path = Path(res["backup_path"])
    assert bak_path.read_text(encoding="utf-8") == initial_toml

    parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert parsed["model"] == {"name": "gpt-5"}
    assert parsed["mcp_servers"]["other"] == {"command": "other-mcp", "args": ["--flag"]}
    assert DEFAULT_SERVER_NAME in parsed["mcp_servers"]
    assert "--offline" in parsed["mcp_servers"][DEFAULT_SERVER_NAME]["args"]

    # Idempotent repeat install
    res2 = install_mcp_target("codex", home=tmp_path, offline=True)
    assert res2["action"] == "updated"
    raw2 = cfg_path.read_text(encoding="utf-8")
    assert raw2.count(f"[mcp_servers.{DEFAULT_SERVER_NAME}]") == 1
    parsed2 = tomllib.loads(raw2)
    assert parsed2["model"] == {"name": "gpt-5"}
    assert set(parsed2["mcp_servers"].keys()) == {"other", DEFAULT_SERVER_NAME}

    # Uninstall removes only product-truth-engine
    unres = uninstall_mcp_target("codex", home=tmp_path)
    assert unres["removed"] is True
    assert unres["action"] == "removed"
    parsed_after = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert parsed_after["model"] == {"name": "gpt-5"}
    assert parsed_after["mcp_servers"] == {"other": {"command": "other-mcp", "args": ["--flag"]}}


def test_detect_installed_targets_and_get_mcp_status(tmp_path: Path) -> None:
    assert detect_installed_targets(home=tmp_path) == []

    empty_status = get_mcp_status(home=tmp_path)
    assert len(empty_status) == len(MCP_TARGETS)
    assert all(not item["detected"] and not item["installed"] and item["command"] is None for item in empty_status)

    (tmp_path / ".gemini").mkdir(parents=True)
    install_mcp_target("cursor", home=tmp_path, offline=True)
    install_mcp_target("codex", home=tmp_path)

    detected = set(detect_installed_targets(home=tmp_path))
    assert {"gemini", "cursor", "codex"}.issubset(detected)

    by_target = {item["target"]: item for item in get_mcp_status(home=tmp_path)}
    assert by_target["gemini"]["detected"] is True
    assert by_target["gemini"]["installed"] is False
    assert by_target["cursor"]["installed"] is True
    assert isinstance(by_target["cursor"]["command"], list) and len(by_target["cursor"]["command"]) >= 1
    assert by_target["codex"]["installed"] is True
    assert isinstance(by_target["codex"]["command"], list) and len(by_target["codex"]["command"]) >= 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG desktop entries are Linux-only")
def test_install_desktop_entry_creates_desktop_and_icon(tmp_path: Path) -> None:
    res = install_desktop_entry(home=tmp_path, offline=True)
    assert res["supported"] is True
    assert res["installed"] is True

    desktop_file = tmp_path / ".local" / "share" / "applications" / "pte-workbench.desktop"
    icon_file = tmp_path / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "pte-workbench.svg"
    assert desktop_file.is_file()
    assert icon_file.is_file()

    content = desktop_file.read_text(encoding="utf-8")
    assert "[Desktop Entry]" in content
    assert "Icon=pte-workbench" in content
    assert "--offline" in content


def test_run_doctor_structure(tmp_path: Path) -> None:
    report = run_doctor(home=tmp_path)
    assert set(report.keys()) == {
        "python",
        "pte_version",
        "optional_deps",
        "mcp_clients",
        "desktop_entry",
    }
    assert report["pte_version"] == __version__
    assert "version" in report["python"]
    assert "executable" in report["python"]
    assert isinstance(report["optional_deps"], dict)
    assert isinstance(report["mcp_clients"], list)
    assert len(report["mcp_clients"]) == len(MCP_TARGETS)
    assert report["desktop_entry"]["installed"] is False

    if sys.platform.startswith("linux"):
        install_desktop_entry(home=tmp_path)
        report_after = run_doctor(home=tmp_path)
        assert report_after["desktop_entry"]["installed"] is True


def test_find_free_port_returns_available_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]

        free_port = find_free_port(host="127.0.0.1", start_port=busy_port, max_tries=50)
        assert free_port != busy_port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as check:
            check.bind(("127.0.0.1", free_port))


def test_is_pte_running_closed_port_and_mocked_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    # Closed port -> False
    closed_port = find_free_port(host="127.0.0.1", start_port=18900, max_tries=50)
    assert is_pte_running("127.0.0.1", closed_port, timeout=0.2) is False

    # Healthy 200 {"status": "ok"} -> True
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _DummyResponse(200, {"status": "ok"}))
    assert is_pte_running("127.0.0.1", 8000) is True

    # Non-200 -> False
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _DummyResponse(503, {"status": "ok"}))
    assert is_pte_running("127.0.0.1", 8000) is False

    # 200 but wrong status -> False
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _DummyResponse(200, {"status": "degraded"}))
    assert is_pte_running("127.0.0.1", 8000) is False


def test_api_mcp_status_and_install_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    app = create_app(
        ApiConfig(
            offline=True,
            cache_dir=tmp_path / "cache",
            db_url=str(tmp_path / "pte.db"),
        )
    )

    with TestClient(app) as client:
        status_resp = client.get("/mcp/status")
        assert status_resp.status_code == 200
        status_body = status_resp.json()
        assert len(status_body["targets"]) == len(MCP_TARGETS)
        assert DEFAULT_SERVER_NAME in status_body["snippet"]["mcpServers"]

        install_resp = client.post("/mcp/install", json={"target": "cursor", "action": "install"})
        assert install_resp.status_code == 200
        install_body = install_resp.json()
        cursor_after_install = next(t for t in install_body["targets"] if t["target"] == "cursor")
        assert cursor_after_install["installed"] is True
        assert (tmp_path / ".cursor" / "mcp.json").is_file()

        uninstall_resp = client.post("/mcp/install", json={"target": "cursor", "action": "uninstall"})
        assert uninstall_resp.status_code == 200
        uninstall_body = uninstall_resp.json()
        cursor_after_uninstall = next(t for t in uninstall_body["targets"] if t["target"] == "cursor")
        assert cursor_after_uninstall["installed"] is False

        bad_target = client.post("/mcp/install", json={"target": "unknown-ide", "action": "install"})
        assert bad_target.status_code == 422

        bad_action = client.post("/mcp/install", json={"target": "cursor", "action": "reinstall"})
        assert bad_action.status_code == 422
