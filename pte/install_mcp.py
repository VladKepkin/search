"""Cross-client MCP installer, desktop shortcut installer, and environment doctor for PTE."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from . import __version__

DEFAULT_SERVER_NAME = "product-truth-engine"


def _claude_desktop_path(home: Path) -> Path:
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (home / "AppData" / "Roaming")
        return base / "Claude" / "claude_desktop_config.json"
    return home / ".config" / "Claude" / "claude_desktop_config.json"


MCP_TARGETS: dict[str, dict[str, Any]] = {
    "gemini": {
        "label": "Gemini CLI",
        "format": "json",
        "key": "mcpServers",
        "path": lambda home: home / ".gemini" / "settings.json",
        "detect_dir": lambda home: home / ".gemini",
    },
    "antigravity": {
        "label": "Antigravity",
        "format": "json",
        "key": "mcpServers",
        "path": lambda home: home / ".gemini" / "config" / "mcp_config.json",
        "detect_dir": lambda home: home / ".gemini" / "config",
    },
    "claude-desktop": {
        "label": "Claude Desktop",
        "format": "json",
        "key": "mcpServers",
        "path": _claude_desktop_path,
        "detect_dir": lambda home: _claude_desktop_path(home).parent,
    },
    "claude-code": {
        "label": "Claude Code",
        "format": "json",
        "key": "mcpServers",
        "path": lambda home: home / ".claude.json",
        "detect_dir": lambda home: home / ".claude",
    },
    "cursor": {
        "label": "Cursor",
        "format": "json",
        "key": "mcpServers",
        "path": lambda home: home / ".cursor" / "mcp.json",
        "detect_dir": lambda home: home / ".cursor",
    },
    "codex": {
        "label": "Codex CLI",
        "format": "toml",
        "key": "mcp_servers",
        "path": lambda home: home / ".codex" / "config.toml",
        "detect_dir": lambda home: home / ".codex",
    },
}

_OPTIONAL_DEP_GROUPS: dict[str, tuple[str, ...]] = {
    "api": ("fastapi", "uvicorn", "multipart"),
    "batch": ("openpyxl",),
    "live": ("curl_cffi",),
    "js": ("playwright",),
    "vision": ("zxingcpp", "PIL"),
    "llm": ("anthropic",),
    "postgres": ("psycopg",),
}

_BARE_TOML_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TOML_TABLE_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]")


def _resolve_home(home: Path | None) -> Path:
    return (home if home is not None else Path.home()).expanduser()


def _validate_target(target: str) -> dict[str, Any]:
    meta = MCP_TARGETS.get(target)
    if meta is None:
        supported = ", ".join(sorted(MCP_TARGETS))
        raise ValueError(f"Unknown MCP target: {target!r}. Supported: {supported}")
    return meta


def resolve_target_path(target: str, home: Path | None = None) -> Path:
    meta = _validate_target(target)
    return meta["path"](_resolve_home(home))


def resolve_mcp_command(
    *,
    searxng_url: str | None = None,
    db_url: str | None = None,
    offline: bool = False,
    fixtures: str | None = None,
) -> tuple[str, list[str]]:
    """Resolve executable and arguments for launching pte-mcp."""
    args: list[str] = []
    if offline:
        args.append("--offline")
    if fixtures:
        args.extend(["--fixtures", str(fixtures)])
    if searxng_url:
        args.extend(["--searxng-url", str(searxng_url)])
    if db_url:
        args.extend(["--db", str(db_url)])

    bin_dir = Path(sys.executable).parent
    for candidate_name in ("pte-mcp", "pte-mcp.exe"):
        candidate = bin_dir / candidate_name
        if candidate.is_file():
            return str(candidate), args

    return sys.executable, ["-m", "pte.mcp_server", *args]


def build_mcp_entry(
    server_name: str = DEFAULT_SERVER_NAME,
    *,
    searxng_url: str | None = None,
    db_url: str | None = None,
    offline: bool = False,
    fixtures: str | None = None,
) -> dict[str, Any]:
    """Build standard MCP server configuration entry."""
    _ = server_name
    command, args = resolve_mcp_command(
        searxng_url=searxng_url,
        db_url=db_url,
        offline=offline,
        fixtures=fixtures,
    )
    return {"command": command, "args": args}


def _is_target_detected(target: str, home: Path) -> bool:
    meta = MCP_TARGETS[target]
    cfg_path: Path = meta["path"](home)
    if cfg_path.exists():
        return True
    detect_dir_fn = meta.get("detect_dir")
    if detect_dir_fn is not None:
        detect_dir: Path = detect_dir_fn(home)
        if detect_dir.exists():
            return True
    return False


def detect_installed_targets(home: Path | None = None) -> list[str]:
    """Return target IDs whose config file or parent config directory exists."""
    resolved_home = _resolve_home(home)
    return [t for t in MCP_TARGETS if _is_target_detected(t, resolved_home)]


def _read_json_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _read_toml_config(path: Path) -> tuple[str, dict[str, Any]]:
    if not path.is_file():
        return "", {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return raw, {}
    data = tomllib.loads(raw)
    return raw, data


def _toml_key(name: str) -> str:
    if _BARE_TOML_KEY_RE.match(name):
        return name
    return _toml_string(name)


def _toml_string(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\b", "\\b")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\f", "\\f")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _format_toml_section(section: str, server_name: str, entry: dict[str, Any]) -> str:
    header = f"[{section}.{_toml_key(server_name)}]"
    args_list = ", ".join(_toml_string(str(a)) for a in entry.get("args", []))
    lines = [
        header,
        f"command = {_toml_string(str(entry['command']))}",
        f"args = [{args_list}]",
    ]
    return "\n".join(lines) + "\n"


def _section_header_pattern(section: str, server_name: str) -> re.Pattern[str]:
    esc_section = re.escape(section)
    esc_name = re.escape(server_name)
    return re.compile(
        rf'^\s*\[\s*{esc_section}\s*\.\s*(?:{esc_name}|"{esc_name}"|\'{esc_name}\')\s*\]\s*(?:#.*)?$'
    )


def _upsert_toml_section(raw_text: str, section: str, server_name: str, block: str) -> str:
    header_re = _section_header_pattern(section, server_name)
    lines = raw_text.splitlines(keepends=True)
    start_idx: int | None = None
    end_idx: int = len(lines)

    for idx, line in enumerate(lines):
        if start_idx is None:
            if header_re.match(line):
                start_idx = idx
        else:
            if _TOML_TABLE_HEADER_RE.match(line):
                end_idx = idx
                break

    if start_idx is not None:
        prefix = "".join(lines[:start_idx])
        suffix = "".join(lines[end_idx:])
        if suffix and not block.endswith("\n\n"):
            if not suffix.startswith("\n"):
                block = block + "\n"
        new_text = prefix + block + suffix
    else:
        base = raw_text
        if base and not base.endswith("\n"):
            base += "\n"
        if base.strip():
            base += "\n"
        new_text = base + block

    # Validate result before allowing write
    tomllib.loads(new_text)
    return new_text


def _remove_toml_section(raw_text: str, section: str, server_name: str) -> tuple[str, bool]:
    header_re = _section_header_pattern(section, server_name)
    lines = raw_text.splitlines(keepends=True)
    start_idx: int | None = None
    end_idx: int = len(lines)

    for idx, line in enumerate(lines):
        if start_idx is None:
            if header_re.match(line):
                start_idx = idx
        else:
            if _TOML_TABLE_HEADER_RE.match(line):
                end_idx = idx
                break

    if start_idx is None:
        return raw_text, False

    prefix = "".join(lines[:start_idx]).rstrip("\n")
    suffix = "".join(lines[end_idx:]).lstrip("\n")
    if prefix and suffix:
        new_text = prefix + "\n\n" + suffix
    elif prefix:
        new_text = prefix + "\n"
    elif suffix:
        new_text = suffix
    else:
        new_text = ""

    tomllib.loads(new_text)
    return new_text, True


def _ensure_backup(path: Path) -> Path | None:
    if not path.is_file():
        return None
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    return backup


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def get_mcp_status(
    home: Path | None = None,
    server_name: str = DEFAULT_SERVER_NAME,
) -> list[dict[str, Any]]:
    """Return installation status for all supported MCP clients."""
    resolved_home = _resolve_home(home)
    statuses: list[dict[str, Any]] = []

    for target, meta in MCP_TARGETS.items():
        cfg_path: Path = meta["path"](resolved_home)
        detected = _is_target_detected(target, resolved_home)
        installed = False
        command: Any = None
        section_key = meta["key"]

        if cfg_path.is_file():
            try:
                if meta["format"] == "json":
                    data = _read_json_config(cfg_path)
                else:
                    _, data = _read_toml_config(cfg_path)
                servers = data.get(section_key)
                if isinstance(servers, dict) and server_name in servers:
                    entry = servers[server_name]
                    installed = True
                    if isinstance(entry, dict):
                        cmd = entry.get("command")
                        args = entry.get("args")
                        if cmd:
                            command = [cmd, *(args if isinstance(args, list) else [])]
            except Exception:
                installed = False
                command = None

        statuses.append(
            {
                "target": target,
                "label": meta["label"],
                "config_path": str(cfg_path),
                "detected": detected,
                "installed": installed,
                "command": command,
            }
        )

    return statuses


def install_mcp_target(
    target: str,
    *,
    server_name: str = DEFAULT_SERVER_NAME,
    home: Path | None = None,
    dry_run: bool = False,
    searxng_url: str | None = None,
    db_url: str | None = None,
    offline: bool = False,
    fixtures: str | None = None,
) -> dict[str, Any]:
    """Install or update Product Truth Engine MCP server config for a target client."""
    meta = _validate_target(target)
    cfg_path: Path = meta["path"](_resolve_home(home))
    section_key: str = meta["key"]
    entry = build_mcp_entry(
        server_name=server_name,
        searxng_url=searxng_url,
        db_url=db_url,
        offline=offline,
        fixtures=fixtures,
    )

    existed_before = False
    if meta["format"] == "json":
        data = _read_json_config(cfg_path)
        servers = data.get(section_key)
        if not isinstance(servers, dict):
            servers = {}
        existed_before = server_name in servers
        servers = dict(servers)
        servers[server_name] = entry
        updated_data = dict(data)
        updated_data[section_key] = servers
        new_content = json.dumps(updated_data, indent=2, ensure_ascii=False) + "\n"
    else:
        raw_text, data = _read_toml_config(cfg_path)
        servers = data.get(section_key)
        existed_before = isinstance(servers, dict) and server_name in servers
        block = _format_toml_section(section_key, server_name, entry)
        new_content = _upsert_toml_section(raw_text, section_key, server_name, block)

    backup_path: Path | None = None
    if not dry_run:
        backup_path = _ensure_backup(cfg_path)
        _atomic_write_text(cfg_path, new_content)

    action = (
        ("would_update" if existed_before else "would_install")
        if dry_run
        else ("updated" if existed_before else "installed")
    )
    result: dict[str, Any] = {
        "target": target,
        "label": meta["label"],
        "config_path": str(cfg_path),
        "server_name": server_name,
        "entry": entry,
        "action": action,
        "dry_run": dry_run,
        "backup_path": str(backup_path) if backup_path is not None else None,
    }
    if dry_run:
        result["preview"] = new_content
    return result


def uninstall_mcp_target(
    target: str,
    *,
    server_name: str = DEFAULT_SERVER_NAME,
    home: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove Product Truth Engine MCP server config from a target client."""
    meta = _validate_target(target)
    cfg_path: Path = meta["path"](_resolve_home(home))
    section_key: str = meta["key"]

    if not cfg_path.is_file():
        return {
            "target": target,
            "label": meta["label"],
            "config_path": str(cfg_path),
            "server_name": server_name,
            "removed": False,
            "action": "not_found",
            "dry_run": dry_run,
            "backup_path": None,
        }

    if meta["format"] == "json":
        data = _read_json_config(cfg_path)
        servers = data.get(section_key)
        if not isinstance(servers, dict) or server_name not in servers:
            return {
                "target": target,
                "label": meta["label"],
                "config_path": str(cfg_path),
                "server_name": server_name,
                "removed": False,
                "action": "not_installed",
                "dry_run": dry_run,
                "backup_path": None,
            }
        updated_data = dict(data)
        updated_servers = dict(servers)
        del updated_servers[server_name]
        updated_data[section_key] = updated_servers
        new_content = json.dumps(updated_data, indent=2, ensure_ascii=False) + "\n"
    else:
        raw_text, _ = _read_toml_config(cfg_path)
        new_content, found = _remove_toml_section(raw_text, section_key, server_name)
        if not found:
            return {
                "target": target,
                "label": meta["label"],
                "config_path": str(cfg_path),
                "server_name": server_name,
                "removed": False,
                "action": "not_installed",
                "dry_run": dry_run,
                "backup_path": None,
            }

    backup_path: Path | None = None
    if not dry_run:
        backup_path = _ensure_backup(cfg_path)
        _atomic_write_text(cfg_path, new_content)

    return {
        "target": target,
        "label": meta["label"],
        "config_path": str(cfg_path),
        "server_name": server_name,
        "removed": True,
        "action": "would_remove" if dry_run else "removed",
        "dry_run": dry_run,
        "backup_path": str(backup_path) if backup_path is not None else None,
    }


def _resolve_launcher_command(
    *,
    offline: bool = False,
    fixtures: str | None = None,
    searxng_url: str | None = None,
) -> list[str]:
    bin_dir = Path(sys.executable).parent
    cmd: list[str] | None = None
    for candidate_name in ("pte-app", "pte-app.exe"):
        candidate = bin_dir / candidate_name
        if candidate.is_file():
            cmd = [str(candidate)]
            break
    if cmd is None:
        cmd = [sys.executable, "-m", "pte.launcher"]

    if offline:
        cmd.append("--offline")
    if fixtures:
        cmd.extend(["--fixtures", str(fixtures)])
    if searxng_url:
        cmd.extend(["--searxng-url", str(searxng_url)])
    return cmd


def install_desktop_entry(
    *,
    home: Path | None = None,
    offline: bool = False,
    fixtures: str | None = None,
    searxng_url: str | None = None,
) -> dict[str, Any]:
    """Install Linux XDG .desktop entry and SVG icon for PTE Workbench."""
    resolved_home = _resolve_home(home)
    desktop_path = resolved_home / ".local" / "share" / "applications" / "pte-workbench.desktop"
    icon_dest = (
        resolved_home
        / ".local"
        / "share"
        / "icons"
        / "hicolor"
        / "scalable"
        / "apps"
        / "pte-workbench.svg"
    )
    icon_src = Path(__file__).resolve().parent / "web" / "favicon.svg"

    if not sys.platform.startswith("linux"):
        return {
            "supported": False,
            "installed": False,
            "desktop_file": str(desktop_path),
            "icon_file": str(icon_dest),
            "icon_installed": False,
            "reason": f"Desktop entries are only supported on Linux (current: {sys.platform})",
        }

    cmd_parts = _resolve_launcher_command(
        offline=offline,
        fixtures=fixtures,
        searxng_url=searxng_url,
    )
    exec_line = " ".join(shlex.quote(part) for part in cmd_parts)

    desktop_content = "\n".join(
        [
            "[Desktop Entry]",
            "Type=Application",
            "Name=PTE Workbench",
            "Comment=Product Truth Engine Workbench",
            f"Exec={exec_line}",
            "Icon=pte-workbench",
            "Terminal=false",
            "Categories=Development;Utility;",
            "StartupWMClass=pte-workbench",
            "",
        ]
    )
    _atomic_write_text(desktop_path, desktop_content)

    icon_installed = False
    if icon_src.is_file():
        icon_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(icon_src, icon_dest)
        icon_installed = True

    return {
        "supported": True,
        "installed": True,
        "desktop_file": str(desktop_path),
        "icon_file": str(icon_dest),
        "icon_installed": icon_installed,
        "exec": exec_line,
    }


def _check_optional_deps() -> dict[str, dict[str, Any]]:
    deps: dict[str, dict[str, Any]] = {}
    for group, modules in _OPTIONAL_DEP_GROUPS.items():
        missing = [m for m in modules if importlib.util.find_spec(m) is None]
        deps[group] = {
            "installed": len(missing) == 0,
            "modules": list(modules),
            "missing": missing,
        }
    return deps


def run_doctor(*, home: Path | None = None) -> dict[str, Any]:
    """Inspect Python environment, PTE version, optional dependencies, MCP clients, and desktop entry."""
    resolved_home = _resolve_home(home)
    desktop_path = resolved_home / ".local" / "share" / "applications" / "pte-workbench.desktop"
    mcp_status = get_mcp_status(home=resolved_home)
    return {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "platform": sys.platform,
        },
        "pte_version": __version__,
        "optional_deps": _check_optional_deps(),
        "mcp_clients": mcp_status,
        "desktop_entry": {
            "path": str(desktop_path),
            "installed": desktop_path.is_file(),
        },
    }
