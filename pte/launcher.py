"""Standalone desktop/browser launcher for PTE Workbench."""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import httpx

_APP_BROWSERS = (
    "google-chrome",
    "chromium",
    "chromium-browser",
    "brave-browser",
    "microsoft-edge",
)


def find_free_port(host: str = "127.0.0.1", start_port: int = 8000, max_tries: int = 100) -> int:
    """Return the first available TCP port starting at start_port."""
    for offset in range(max_tries):
        port = start_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(
        f"No free TCP port found on {host} in range {start_port}..{start_port + max_tries - 1}"
    )


def is_pte_running(host: str, port: int, timeout: float = 0.8) -> bool:
    """Return True if a healthy PTE HTTP server responds on host:port."""
    url = f"http://{host}:{port}/health"
    try:
        resp = httpx.get(url, timeout=timeout)
        if resp.status_code != 200:
            return False
        data = resp.json()
        return isinstance(data, dict) and data.get("status") == "ok"
    except Exception:
        return False


def open_workbench_window(url: str, *, app_window: bool = True) -> str:
    """Open the workbench URL in a chromeless app window or default browser."""
    if app_window:
        for browser in _APP_BROWSERS:
            executable = shutil.which(browser)
            if executable:
                subprocess.Popen(
                    [executable, f"--app={url}"],
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return browser

    webbrowser.open(url)
    return "browser"


def _build_url(host: str, port: int, tab: str | None = None) -> str:
    base = f"http://{host}:{port}/"
    if not tab:
        return base
    cleaned = tab.strip().lstrip("#")
    if not cleaned:
        return base
    return f"{base}#{cleaned}"


def launch_workbench(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    db_url: str | None = None,
    cache_dir: str | Path | None = None,
    offline: bool = False,
    fixtures: str | None = None,
    searxng_url: str | None = None,
    policy_path: str | None = None,
    js_fallback: bool = False,
    open_browser: bool = True,
    app_window: bool = True,
    tab: str | None = None,
    log_level: str = "warning",
) -> int:
    """Launch PTE Workbench server (or reuse an existing one) and open a window."""
    if is_pte_running(host, port):
        url = _build_url(host, port, tab)
        if open_browser:
            open_workbench_window(url, app_window=app_window)
        return 0

    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required: pip install 'pte[api]'", file=sys.stderr)
        return 1

    from .api import ApiConfig, create_app

    actual_port = find_free_port(host=host, start_port=port)
    config = ApiConfig(
        cache_dir=cache_dir or os.getenv("PTE_CACHE", ".pte_cache"),
        db_url=db_url,
        policy_path=policy_path,
        offline=offline,
        fixtures_path=fixtures,
        searxng_url=searxng_url,
        js_fallback=js_fallback,
    )
    app = create_app(config)
    uv_config = uvicorn.Config(
        app,
        host=host,
        port=actual_port,
        log_level=log_level,
        access_log=False,
    )
    server = uvicorn.Server(uv_config)

    thread = threading.Thread(target=server.run, name="pte-uvicorn", daemon=True)
    thread.start()

    deadline = time.monotonic() + 8.0
    ready = False
    while time.monotonic() < deadline:
        if not thread.is_alive():
            break
        if is_pte_running(host, actual_port):
            ready = True
            break
        time.sleep(0.1)

    if not ready:
        server.should_exit = True
        thread.join(timeout=2.0)
        print(f"Failed to start PTE Workbench server on {host}:{actual_port}", file=sys.stderr)
        return 1

    url = _build_url(host, actual_port, tab)
    print(f"PTE Workbench running at {url}", file=sys.stderr)
    if open_browser:
        open_workbench_window(url, app_window=app_window)

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():
        def _handle_sigterm(_signum: int, _frame: object) -> None:
            server.should_exit = True

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        while thread.is_alive():
            thread.join(timeout=0.3)
    except KeyboardInterrupt:
        server.should_exit = True
        thread.join(timeout=5.0)
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pte-app",
        description="Launch the Product Truth Engine Workbench",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="Preferred port (default: 8000)")
    ap.add_argument("--db", default=os.getenv("PTE_DATABASE_URL"), help="Database URL or SQLite path")
    ap.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"), help="Cache directory")
    ap.add_argument("--policy", default=os.getenv("PTE_DOMAIN_POLICY"), help="Domain policy YAML path")
    ap.add_argument("--offline", action="store_true", help="Disable live network fetching")
    ap.add_argument("--fixtures", help="Path to fixture index.json")
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"), help="SearXNG base URL")
    ap.add_argument("--js-fallback", action="store_true", help="Enable Playwright JS fallback")
    ap.add_argument("--no-browser", action="store_true", help="Do not open a browser window")
    ap.add_argument("--no-app-window", action="store_true", help="Open in default browser tab instead of app window")
    ap.add_argument("--tab", help="Initial UI tab to open (e.g. resolve, batch, review)")
    ap.add_argument("--log-level", default="warning", help="Uvicorn log level (default: warning)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return launch_workbench(
        host=args.host,
        port=args.port,
        db_url=args.db,
        cache_dir=args.cache,
        offline=args.offline,
        fixtures=args.fixtures,
        searxng_url=args.searxng_url,
        policy_path=args.policy,
        js_fallback=args.js_fallback,
        open_browser=not args.no_browser,
        app_window=not args.no_app_window,
        tab=args.tab,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    sys.exit(main())
