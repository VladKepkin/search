#!/usr/bin/env bash
set -euo pipefail

# Lightweight 1-click installer for PTE MCP Server only (no Web UI / Batch / desktop app).
# Usage:
#   ./install-mcp.sh [--mcp-target gemini|antigravity|claude-desktop|cursor|codex|auto]
#   curl -fsSL https://raw.githubusercontent.com/VladKepkin/search/main/install-mcp.sh | bash

INSTALL_SCRIPT_URL="https://raw.githubusercontent.com/VladKepkin/search/main/install.sh"
SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" ]] && [[ -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if [[ -n "$SCRIPT_DIR" ]] && [[ -f "${SCRIPT_DIR}/install.sh" ]]; then
  exec "${SCRIPT_DIR}/install.sh" --mcp-only "$@"
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "Error: curl not found." >&2
  exit 1
fi

exec bash <(curl -fsSL "$INSTALL_SCRIPT_URL") --mcp-only "$@"
