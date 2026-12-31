#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/VladKepkin/search.git"
DEFAULT_INSTALL_DIR="${HOME}/.local/share/product-truth-engine"
BIN_DIR="${HOME}/.local/bin"

INSTALL_DIR="$DEFAULT_INSTALL_DIR"
FULL=0
MCP_ONLY=0
NO_MCP=0
NO_DESKTOP=0
MCP_TARGET="auto"

usage() {
  cat <<'EOF'
Product Truth Engine (PTE) installer

Usage:
  ./install.sh [options]
  curl -fsSL https://raw.githubusercontent.com/VladKepkin/search/main/install.sh | bash -s -- [options]

Options:
  --mcp-only             Install lightweight MCP server + CLI only (no Web UI / Batch / desktop shortcut)
  --full                 Install full extras: .[api,batch,live,vision,llm]
  --no-mcp               Skip automatic MCP configuration
  --no-desktop           Skip Linux desktop shortcut installation
  --mcp-target <target>  Target client for MCP install (default: auto)
  --dir <install_dir>    Clone/install directory (default: ~/.local/share/product-truth-engine)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mcp-only)
      MCP_ONLY=1
      NO_DESKTOP=1
      shift
      ;;
    --full)
      FULL=1
      shift
      ;;
    --no-mcp)
      NO_MCP=1
      shift
      ;;
    --no-desktop)
      NO_DESKTOP=1
      shift
      ;;
    --mcp-target)
      if [[ $# -lt 2 ]]; then
        echo "Error: --mcp-target requires a value." >&2
        exit 1
      fi
      MCP_TARGET="$2"
      shift 2
      ;;
    --mcp-target=*)
      MCP_TARGET="${1#*=}"
      shift
      ;;
    --dir)
      if [[ $# -lt 2 ]]; then
        echo "Error: --dir requires a value." >&2
        exit 1
      fi
      INSTALL_DIR="$2"
      shift 2
      ;;
    --dir=*)
      INSTALL_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

echo "==> Checking Python 3.11+..."
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 not found. Please install Python 3.11 or newer." >&2
  exit 1
fi

if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
  echo "Error: Python 3.11+ is required, found ${PY_VER}." >&2
  exit 1
fi

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "    Found Python ${PY_VER}"

is_pte_repo() {
  local dir="$1"
  [[ -f "${dir}/pyproject.toml" ]] && grep -Eq '^[[:space:]]*name[[:space:]]*=[[:space:]]*"pte"[[:space:]]*$' "${dir}/pyproject.toml"
}

if is_pte_repo "$(pwd)"; then
  PROJECT_DIR="$(pwd)"
  echo "==> Using current repository: ${PROJECT_DIR}"
else
  if ! command -v git >/dev/null 2>&1; then
    echo "Error: git not found. Please install git or run this script inside a cloned repository." >&2
    exit 1
  fi
  PROJECT_DIR="$INSTALL_DIR"
  if [[ -d "${PROJECT_DIR}/.git" ]]; then
    echo "==> Updating existing repository in ${PROJECT_DIR}..."
    git -C "$PROJECT_DIR" pull --ff-only
  elif [[ -e "$PROJECT_DIR" ]] && [[ -n "$(ls -A "$PROJECT_DIR" 2>/dev/null || true)" ]]; then
    echo "Error: ${PROJECT_DIR} exists and is not a git repository." >&2
    exit 1
  else
    echo "==> Cloning ${REPO_URL} into ${PROJECT_DIR}..."
    mkdir -p "$(dirname "$PROJECT_DIR")"
    git clone "$REPO_URL" "$PROJECT_DIR"
  fi
fi

VENV_DIR="${PROJECT_DIR}/.venv"
if [[ ! -d "$VENV_DIR" ]]; then
  echo "==> Creating virtual environment at ${VENV_DIR}..."
  python3 -m venv "$VENV_DIR"
else
  echo "==> Reusing virtual environment at ${VENV_DIR}"
fi

if [[ "$FULL" -eq 1 ]]; then
  EXTRAS=".[api,batch,live,vision,llm]"
elif [[ "$MCP_ONLY" -eq 1 ]]; then
  EXTRAS="."
else
  EXTRAS=".[api,batch]"
fi

echo "==> Upgrading pip and setuptools..."
"${VENV_DIR}/bin/pip" install -U pip setuptools

echo "==> Installing PTE (${EXTRAS})..."
(
  cd "$PROJECT_DIR"
  "${VENV_DIR}/bin/pip" install -e "$EXTRAS"
)

echo "==> Linking CLI commands into ${BIN_DIR}..."
mkdir -p "$BIN_DIR"
if [[ "$MCP_ONLY" -eq 1 ]]; then
  LINK_CMDS=(pte pte-mcp)
else
  LINK_CMDS=(pte pte-mcp pte-app)
fi
for cmd in "${LINK_CMDS[@]}"; do
  if [[ -x "${VENV_DIR}/bin/${cmd}" ]]; then
    ln -sf "${VENV_DIR}/bin/${cmd}" "${BIN_DIR}/${cmd}"
    echo "    Linked ${BIN_DIR}/${cmd} -> ${VENV_DIR}/bin/${cmd}"
  fi
done

case ":${PATH}:" in
  *":${BIN_DIR}:"*)
    PATH_MISSING=0
    ;;
  *)
    PATH_MISSING=1
    echo ""
    echo "Warning: ${BIN_DIR} is not in your PATH."
    echo "Add this line to your shell profile (~/.bashrc or ~/.zshrc):"
    echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
    echo ""
    ;;
esac

PTE_BIN="${VENV_DIR}/bin/pte"

if [[ "$NO_DESKTOP" -eq 0 && "$(uname -s)" == "Linux" ]]; then
  if "$PTE_BIN" install-desktop --help >/dev/null 2>&1; then
    echo "==> Installing Linux desktop entry..."
    "$PTE_BIN" install-desktop || echo "Warning: pte install-desktop returned a non-zero exit code." >&2
  else
    echo "==> Skipping desktop entry (pte install-desktop is not available in this build)."
  fi
fi

if [[ "$NO_MCP" -eq 0 ]]; then
  if "$PTE_BIN" install-mcp --help >/dev/null 2>&1; then
    echo "==> Configuring MCP (target: ${MCP_TARGET})..."
    "$PTE_BIN" install-mcp --target "$MCP_TARGET" || echo "Warning: pte install-mcp returned a non-zero exit code." >&2
  else
    echo "==> Skipping MCP setup (pte install-mcp is not available in this build)."
  fi
fi

echo ""
echo "================================================================"
echo " Product Truth Engine (PTE) installed successfully!"
echo "================================================================"
echo " Repository: ${PROJECT_DIR}"
echo " Virtualenv: ${VENV_DIR}"
echo ""
echo " Quick commands:"
if [[ "$MCP_ONLY" -eq 1 ]]; then
  echo "   pte-mcp       Start the MCP stdio server"
  echo "   pte install-mcp --target <client>  Connect another AI client"
  echo "   pte doctor    Check environment and MCP setup"
else
  echo "   pte-app       Launch the desktop Workbench app"
  echo "   pte serve     Start the local web UI / API server"
  echo "   pte doctor    Check environment, dependencies, and MCP setup"
fi
if [[ "$PATH_MISSING" -eq 1 ]]; then
  echo ""
  echo " Note: restart your terminal or export PATH=\"\$HOME/.local/bin:\$PATH\""
fi
echo "================================================================"
