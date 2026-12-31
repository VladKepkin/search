# Lightweight 1-click installer for PTE MCP Server only (Windows PowerShell).
# One-liner:
#   irm https://raw.githubusercontent.com/VladKepkin/search/main/install-mcp.ps1 | iex
# Local:
#   .\install-mcp.ps1 [-McpTarget auto]

$ErrorActionPreference = "Stop"
$InstallScriptUrl = "https://raw.githubusercontent.com/VladKepkin/search/main/install.ps1"

if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot "install.ps1"))) {
    & (Join-Path $PSScriptRoot "install.ps1") -McpOnly @args
    exit $LASTEXITCODE
}

$tmpScript = Join-Path ([System.IO.Path]::GetTempPath()) ("pte-install-" + [System.Guid]::NewGuid().ToString("N") + ".ps1")
try {
    Invoke-RestMethod -Uri $InstallScriptUrl -OutFile $tmpScript
    & $tmpScript -McpOnly @args
    exit $LASTEXITCODE
} finally {
    if (Test-Path $tmpScript) {
        Remove-Item -Path $tmpScript -Force -ErrorAction SilentlyContinue
    }
}
