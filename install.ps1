# Product Truth Engine (PTE) Windows Installer
# One-liner:
#   irm https://raw.githubusercontent.com/VladKepkin/search/main/install.ps1 | iex
# Local:
#   .\install.ps1 [-McpOnly] [-Full] [-NoMcp] [-NoDesktop] [-McpTarget auto] [-Dir <path>]

param(
    [switch]$McpOnly,
    [switch]$Full,
    [switch]$NoMcp,
    [switch]$NoDesktop,
    [string]$McpTarget = "auto",
    [string]$Dir = (Join-Path $env:LOCALAPPDATA "ProductTruthEngine")
)

$ErrorActionPreference = "Stop"
$RepoUrl = "https://github.com/VladKepkin/search.git"

function Find-Python311 {
    $candidates = @(
        @{ Exe = "py"; Args = @("-3") },
        @{ Exe = "python"; Args = @() },
        @{ Exe = "python3"; Args = @() }
    )
    foreach ($c in $candidates) {
        if (Get-Command $c.Exe -ErrorAction SilentlyContinue) {
            try {
                & $c.Exe @($c.Args + @("-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)")) 2>$null
                if ($LASTEXITCODE -eq 0) {
                    return $c
                }
            } catch {
                continue
            }
        }
    }
    return $null
}

function Test-PteRepo {
    param([string]$PathToCheck)
    $pyproject = Join-Path $PathToCheck "pyproject.toml"
    if (-not (Test-Path $pyproject)) {
        return $false
    }
    $content = Get-Content -Path $pyproject -Raw
    return ($content -match '(?m)^\s*name\s*=\s*"pte"\s*$')
}

Write-Host "==> Checking Python 3.11+..." -ForegroundColor Cyan
$py = Find-Python311
if (-not $py) {
    Write-Error "Python 3.11 or newer was not found. Please install Python 3.11+ from https://www.python.org/downloads/."
}
$pyVer = & $py.Exe @($py.Args + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"))
Write-Host "    Found Python $pyVer ($($py.Exe))"

$currentDir = (Get-Location).Path
if (Test-PteRepo $currentDir) {
    $ProjectDir = $currentDir
    Write-Host "==> Using current repository: $ProjectDir" -ForegroundColor Cyan
} else {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-Error "git was not found. Please install Git for Windows or run this script inside a cloned repository."
    }
    $ProjectDir = $Dir
    if (Test-Path (Join-Path $ProjectDir ".git")) {
        Write-Host "==> Updating existing repository in $ProjectDir..." -ForegroundColor Cyan
        git -C $ProjectDir pull --ff-only
    } elseif ((Test-Path $ProjectDir) -and (Get-ChildItem -Path $ProjectDir -Force | Select-Object -First 1)) {
        Write-Error "$ProjectDir already exists and is not a git repository."
    } else {
        Write-Host "==> Cloning $RepoUrl into $ProjectDir..." -ForegroundColor Cyan
        $parent = Split-Path -Path $ProjectDir -Parent
        if ($parent -and -not (Test-Path $parent)) {
            New-Item -ItemType Directory -Path $parent -Force | Out-Null
        }
        git clone $RepoUrl $ProjectDir
    }
}

$VenvDir = Join-Path $ProjectDir ".venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$VenvPip = Join-Path $VenvScripts "pip.exe"
$VenvPte = Join-Path $VenvScripts "pte.exe"
$VenvPteApp = Join-Path $VenvScripts "pte-app.exe"

if (-not (Test-Path $VenvDir)) {
    Write-Host "==> Creating virtual environment at $VenvDir..." -ForegroundColor Cyan
    & $py.Exe @($py.Args + @("-m", "venv", $VenvDir))
} else {
    Write-Host "==> Reusing virtual environment at $VenvDir" -ForegroundColor Cyan
}

$Extras = if ($Full) { ".[api,batch,live,vision,llm]" } elseif ($McpOnly) { "." } else { ".[api,batch]" }

Write-Host "==> Upgrading pip and setuptools..." -ForegroundColor Cyan
& $VenvPip install -U pip setuptools

Write-Host "==> Installing PTE ($Extras)..." -ForegroundColor Cyan
Push-Location $ProjectDir
try {
    & $VenvPip install -e $Extras
} finally {
    Pop-Location
}

if (-not $McpOnly -and -not $NoDesktop -and (Test-Path $VenvPteApp)) {
    Write-Host "==> Creating 'PTE Workbench' shortcuts..." -ForegroundColor Cyan
    $shell = New-Object -ComObject WScript.Shell
    $shortcutLocations = @(
        (Join-Path ([Environment]::GetFolderPath("Desktop")) "PTE Workbench.lnk"),
        (Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs\PTE Workbench.lnk")
    )
    foreach ($lnkPath in $shortcutLocations) {
        try {
            $lnkDir = Split-Path -Path $lnkPath -Parent
            if (-not (Test-Path $lnkDir)) {
                New-Item -ItemType Directory -Path $lnkDir -Force | Out-Null
            }
            $shortcut = $shell.CreateShortcut($lnkPath)
            $shortcut.TargetPath = $VenvPteApp
            $shortcut.WorkingDirectory = $ProjectDir
            $shortcut.Description = "Product Truth Engine Workbench"
            $shortcut.Save()
            Write-Host "    Created $lnkPath"
        } catch {
            Write-Warning "Failed to create shortcut at ${lnkPath}: $_"
        }
    }
}

if (-not $NoMcp -and (Test-Path $VenvPte)) {
    $hasInstallMcp = $false
    try {
        & $VenvPte install-mcp --help *> $null
        $hasInstallMcp = ($LASTEXITCODE -eq 0)
    } catch {
        $hasInstallMcp = $false
    }
    if ($hasInstallMcp) {
        Write-Host "==> Configuring MCP (target: $McpTarget)..." -ForegroundColor Cyan
        & $VenvPte install-mcp --target $McpTarget
    } else {
        Write-Host "==> Skipping MCP setup (pte install-mcp is not available in this build)." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "================================================================" -ForegroundColor Green
Write-Host " Product Truth Engine (PTE) installed successfully!" -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Green
Write-Host " Repository: $ProjectDir"
Write-Host " Virtualenv: $VenvDir"
Write-Host ""
Write-Host " Quick commands:"
if ($McpOnly) {
    Write-Host "   `"$VenvScripts\pte-mcp.exe`"   Start the MCP stdio server"
    Write-Host "   `"$VenvPte`" install-mcp --target <client>  Connect another AI client"
    Write-Host "   `"$VenvPte`" doctor    Check environment and MCP setup"
} else {
    Write-Host "   `"$VenvPteApp`"       Launch the desktop Workbench app"
    Write-Host "   `"$VenvPte`" serve     Start the local web UI / API server"
    Write-Host "   `"$VenvPte`" doctor    Check environment, dependencies, and MCP setup"
}
Write-Host "================================================================" -ForegroundColor Green
