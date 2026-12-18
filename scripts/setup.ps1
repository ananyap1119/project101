# One-time setup on Windows. Run from the repository root:  .\scripts\setup.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    python -m venv .venv
    & .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
    & .\.venv\Scripts\python.exe -m playwright install chromium
    Push-Location dashboard
    try { npm ci } finally { Pop-Location }
    if (-not (Test-Path .env)) { Copy-Item .env.example .env }
    Write-Host "Setup complete. Edit .env to add keys, then run .\scripts\run-all.ps1"
} finally {
    Pop-Location
}
