# Start the API on http://127.0.0.1:8000
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try { & .\.venv\Scripts\python.exe -m backend } finally { Pop-Location }
