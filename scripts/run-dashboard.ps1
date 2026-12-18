# Start the dashboard on http://localhost:5173
$root = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $root "dashboard")
try { npm run dev } finally { Pop-Location }
