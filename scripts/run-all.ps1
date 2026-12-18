# Start the API and the dashboard, each in its own window.
Start-Process powershell -ArgumentList "-NoExit", "-File", "$PSScriptRoot\run-backend.ps1"
Start-Process powershell -ArgumentList "-NoExit", "-File", "$PSScriptRoot\run-dashboard.ps1"
Write-Host "Backend:   http://127.0.0.1:8000"
Write-Host "Dashboard: http://localhost:5173"
