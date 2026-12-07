# One-click presentation launcher.
# Usage:  powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
#         (add -Stop to shut everything down)
param([switch]$Stop)
Set-Location $PSScriptRoot

if ($Stop) {
    docker compose -f docker-compose.demo.yml down 2>$null
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'run_server.py' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Write-Host "Demo stopped." -ForegroundColor Yellow
    exit
}

Write-Host "== Carbon-Aware Scheduler demo ==" -ForegroundColor Green

# Free ports 3000/8000/9091 from the full Docker stack if it is running
docker compose down 2>$null | Out-Null

# 1. App + web dashboard (host, port 8000)
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'run_server.py' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
$env:PYTHONIOENCODING = "utf-8"
Start-Process python -ArgumentList "run_server.py" -WindowStyle Minimized
Write-Host "Starting app on :8000 ..."
for ($i = 0; $i -lt 30; $i++) {
    try { Invoke-RestMethod http://localhost:8000/api/health -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 }
}

# 2. Monitoring (Prometheus + Grafana)
Write-Host "Starting Prometheus + Grafana ..."
docker compose -f docker-compose.demo.yml up -d
for ($i = 0; $i -lt 60; $i++) {
    try { Invoke-RestMethod http://localhost:3000/api/health -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 }
}

# 3. Seed a few jobs so the dashboards are not empty
$jobs = @(
    @{type="training";  model="BERT-base"; urgency="batch"; estimated_duration_hours=4},
    @{type="inference"; model="ResNet-50"; urgency="realtime"; estimated_duration_hours=1},
    @{type="fine-tuning"; model="GPT-2"; urgency="background"; estimated_duration_hours=6}
)
foreach ($j in $jobs) {
    try { Invoke-RestMethod http://localhost:8000/api/jobs -Method Post -ContentType "application/json" -Body ($j | ConvertTo-Json) | Out-Null } catch {}
}

# 4. Open everything
Start-Process "http://localhost:8000/"
Start-Process "http://localhost:3000/d/carbon-scheduler/carbon-scheduler?refresh=5s&kiosk"
Start-Process "http://localhost:8000/docs"
Write-Host "Ready:  App http://localhost:8000   Grafana http://localhost:3000   Stop: .\start_demo.ps1 -Stop" -ForegroundColor Green
