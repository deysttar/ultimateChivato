# Arranca la web de supervisión y abre el navegador en http://localhost:8600
param([int]$Puerto = 8600)
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) { & "$PSScriptRoot\instalar.ps1"; if ($LASTEXITCODE -ne 0) { exit 1 } }
Start-Job -ScriptBlock { param($p) Start-Sleep 4; Start-Process "http://localhost:$p" } -ArgumentList $Puerto | Out-Null
Write-Host "Vigía en http://localhost:$Puerto  (Ctrl+C para parar)" -ForegroundColor Green
& .venv\Scripts\python.exe web\servidor.py --puerto $Puerto @args
