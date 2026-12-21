# Instala la web de supervisión en un entorno virtual (.venv). Ejecutar una vez.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

$candidatos = @(@("py", "-3.12"), @("py", "-3.11"), @("py", "-3.13"), @("python"), @("python3"))
$py = $null
foreach ($c in $candidatos) {
    if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
    $extra = @($c | Select-Object -Skip 1)
    try { $v = & $c[0] @extra -c "import sys; print(sys.version_info[:2] >= (3, 10))" 2>$null } catch { $v = $null }
    if ($v -eq "True") { $py = $c; break }
}
if (-not $py) { Write-Host "Falta Python 3.10 o superior: https://www.python.org/downloads/ (marca 'Add to PATH')" -ForegroundColor Red; exit 1 }
Write-Host "Usando $($py -join ' ')" -ForegroundColor Cyan

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $extra = @($py | Select-Object -Skip 1)
    & $py[0] @extra -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "No se pudo crear .venv" -ForegroundColor Red; exit 1 }
}
& .venv\Scripts\python.exe -m pip install --upgrade pip
& .venv\Scripts\python.exe -m pip install -r requirements-web.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Error instalando dependencias" -ForegroundColor Red; exit 1 }
Write-Host "`nListo. Arranca la web con iniciar.bat (o .\iniciar.ps1)" -ForegroundColor Green
