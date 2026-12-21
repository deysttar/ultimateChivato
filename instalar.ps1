# Instala la web de supervisión en un entorno virtual (.venv). Ejecutar una vez.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = $null
foreach ($c in @("py -3.12", "py -3.11", "py -3.13", "python")) {
    $exe, $arg = $c.Split(" ", 2)
    if (Get-Command $exe -ErrorAction SilentlyContinue) {
        $v = & $exe $arg -c "import sys; print(sys.version_info[:2] >= (3, 10))" 2>$null
        if ($v -eq "True") { $py = $c; break }
    }
}
if (-not $py) { Write-Host "Falta Python 3.10 o superior: https://www.python.org/downloads/ (marca 'Add to PATH')" -ForegroundColor Red; exit 1 }
Write-Host "Usando $py" -ForegroundColor Cyan

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $exe, $arg = $py.Split(" ", 2)
    & $exe $arg -m venv .venv
}
& .venv\Scripts\python.exe -m pip install --upgrade pip
& .venv\Scripts\python.exe -m pip install -r requirements-web.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Error instalando dependencias" -ForegroundColor Red; exit 1 }
Write-Host "`nListo. Arranca la web con iniciar.bat (o .\iniciar.ps1)" -ForegroundColor Green
