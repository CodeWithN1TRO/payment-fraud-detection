$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 with the Windows launcher.' }
}
& $python -m pip install -r requirements-api.txt -c requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
Write-Host 'Open http://127.0.0.1:8000 after startup. Stop with Ctrl+C.'
& $python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000 --no-access-log
