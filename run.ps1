# Launch the CMB sonification app.
$ErrorActionPreference = "Stop"
$venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venv)) {
    Write-Host "No .venv found. Creating one with Python 3.11..." -ForegroundColor Yellow
    uv venv --python 3.11 (Join-Path $PSScriptRoot ".venv")
    uv pip install --python $venv -r (Join-Path $PSScriptRoot "requirements.txt")
}
& $venv -m streamlit run (Join-Path $PSScriptRoot "app.py")
