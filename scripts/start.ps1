# Start the TrustML backend (port 8000) and UI (port 8501) on Windows.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
Start-Process -FilePath $py -ArgumentList "-m","uvicorn","api.main:app","--port","8000" -WorkingDirectory $root
Start-Sleep -Seconds 3
& $py -m streamlit run ui/app.py --server.port 8501
