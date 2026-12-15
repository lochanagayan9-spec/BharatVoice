Write-Host "Starting BharatVoice server on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
python -m uvicorn P.api.main:app --host 127.0.0.1 --port 8000
