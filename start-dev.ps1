$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; python -m pip install -r requirements.txt; uvicorn app.main:app --reload --host 0.0.0.0 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; python -m app.worker"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; python -m app.agent_worker"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend'; python -m app.policy_worker"
Set-Location "$Root\frontend"
npm install
npm run dev
