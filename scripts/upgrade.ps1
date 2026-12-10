$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker Desktop is required.' }
docker compose version | Out-Null
python scripts/prepare_upgrade.py
if ($LASTEXITCODE -ne 0) { throw 'Upgrade environment preparation failed.' }
docker compose config --quiet
if ($LASTEXITCODE -ne 0) { throw 'Docker Compose configuration validation failed.' }
docker compose up -d postgres
if ($LASTEXITCODE -ne 0) { throw 'Could not start PostgreSQL.' }
$ready = $false
for ($i=0; $i -lt 60; $i++) {
    docker compose exec -T postgres pg_isready -U heteroforge -d heteroforge | Out-Null
    if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    Start-Sleep -Seconds 2
}
if (-not $ready) { throw 'PostgreSQL did not become ready; migration was not started.' }
& (Join-Path $PSScriptRoot 'backup.ps1')
if ($LASTEXITCODE -ne 0) { throw 'Backup failed; refusing to upgrade.' }
python scripts/rotate_postgres_password.py
if ($LASTEXITCODE -ne 0) { throw 'Database password rotation failed; inspect backups and .env.' }
python scripts/production_preflight.py
if ($LASTEXITCODE -ne 0) { throw 'Production preflight failed.' }
docker compose build migrate
if ($LASTEXITCODE -ne 0) { throw 'Migration image build failed.' }
docker compose run --rm migrate
if ($LASTEXITCODE -ne 0) { throw 'Database migration failed; do not roll forward until inspected.' }
$domainLine = Get-Content .env | Where-Object { $_ -match '^HETEROFORGE_DOMAIN=\S+' }
if ($domainLine.Count -gt 0) { docker compose --profile tls up -d --build --remove-orphans } else { docker compose up -d --build --remove-orphans }
if ($LASTEXITCODE -ne 0) { throw 'Application services failed to update.' }
$apiReady = $false
for ($i=0; $i -lt 90; $i++) {
    try { Invoke-RestMethod 'http://127.0.0.1:8080/api/health/ready' | Out-Null; $apiReady = $true; break } catch { Start-Sleep -Seconds 3 }
}
if (-not $apiReady) { throw 'Upgrade API did not become ready. Preserve backups and inspect docker compose logs.' }
$viewerLine = Get-Content .env | Where-Object { $_ -match '^HETEROFORGE_VIEWER_TOKEN=' } | Select-Object -First 1
$viewerToken = ($viewerLine -split '=', 2)[1]
$workerReady = $false
for ($i=0; $i -lt 60; $i++) {
    try {
        $worker = Invoke-RestMethod 'http://127.0.0.1:8080/api/agent/worker/status' -Headers @{ Authorization = "Bearer $viewerToken" }
        if ($worker.available) { $workerReady = $true; break }
    } catch { }
    Start-Sleep -Seconds 2
}
if (-not $workerReady) { throw 'API is ready but Agent Worker is offline. Inspect docker compose ps agent-worker and docker compose logs agent-worker.' }
$modelRuntimeReady = $false
try { $modelRuntimeReady = [bool]$worker.model_runtime.ready -or [int]$worker.model_runtime.active_project_endpoint_count -gt 0 } catch { }
if (-not $modelRuntimeReady) { Write-Warning 'Agent Worker is online, but no LLM endpoint is configured. ForgeShell will return explicit rule-based fallback responses, not autonomous LLM reasoning.' }
python scripts/install_cli.py
if ($LASTEXITCODE -ne 0) { throw 'ForgeShell command installation failed.' }
Write-Host 'Upgrade complete. API and Agent Worker are ready.'
exit 0
