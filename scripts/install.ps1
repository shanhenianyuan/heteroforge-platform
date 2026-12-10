$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker Desktop is required.' }
$nodeCommand = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCommand) { throw 'Node.js ^24.22.3 or >=26.13.1 is required for DSH alpha.4 TUI/Web UI.' }
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'npm is required to install the pinned DSH runtime.' }
$nodeText = (node --version).TrimStart('v')
try { $nodeVersion = [version]$nodeText } catch { throw "Cannot parse Node.js version: $nodeText" }
$nodeOk = (($nodeVersion.Major -eq 24) -and ($nodeVersion -ge [version]'24.22.3')) -or (($nodeVersion.Major -ge 26) -and ($nodeVersion -ge [version]'26.13.1'))
if (-not $nodeOk) { throw "DSH 0.2.3-alpha.4 requires Node.js ^24.22.3 or >=26.13.1; found $nodeText" }
docker compose version | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Docker Compose v2 is required.' }
if (Test-Path .env) { throw '.env already exists. Refusing to overwrite secrets; use scripts/upgrade.ps1.' }
function New-Secret {
    $bytes = New-Object byte[] 32
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    return ([BitConverter]::ToString($bytes).Replace('-', '').ToLowerInvariant())
}
$envText = @"
POSTGRES_PASSWORD=$(New-Secret)
HETEROFORGE_DATABASE_URL=
HETEROFORGE_ENV=production
HETEROFORGE_AUTH_ENABLED=true
HETEROFORGE_ADMIN_TOKEN=$(New-Secret)
HETEROFORGE_OPERATOR_TOKEN=$(New-Secret)
HETEROFORGE_VIEWER_TOKEN=$(New-Secret)
HETEROFORGE_AUDIT_HASH_SALT=$(New-Secret)
HETEROFORGE_API_RATE_LIMIT_RPM=600
HETEROFORGE_CORS_ORIGINS=http://localhost:8080,tauri://localhost,http://tauri.localhost
HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS={}
HETEROFORGE_TRUSTED_WORKFLOW_PLUGINS=
HETEROFORGE_TRUSTED_WORKFLOW_STEP_TYPES=
HETEROFORGE_AUTO_MIGRATE=false
HETEROFORGE_FRONTEND_BIND=127.0.0.1:8080
HETEROFORGE_DOMAIN=
"@
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllText((Join-Path $Root '.env'), $envText, $utf8NoBom)
try { (Get-Item (Join-Path $Root '.env')).Attributes = 'Hidden' } catch { }
python scripts/install_cli.py
if ($LASTEXITCODE -ne 0) { throw 'Could not install ForgeShell command.' }
python scripts/production_preflight.py
if ($LASTEXITCODE -ne 0) { throw 'Production preflight failed.' }
docker compose config --quiet
if ($LASTEXITCODE -ne 0) { throw 'Docker Compose configuration validation failed.' }
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { throw 'Could not start HeteroForge services.' }
Write-Host 'Waiting for API readiness...'
$apiReady = $false
for ($i=0; $i -lt 90; $i++) { try { Invoke-RestMethod 'http://127.0.0.1:8080/api/health/ready' | Out-Null; $apiReady = $true; break } catch { Start-Sleep -Seconds 3 } }
if (-not $apiReady) { throw 'HeteroForge API did not become ready. Run docker compose logs backend migrate.' }
$viewerLine = Get-Content (Join-Path $Root '.env') | Where-Object { $_ -match '^HETEROFORGE_VIEWER_TOKEN=' } | Select-Object -First 1
$viewerToken = ($viewerLine -split '=', 2)[1]
$workerReady = $false
for ($i=0; $i -lt 60; $i++) {
    try {
        $headers = @{ Authorization = "Bearer $viewerToken" }
        $worker = Invoke-RestMethod 'http://127.0.0.1:8080/api/agent/worker/status' -Headers $headers
        if ($worker.available) { $workerReady = $true; break }
    } catch { }
    Start-Sleep -Seconds 2
}
if (-not $workerReady) { throw 'API is ready but Agent Worker is offline. Inspect docker compose ps agent-worker and docker compose logs agent-worker.' }
$modelRuntimeReady = $false
try { $modelRuntimeReady = [bool]$worker.model_runtime.ready -or [int]$worker.model_runtime.active_project_endpoint_count -gt 0 } catch { }
if (-not $modelRuntimeReady) { Write-Warning 'Agent Worker is online, but no LLM endpoint is configured. ForgeShell will return explicit rule-based fallback responses, not autonomous LLM reasoning.' }
Write-Host 'HeteroForge API and Agent Worker are ready at http://127.0.0.1:8080'
Write-Host 'Admin credentials are stored in .env. Protect that file.'
Write-Host 'Open a new PowerShell window and type: hforge (DSH TUI)'
Write-Host 'Run: hforge web (official DSH Web UI at http://127.0.0.1:3080)'
Write-Host 'HeteroForge business Web workspace: http://127.0.0.1:8080'
exit 0
