$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force backups | Out-Null
$stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$dbName = "heteroforge-db-$stamp.dump"
$dataName = "heteroforge-data-$stamp.tar.gz"
# Create archives inside containers and use docker compose cp: this preserves binary bytes
# on Windows PowerShell 5/7 and avoids text encoding in native stdout redirection.
docker compose exec -T postgres sh -lc "pg_dump -U heteroforge -d heteroforge -Fc > /tmp/$dbName"
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL backup failed.' }
docker compose cp "postgres:/tmp/$dbName" (Join-Path $Root "backups/$dbName")
if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $Root "backups/$dbName"))) { throw 'Could not copy PostgreSQL backup to host.' }
docker compose exec -T backend sh -lc "tar -C /var/lib/heteroforge -czf /tmp/$dataName ."
if ($LASTEXITCODE -ne 0) { throw 'Application data backup failed.' }
docker compose cp "backend:/tmp/$dataName" (Join-Path $Root "backups/$dataName")
if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $Root "backups/$dataName"))) { throw 'Could not copy application data backup to host.' }
docker compose exec -T postgres rm -f "/tmp/$dbName"
docker compose exec -T backend rm -f "/tmp/$dataName"
$dbPath = Join-Path $Root "backups/$dbName"
$dataPath = Join-Path $Root "backups/$dataName"
$hashDb = (Get-FileHash -Algorithm SHA256 $dbPath).Hash.ToLower()
$hashData = (Get-FileHash -Algorithm SHA256 $dataPath).Hash.ToLower()
"$hashDb  $dbName`n$hashData  $dataName" | Set-Content -Encoding ascii (Join-Path $Root "backups/heteroforge-backup-$stamp.sha256")
Write-Host "Backup complete: $dbPath and $dataPath"
