[CmdletBinding()]
param(
    [int]$Port = 8088,
    [switch]$LocalOnly,
    [switch]$Research,
    [switch]$Rebuild
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $PWD '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    throw 'Create a Python 3.12 virtual environment in .venv first. See README.md.'
}
if ($Rebuild -or !(Test-Path -LiteralPath 'dist\index.html')) {
    if (!(Test-Path -LiteralPath 'node_modules\vite\bin\vite.js')) {
        npm.cmd ci
        if ($LASTEXITCODE) { throw 'npm ci failed' }
    }
    node node_modules/typescript/bin/tsc -b
    if ($LASTEXITCODE) { throw 'TypeScript build failed' }
    node node_modules/vite/bin/vite.js build
    if ($LASTEXITCODE) { throw 'Vite build failed' }
}
$env:LAB_RESEARCH = if ($Research) { '1' } else { '0' }
$bindAddress = if ($LocalOnly) { '127.0.0.1' } else { '0.0.0.0' }
Write-Host "Local URL  http://127.0.0.1:$Port/"
if (!$LocalOnly) {
    Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway } | ForEach-Object {
        Write-Host "LAN URL    http://$($_.IPv4Address.IPAddress):$Port/"
    }
}
Write-Host "Owner bootstrap file (local SQLite only)  backend/data_store/education/"
& $python -m uvicorn backend.education.app:app --host $bindAddress --port $Port
exit $LASTEXITCODE
