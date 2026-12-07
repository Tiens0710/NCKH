param([int]$FrontendPort = 3000, [int]$BackendPort = 8000)
$ErrorActionPreference = 'Stop'
$projectPath = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$pythonPath = Join-Path $projectPath '.venv\Scripts\python.exe'
$nextPath = Join-Path $projectPath 'frontend\node_modules\next\dist\bin\next'
$nodePath = (Get-Command node).Source
$logPath = Join-Path $projectPath '.cache\multicam-servers'
New-Item -ItemType Directory -Force -Path $logPath | Out-Null
if (!(Test-Path -LiteralPath $pythonPath) -or !(Test-Path -LiteralPath $nextPath)) {
    throw 'Install the Python and frontend dependencies first.'
}

if (!(Get-NetTCPConnection -State Listen -LocalPort $BackendPort -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath $pythonPath -WorkingDirectory $projectPath -WindowStyle Hidden `
        -ArgumentList @('-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', $BackendPort) `
        -RedirectStandardOutput (Join-Path $logPath 'api.log') -RedirectStandardError (Join-Path $logPath 'api-error.log') | Out-Null
}

$previousBackend = $env:BACKEND_INTERNAL_URL
try {
    $env:BACKEND_INTERNAL_URL = "http://127.0.0.1:$BackendPort"
    if (!(Get-NetTCPConnection -State Listen -LocalPort $FrontendPort -ErrorAction SilentlyContinue)) {
        Start-Process -FilePath $nodePath -WorkingDirectory (Join-Path $projectPath 'frontend') -WindowStyle Hidden `
            -ArgumentList @($nextPath, 'dev', '--hostname', '127.0.0.1', '--port', $FrontendPort) `
            -RedirectStandardOutput (Join-Path $logPath 'web.log') -RedirectStandardError (Join-Path $logPath 'web-error.log') | Out-Null
    }
} finally {
    $env:BACKEND_INTERNAL_URL = $previousBackend
}

$ready = $false
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    try {
        $null = Invoke-RestMethod "http://127.0.0.1:$FrontendPort/api/multicam/runs" -TimeoutSec 2
        $ready = $true
        break
    } catch { Start-Sleep -Milliseconds 500 }
}
if (!$ready) { throw "Services did not become ready. Inspect logs in $logPath" }
Write-Output "Ready: http://localhost:$FrontendPort/multicam"
Write-Output "Logs: $logPath"
