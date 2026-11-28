<#
.SYNOPSIS
Restart this checkout's CourtSense viewer and open the result library.
.DESCRIPTION
Stops the viewer on the selected port before starting the current code.
An unrelated listener is left running and reported as an error.
.PARAMETER NoBrowser
Start the server without opening a browser, for headless use.
#>
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 5050,
    [string]$Page = "library",
    [switch]$NoBrowser
)
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$url = "http://localhost:$Port/$Page"
$Host.UI.RawUI.WindowTitle = "CourtSense viewer :$Port"

function Test-Viewer {
    # A TCP probe: Invoke-WebRequest in Windows PowerShell spends seconds on
    # proxy detection, and /api/library scans every result directory.
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        return $client.ConnectAsync("127.0.0.1", $Port).Wait(500) -and $client.Connected
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

# Prefer the venv interpreter; fall back to the standalone Python with the
# venv's packages when the venv launcher is broken.
$venvPython = [IO.Path]::GetFullPath((Join-Path $projectRoot "volley_env_311/Scripts/python.exe"))
$standalonePython = [IO.Path]::GetFullPath((Join-Path $projectRoot ".python/cpython-3.11.14-windows-x86_64-none/python.exe"))
$env:PYTHONUTF8 = "1"
$python = $venvPython
$venvWorks = $false
if (Test-Path -LiteralPath $venvPython) {
    try {
        & $venvPython --version *> $null
        $venvWorks = $LASTEXITCODE -eq 0
    } catch { $venvWorks = $false }
}
if (-not $venvWorks) {
    $python = $standalonePython
    $env:PYTHONPATH = Join-Path $projectRoot "volley_env_311/Lib/site-packages"
}
if (-not (Test-Path -LiteralPath $python)) { throw "Missing Python: $python" }

# Inspect the port owner, not every Python process. The interpreter and script
# must identify this checkout before the process can be stopped. A venv can
# delegate to a system Python, so an absolute script path is authoritative.
# Older relative launches additionally require this checkout's interpreter.
$viewerScript = Join-Path $projectRoot "viewer.py"
$commandPrefix = '^(?:"[^"]+"|\S+)\s+(?:-[uB]\s+)*'
$absoluteScriptPattern = $commandPrefix + '(?:"' + [regex]::Escape($viewerScript) +
    '"|' + [regex]::Escape($viewerScript) + ')(?=\s|$)'
$relativeScriptPattern = $commandPrefix + '(?:"(?:\.[\\/])?viewer\.py"|(?:\.[\\/])?viewer\.py)(?=\s|$)'
$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
$owners = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
$viewerProcesses = @()
foreach ($ownerId in $owners) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerId"
    if ($null -eq $process) { continue }
    $absoluteMatch = $process.CommandLine -match $absoluteScriptPattern
    $legacyMatch = $process.ExecutablePath -in @($venvPython, $standalonePython) -and
        $process.CommandLine -match $relativeScriptPattern
    if ($process.Name -notin @("python.exe", "pythonw.exe") -or
        -not ($absoluteMatch -or $legacyMatch)) {
        throw "Port $Port belongs to another application (PID $ownerId). Nothing was stopped."
    }
    $viewerProcesses += Get-Process -Id $ownerId -ErrorAction SilentlyContinue
}
foreach ($process in $viewerProcesses) {
    Write-Host "Stopping viewer on port $Port (PID $($process.Id))..."
    Stop-Process -InputObject $process -Force
    if (-not $process.WaitForExit(10000)) { throw "Viewer did not stop within 10 seconds." }
}
for ($i = 0; $i -lt 40 -and (Test-Viewer); $i++) {
    Start-Sleep -Milliseconds 250
}
if (Test-Viewer) { throw "Port $Port is still occupied. Viewer was not started." }

$viewer = Start-Process -FilePath $python -ArgumentList @("`"$viewerScript`"", "--port", "$Port") `
    -WorkingDirectory $projectRoot -NoNewWindow -PassThru
Write-Host "Starting viewer on port $Port..."
$ready = $false
for ($i = 0; $i -lt 120; $i++) {
    if ($viewer.HasExited) {
        throw "Viewer exited with code $($viewer.ExitCode)."
    }
    if (Test-Viewer) { $ready = $true; break }
    Start-Sleep -Milliseconds 500
}
if (-not $ready) {
    Stop-Process -InputObject $viewer -Force -ErrorAction SilentlyContinue
    throw "Viewer did not start listening on port $Port within the startup timeout."
}
if (-not $NoBrowser) { Start-Process $url }
Write-Host "Viewer: $url"
Write-Host "Close this window to stop the viewer."
$viewer.WaitForExit()
