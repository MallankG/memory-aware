# Checks a package on Windows: install, offline start, upgrade and removal.
# Use a clean machine or a new user account. It stops if data of the engine already exists.
#
#   powershell -ExecutionPolicy Bypass -File check.ps1 PACKAGE [-From OLDER_PACKAGE] [-Model ALIAS]
#
# -From   upgrade from an older package. Without it, the same package is installed twice.
# -Model  also download, measure and serve a real model. Takes long and needs the network first.
param(
    [Parameter(Mandatory)] [string] $Package,
    [string] $From = $Package,
    [string] $Model
)
$ErrorActionPreference = 'Stop'
$program = Join-Path $env:LOCALAPPDATA 'Programs\memory-aware-engine'
$python = Join-Path $program 'python\python.exe'
$engine = Join-Path $program 'bin\engine.cmd'
$skipped = @()

function Step($text) { Write-Host "`n== $text" }
function Fail($text) { throw "FAILED: $text" }
function Run($what, [scriptblock] $command) {
    & $command
    if ($LASTEXITCODE -ne 0) { Fail "$what ended with $LASTEXITCODE" }
}
function Install($file) {
    $done = Start-Process (Resolve-Path $file) '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART' -Wait -PassThru
    if ($done.ExitCode -ne 0) { Fail "the installer ended with $($done.ExitCode)" }
}
function Remove($options) {
    # The uninstaller continues in a copy of itself, so wait for the folder instead.
    Start-Process (Join-Path $program 'unins000.exe') "/VERYSILENT /SUPPRESSMSGBOXES $options" -Wait
    for ($i = 0; (Test-Path $program) -and $i -lt 120; $i++) { Start-Sleep 1 }
    if (Test-Path $program) { Fail "$program is left" }
}

if (Test-Path $program) { Fail 'The engine is already installed. Remove it first.' }

Step 'Install'
Install $From
$models = & $python -I -B -c 'from engine_app.platforms.common.directories import standard_paths as p; print(p().models)'
$data = Split-Path (Split-Path $models)
if (Test-Path $data) {
    Remove ''
    Fail "$data already exists. Use a new user account, so that nothing is lost."
}
Run 'engine version' { & $engine version }
Run 'engine --help' { & $engine --help | Out-Null }
$path = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($path -split ';') -notcontains (Split-Path $engine)) { Fail 'the command is not in PATH' }

Step 'Doctor. Missing keys and models are expected here'
Run 'engine doctor' { & $engine doctor }

$options = @()
if ($Model) {
    Step "Download and measure $Model"
    Run 'engine pull' { & $engine pull $Model }
    Run 'engine calibrate' { & $engine calibrate $Model }
    $options = @('--serve', $Model)
} else {
    $skipped += 'a real model: run again with -Model ALIAS'
}

Step 'Start offline'
Read-Host 'Disconnect this computer from every network, then press Enter'
Run 'the self test' { & $python -I -B (Join-Path $program 'selftest.py') --offline @options }
Read-Host 'You can connect it again. Press Enter'

Step 'Upgrade'
if ($From -eq $Package) {
    $skipped += 'upgrade from an older version: the same package was used twice'
}
New-Item -ItemType Directory -Force $models | Out-Null
$marker = Join-Path $models 'marker'
Set-Content $marker 'keep'
$old = Join-Path $program 'python\file-of-the-old-version'
Set-Content $old ''
Install $Package
if (Test-Path $old) { Fail 'files of the old version are left' }
if (-not (Test-Path $marker)) { Fail 'the upgrade deleted the models folder' }
Run 'the self test' { & $python -I -B (Join-Path $program 'selftest.py') }

Step 'Remove and keep the models'
Remove ''
if (-not (Test-Path $marker)) { Fail 'the models folder is gone' }
$path = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($path -split ';') -contains (Split-Path $engine)) { Fail 'the command is still in PATH' }

Step 'Install again, then remove with the models'
Install $Package
Remove '/DELETEMODELS'
if (Test-Path $models) { Fail 'the models folder is left' }

Write-Host "`nAll checks passed."
if ($skipped) { Write-Host "NOT TESTED:`n  - $($skipped -join "`n  - ")" }
