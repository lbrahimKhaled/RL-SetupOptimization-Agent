# In-game probe of the AC SF70H on THIS PC: brake test (full throttle to ~300 km/h, full brake to ~100 km/h) and power test (full throttle from ~100 km/h),
# on the longest straight of the loaded track, compared with our replica. It measures what the replica still needs and writes the values to set in
# rlsetup\ac\data.py (AcCarConfig). Test 3 (-Tests setup) checks the camber / toe / rod / wing clicks of the game's setup screen against the replica's
# translation: the probe writes 11 setup files from a template the game saved, you load them one by one in the game (see -Plan for the exact steps).
#
# Before (the probe asks you to confirm the first two, and the rest it checks):
#   - AC on track, Ferrari SF70H, any layout with a straight of 600 m or more (Barcelona GP: 880 m), sensors_par on, Vjoy controls, 100 FPS cap.
#   - ABS, traction control and stability control OFF; AUTOMATIC gearbox ON (the plugin does not report the aids, so you confirm them).
#   - ac_calibrate.ps1 done on this PC (runs\windows\ac\steering.json).
#   - The car stands on the straight or within 400 m of its start (the teleport needs the road height; or pass -HeightM).
#   - You at the keyboard, ready to stop AC: the server has no control watchdog. Keep the AC window visible (not covered by this window).
#   powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1            # asks YES / GO, then drives
#   powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1 -Plan      # offline plan only, nothing connects
#   powershell -ExecutionPolicy Bypass -File platforms\windows\ac\ac_car_probe.ps1 -Tests setup -Plan   # the setup test's files and in-game steps
# Extra arguments (a comma inside a value is split by `powershell -File`): from a PowerShell prompt run
#   & .\platforms\windows\ac\ac_car_probe.ps1 -ExtraArgs @('--set','brake_pedals=1.0,0.4')
#   & .\platforms\windows\ac\ac_car_probe.ps1 -Tests setup -ExtraArgs @('--setup-items','camber,toe,rod')     # no wing: the car is not driven
# Output (never overwritten): runs\windows\ac\car_probe_<stamp>.json (full result, sample traces), _summary.txt (the values to set and where) and
# _trace.jsonl (every telemetry packet). Without the replica on this PC the comparison is finished on the Mac:
#   python -m rlsetup.assetto.car_probe --analyze runs/windows/ac/car_probe_<stamp>.json      (PYTHONPATH=<ocd_first_lap-f1>)
#   AC_INSTALL  Assetto Corsa folder (default: D:\SteamLibrary\... if present, else Steam's default); the teleport app is in its apps\lua\rl_teleport
param(
    [string]$Tests = 'brake,power',
    [string]$Calibration = 'runs\windows\ac\steering.json',
    [string]$TeleportDir = '',
    [string]$Output = '',
    [double]$HeightM = [double]::NaN,
    [switch]$Plan,
    [switch]$NoReplica,
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\env.ps1')
Set-Location $Repo
if (-not (Test-Path $OcdPython)) { throw "no Python env at $OcdEnv (run platforms\windows\setup_pc.ps1 first)" }
$dir = 'runs\windows\ac'
New-Item -ItemType Directory -Force $dir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
if (-not $Output) { $Output = "$dir\car_probe_$stamp.json" }
$cmd = @('-m', 'rlsetup.assetto.car_probe', '--tests', $Tests)
if ($NoReplica) { $cmd += '--no-replica' }
if ($Plan) {
    $ErrorActionPreference = 'Continue'
    & $OcdPython @cmd @ExtraArgs
    exit $LASTEXITCODE
}
if (Test-Path $Output) { throw "$Output already exists. Delete or rename it, or pass another -Output." }
if (-not (Get-Process acs -ErrorAction SilentlyContinue)) { throw 'Assetto Corsa (acs.exe) is not running.' }
if ($Tests -match 'brake|power|setup') {
    if (-not (Test-Path $Calibration)) { throw "no steering calibration at $Calibration (run ac_calibrate.ps1 first, or pass -Calibration)" }
    $AcInstall = $env:AC_INSTALL
    if (-not $AcInstall) {
        $AcInstall = 'D:\SteamLibrary\steamapps\common\assettocorsa'
        if (-not (Test-Path $AcInstall)) { $AcInstall = 'C:\Program Files (x86)\Steam\steamapps\common\assettocorsa' }
    }
    if (-not $TeleportDir) { $TeleportDir = Join-Path $AcInstall 'apps\lua\rl_teleport' }
    $haveTeleport = Test-Path (Join-Path $TeleportDir 'rl_teleport.lua')
    # brake / power always teleport; the setup test only for its wing runs (the probe refuses by itself if they are asked for and the app is missing)
    if (-not $haveTeleport -and $Tests -match 'brake|power') {
        throw "CSP teleport app not found in $TeleportDir (run install_ac_plugin.ps1, or set AC_INSTALL / -TeleportDir)"
    }
    $cmd += @('--calibration', $Calibration)
    if ($haveTeleport) { $cmd += @('--teleport-dir', $TeleportDir) }
}
if (-not [double]::IsNaN($HeightM)) { $cmd += @('--height-m', "$HeightM") }
$cmd += @('--execute', '--host', '127.0.0.1', '--output', $Output)
$ErrorActionPreference = 'Continue'
& $OcdPython @cmd @ExtraArgs
$code = $LASTEXITCODE
Write-Host "result: $Output   summary: $($Output -replace '\.json$', '_summary.txt')"
exit $code
