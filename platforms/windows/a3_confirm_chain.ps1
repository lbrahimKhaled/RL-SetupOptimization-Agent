# A3-confirm chain on the lab Windows PC: the PowerShell twin of runs/a2_pilot/a3_confirm_chain.sh on the Mac
# (docs/specs/A3_single_track_final.md "A3-confirm"; steps and arguments are the same, so the result is the same
# pre-registered run). Resumable: running it again skips finished jobs and batches (state, manifests and job results are
# on disk); a job killed mid-run has no result.json and is driven again from its start.
#   1. search   rlfix, rlfix_noactor, turbo on repeats 5-9      root runs\a2_pilot\a3_confirm   (a3_search.py run --confirm)
#   2. S5       15 final picks + lookup02 + native on 920-929   root runs\a2_pilot\a3_s5confirm (a3_s5.py plan / run / analyse)
#   3. compare  pre-registered table -> runs\a2_pilot\a3_s5confirm\comparison.txt
#
#   powershell -ExecutionPolicy Bypass -File platforms\windows\a3_confirm_chain.ps1 -CheckOnly      # read-only pre-flight
#   platforms\windows\start_detached.ps1 -Log runs\windows\a3_confirm_chain_stdout.log platforms\windows\a3_confirm_chain.ps1 -Procs 8
#   platforms\windows\stop_a3_confirm.ps1                                                           # stop (resumable)
#
# -Procs N      concurrent job processes (default 8, as on the Mac; one thread each; not part of the protocol)
# -Log FILE     appended to (never overwritten); relative paths are relative to the repo (default runs\a2_pilot\a3_confirm_pc.log)
# -CheckOnly    run `a3_search.py check --confirm` (starts no job, writes nothing) and exit
# -PlatformCheck [-PlatformJobs N]  optional: re-drive N (default 2) jobs the Mac finished, in runs\a3_platform_check (not a run
#               root), and compare (scripts\a3_confirm_platform_check.py); then exit
# -Force        go on although ocd_first_lap is not at the commit the Mac run used (not recommended)
# Environment: OCD_ENV, OCD_FIRST_LAP as platforms\windows\env.ps1 (OCD_FIRST_LAP must be the sf70h-f1 checkout).
# Keeps the PC from sleeping while it runs (platforms\windows\ac\keep_awake.ps1; the Mac used caffeinate).
# Lock: runs\a2_pilot\a3_confirm_chain.lock (the PID); a second chain on the same root is refused, a dead one's lock is taken over.
param(
    [int]$Procs = 8,
    [string]$Log = 'runs\a2_pilot\a3_confirm_pc.log',
    [switch]$CheckOnly,
    [switch]$PlatformCheck,
    [int]$PlatformJobs = 2,
    [switch]$Force
)
$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch { }   # python prints UTF-8 (PYTHONUTF8 below)
. (Join-Path $PSScriptRoot 'env.ps1')
. (Join-Path $PSScriptRoot 'ac\keep_awake.ps1')
Set-Location $Repo
$ExpectedOcd = 'ee8668398d81711a4d529ff169b252989cdd9b7f'          # ocd_first_lap sf70h-f1, the Mac run's commit
$Py = $OcdPython
$env:A2_OCD_F1_WORKTREE = $OcdFirstLap                             # the job processes (scripts\a2_pilot.py) import this checkout
$env:PYTHONPATH = "$OcdFirstLap;$Repo"
$env:PYTHONUTF8 = '1'                                              # UTF-8 files and console like the Mac (default would be cp1252)
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'
$LogPath = if ([IO.Path]::IsPathRooted($Log)) { $Log } else { Join-Path $Repo $Log }
New-Item -ItemType Directory -Force -Path (Split-Path $LogPath -Parent) | Out-Null
$Lock = Join-Path $Repo 'runs\a2_pilot\a3_confirm_chain.lock'

function Log([string]$m) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"
    Write-Output $line
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
}

# One python step: output goes to the console and (appended) to the log; a failing step stops the chain (as `set -e`).
function Step {
    $target = $args[0]
    $rest = @($args | Select-Object -Skip 1)
    Log "RUN $target $($rest -join ' ')"
    & $Py (Join-Path $Repo $target) @rest 2>&1 | ForEach-Object { $s = "$_"; Add-Content -LiteralPath $LogPath -Value $s -Encoding UTF8; $s }
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "step failed (exit $code): $target $($rest -join ' ')" }
}

function Chain-Alive([int]$ProcessId) {
    $p = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction SilentlyContinue
    return [bool]($p -and $p.CommandLine -match 'a3_confirm_chain')
}

if (-not (Test-Path $Py)) { Write-Error "python not found: $Py (OCD_ENV, platforms\windows\setup_pc.ps1)"; exit 2 }
if (-not (Test-Path (Join-Path $OcdFirstLap 'ocd_lap\__init__.py'))) { Write-Error "ocd_first_lap not found: $OcdFirstLap (OCD_FIRST_LAP)"; exit 2 }
$ocd = if (Get-Command git.exe -ErrorAction SilentlyContinue) { (& git.exe -C $OcdFirstLap rev-parse HEAD 2>$null | Select-Object -First 1) } else { $null }
if ($ocd -ne $ExpectedOcd -and -not $Force) {
    Write-Error "ocd_first_lap is at '$ocd', the Mac run used $ExpectedOcd (branch sf70h-f1). Check out that commit, or -Force."
    exit 2
}

if ($CheckOnly) {
    Step scripts\a3_search.py check --confirm
    exit 0
}

if ($PlatformCheck) {
    Step scripts\a3_confirm_platform_check.py run --n $PlatformJobs
    exit 0
}

if (Test-Path $Lock) {
    $other = [int](Get-Content -LiteralPath $Lock -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($other -and $other -ne $PID -and (Chain-Alive $other)) { Write-Error "a chain is already running (PID $other, $Lock)"; exit 3 }
}
Set-Content -LiteralPath $Lock -Value $PID
Set-KeepAwake

$rc = 0
try {
    Log "== chain start  repo commit $(& git.exe -C $Repo rev-parse HEAD)  ocd $ocd  procs $Procs  host $env:COMPUTERNAME"
    Log '== 1/3 search (repeats 5-9; --confirm checks the protocol against a3_fix / a3_s4b and the seeds against the disk)'
    Step scripts\a3_search.py run --confirm --procs $Procs --procs-max $Procs
    Step scripts\a3_search.py status --confirm
    Log '== 2/3 S5 re-test on the fresh seeds 920-929 (final picks + lookup02 + native)'
    Step scripts\a3_s5.py plan --confirm
    Step scripts\a3_s5.py run --confirm --procs $Procs --procs-max $Procs
    Step scripts\a3_s5.py analyse --confirm
    Log '== 3/3 comparison'
    Step scripts\a3_confirm_compare.py
    Log '== chain end  -> runs\a2_pilot\a3_s5confirm\comparison.txt'
} catch {
    Log "== chain STOPPED: $_"
    $rc = 1
} finally {
    Remove-Item -LiteralPath $Lock -ErrorAction SilentlyContinue
}
exit $rc
