# Stop the A3-confirm chain and everything it started: the chain's PowerShell, the scheduler python (a3_search.py /
# a3_s5.py), its job processes (scripts\a2_pilot.py job) and the QSS process pool. Resumable: state files are written
# atomically at batch boundaries and a job counts only with its result.json, so the jobs that were running (at most
# -Procs of them, a few minutes of work each) are driven again from their start by the next launch. A finished job is
# never repeated.
#
#   powershell -ExecutionPolicy Bypass -File platforms\windows\stop_a3_confirm.ps1          # stop
#   powershell -ExecutionPolicy Bypass -File platforms\windows\stop_a3_confirm.ps1 -List    # only list what would be stopped
# Resume = the launch command again (docs/handoff/A3_confirm_windows.md).
param([switch]$List)
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'env.ps1')
$Lock = Join-Path $Repo 'runs\a2_pilot\a3_confirm_chain.lock'
$all = @(Get-CimInstance Win32_Process)
$pat = 'a3_confirm_chain|scripts[\\/](a3_search|a3_s5|a3_confirm_compare|a2_pilot)\.py'
$roots = @($all | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match '^(python|powershell|pwsh)\.exe$' -and
                                 $_.CommandLine -and $_.CommandLine -match $pat })
$tree = @($roots | ForEach-Object { $_.ProcessId })
$ids = @($tree)
while ($ids.Count) {           # children too (job processes, the QSS pool); a visited set, as PIDs can be reused
    $ids = @($all | Where-Object { $ids -contains $_.ParentProcessId -and $tree -notcontains $_.ProcessId } | ForEach-Object { $_.ProcessId })
    $tree += $ids
}
$tree = @($tree | Where-Object { $_ -ne $PID } | Select-Object -Unique)
if (-not $tree.Count) {
    Write-Output 'nothing of the A3-confirm chain is running'
    if (-not $List) { Remove-Item -LiteralPath $Lock -ErrorAction SilentlyContinue }
    exit 0
}
$chain = @($tree | Where-Object { $id = $_; ($all | Where-Object { $_.ProcessId -eq $id }).CommandLine -match 'a3_confirm_chain' })
foreach ($id in $tree) {
    $cl = [string]($all | Where-Object { $_.ProcessId -eq $id }).CommandLine
    if ($cl.Length -gt 150) { $cl = $cl.Substring(0, 150) }
    $verb = if ($List) { 'would stop' } else { 'stopping' }
    Write-Output ('{0} {1,6} {2}' -f $verb, $id, $cl)
}
if ($List) { exit 0 }
foreach ($id in (@($chain) + @($tree | Where-Object { $chain -notcontains $_ }))) {     # the chain first: it must not start the next step
    Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
Remove-Item -LiteralPath $Lock -ErrorAction SilentlyContinue
$left = @(Get-CimInstance Win32_Process | Where-Object { $tree -contains $_.ProcessId } | ForEach-Object { $_.ProcessId })
$msg = "stopped $($tree.Count - $left.Count) of $($tree.Count) processes"
if ($left.Count) { $msg += "; still alive: $($left -join ', ') (run this again)" }
Write-Output $msg
