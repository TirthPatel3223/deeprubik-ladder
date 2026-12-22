# The multi-puzzle test's job queue (docs/universal_network.md; plan of 2026-11-30): one GPU job at a time,
# detached from any terminal, in name order.
#
#   Start:   Start-Process powershell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File scripts\runs\multi_queue\runner.ps1" -WindowStyle Hidden
#   Stop:    create data\universal\queue_multi\STOP (the running job finishes first; a job that can pause is paused
#            with its own <tag>.pause file, see each job's script)
#   Status:  data\universal\queue_multi\runner.log, and NN_name.out / NN_name.done per job
#
# Jobs are scripts\runs\multi_queue\NN_name.cmd (one command line, run from the repository root). A job is done when
# data\universal\queue_multi\NN_name.done exists (it holds the exit code); delete that file to run the job again.
param([int]$WaitPid = 0)
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
$jobs = Join-Path $root "scripts\runs\multi_queue"
$state = Join-Path $root "data\universal\queue_multi"
New-Item -ItemType Directory -Force -Path $state | Out-Null
Set-Location $root
$log = Join-Path $state "runner.log"
function Note($m) { Add-Content -Path $log -Value ("{0:yyyy-MM-dd HH:mm:ss}  {1}" -f (Get-Date), $m) }
Note "runner started (pid $PID), waiting for pid $WaitPid"
if ($WaitPid -gt 0) { while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep 30 } }
while (-not (Test-Path (Join-Path $state "STOP"))) {
    $next = Get-ChildItem $jobs -Filter "*.cmd" | Sort-Object Name |
        Where-Object { -not (Test-Path (Join-Path $state ($_.BaseName + ".done"))) } | Select-Object -First 1
    if ($null -eq $next) { Note "no jobs left, runner exits"; break }
    $out = Join-Path $state ($next.BaseName + ".out")
    $line = ((Get-Content $next.FullName) | Where-Object { $_ -notmatch '^\s*(rem|::)' -and $_.Trim() -ne "" }) -join " "
    Note "start $($next.Name): $line"
    $p = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "$line > `"$out`" 2>&1" -WorkingDirectory $root `
        -WindowStyle Hidden -PassThru -Wait
    Set-Content -Path (Join-Path $state ($next.BaseName + ".done")) -Value $p.ExitCode
    Note "end $($next.Name): exit $($p.ExitCode)"
}
if (Test-Path (Join-Path $state "STOP")) { Note "STOP found, runner exits" }
