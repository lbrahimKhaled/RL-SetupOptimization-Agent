# A3-confirm: continue the stopped run on the lab Windows PC (L5)

1 Dec 2026. The pre-registered A3-confirm run ("A3-confirm" in `docs/specs/A3_single_track_final.md`) stopped on the Mac in
search batch 3: 240 of 640 search jobs are finished, no S5 job yet. This hand-over lets the PC finish it with the same
protocol, same seeds, same chain (search, S5 on 920-929, comparison). 570 jobs are left (400 search + 170 S5); the Mac did
about 80-125 jobs/h at 8 processes. PowerShell commands below; **Git Bash users type `powershell` first.**

Rules: (1) one machine runs at a time: once the PC has started, the Mac's copy of the roots is stale and must not be resumed
(to move back, stop the PC, send the delta, merge, then resume: step 5). (2) Nothing in the protocol is edited; the PC must
stop on a difference, not work around it. (3) The `.ps1` files here were written without a PowerShell to run on the Mac:
read the first error you get and send it back.

## 1. On the Mac (done once)
```bash
cd /Users/ibrahimkhaled/Documents/RL-SetupOptimization-Agent-a2
pgrep -fl "a3_search|a2_pilot|a3_s5" ; git status --short     # nothing running; only "?? models_main"
git push -u origin a3-actor-fix                                # the branch is not on GitHub yet
git rev-parse HEAD                                             # note it: the PC must be on this commit
scripts/a3_confirm_bundle.sh                                   # -> ~/Downloads/a3_confirm_bundle_<stamp>.zip (+ .sha256, .manifest.txt)
```
`ocd_first_lap` needs no push: `origin/sf70h-f1` is already at `ee8668398d81711a4d529ff169b252989cdd9b7f`, the commit the Mac
run used. Copy the zip and its `.sha256` to the PC (USB, network, cloud). The zip is about 77 MB: the protocol, saved states,
QSS cache and result.json of the 240 finished jobs, the frozen S4 / A3-fix / S5 roots the checks and the comparison read, the
inputs (critic, A1 actor, R6b driver, R5 checkpoint), and the *names* of every other root's job directories (the seed guard
reads them). Job directories killed mid-run are left out on purpose: they are driven again from scratch.

## 2. On the PC (once)
Use short paths (the longest file path of a job is about 110 characters below the repo folder; Windows stops at 260). Below:
`C:\rl\RL-SetupOptimization-Agent-a2` and `C:\rl\ocd_first_lap`; keep the repo folder name, it is part of how stored paths are found.

**2.1 Repo (commit must equal the Mac's)**
```powershell
git -c core.autocrlf=false clone --branch a3-actor-fix https://github.com/lbrahimKhaled/RL-SetupOptimization-Agent.git C:\rl\RL-SetupOptimization-Agent-a2
cd C:\rl\RL-SetupOptimization-Agent-a2
git config core.autocrlf false
git rev-parse HEAD
```
**2.2 ocd_first_lap at the Mac's commit** (your existing checkout with the built `ocd_native*.pyd`; note `git branch --show-current` first if you want to go back)
```powershell
$env:OCD_FIRST_LAP = 'C:\rl\ocd_first_lap'
git -C $env:OCD_FIRST_LAP config core.autocrlf false
git -C $env:OCD_FIRST_LAP fetch origin
git -C $env:OCD_FIRST_LAP checkout --detach ee8668398d81711a4d529ff169b252989cdd9b7f
git -C $env:OCD_FIRST_LAP status --short          # no ' M' lines (ignored: ocd_native*.pyd, results\)
Get-ChildItem $env:OCD_FIRST_LAP\ocd_native*.pyd  # the Windows build must be there (platforms\windows\README.md)
```
**2.3 Python env** (the `ocdenv` of `platforms\windows\README.md`; `$env:OCD_ENV` if it is elsewhere). `env.ps1` puts it on PATH:
```powershell
. .\platforms\windows\env.ps1
& $OcdPython -c "import torch, numpy, scipy, gymnasium, stable_baselines3 as s, ocd_native, ocd_lap; print(torch.__version__, numpy.__version__, scipy.__version__, gymnasium.__version__, s.__version__)"
```
Mac: `2.14.1 2.5.0 1.18.0 1.4.0 2.9.0`. The PC has torch 2.11.0 (see section 6); the rest must match. `pip install` only what the line reports missing (`sb3-contrib==2.9.0`, `scipy==1.18.0`, ...).

**2.4 Unpack and verify** (standard library only; replace the zip name)
```powershell
& $OcdPython scripts\a3_confirm_bundle.py unpack C:\transfer\a3_confirm_bundle_STAMP.zip --into . --ocd-dir $OcdFirstLap
& $OcdPython scripts\a3_confirm_bundle.py verify
```
`unpack` checks the zip against its `.sha256` (or `--sha256 <hash the Mac printed>`; `Get-FileHash -Algorithm SHA256 <zip>` shows
it), every file against the manifest, prints the commit it was made at (must equal yours), and writes
`runs\.a3_confirm_bundle_manifest.json`. `--ocd-dir` copies the Mac's `results\Catalunya\safe_line.*` (the track line, a
generated file) into the ocd checkout only if absent (so the parallel jobs never race to create it), else says whether yours is identical (section 6). `verify` must say
`verify OK`.

**2.5 Pre-flight: changes nothing, starts nothing (about 10 s)**
```powershell
powershell -ExecutionPolicy Bypass -File platforms\windows\a3_confirm_chain.ps1 -CheckOnly
```
Must end with `check passed`. Expect: every line `[OK  ]` except NOTEs (package versions; whether the R5 QSS cache key of this
machine is in the shipped cache); `protocol.json of a3_confirm: the same hash as stored` (or `same protocol, differing only by
checkout paths`); `finished jobs in the root: 240; unfinished directories ...: 0`; for each of the 15 runs `batch 3 in flight ...
job ids reproduced`; round list b3: `119 jobs, 97 finished, 22 to run`. Any `FAIL`, `DIFFERS` or `DIFFER from the stored ones`: stop, send
the output. (Mac log for comparison: the same lines with 7 unfinished directories, the killed jobs.)

**2.6 Optional**
```powershell
& $OcdPython -m pytest -q tests\test_a3_portable.py tests\test_a3_confirm.py tests\test_a3_search.py tests\test_a3_s5.py tests\test_a3_s5_compare.py tests\test_a3_fix.py
```
Mac with the same bundle: `115 passed, 1 skipped` (the skip needs a file not in the bundle), about 30 s.
**Platform check** (2 jobs the Mac finished, re-driven in `runs\a3_platform_check`, about 6 min; it touches no run root):
```powershell
powershell -ExecutionPolicy Bypass -File platforms\windows\a3_confirm_chain.ps1 -PlatformCheck            # -PlatformJobs 8 for a stronger check
```
Read it with section 6. It decides nothing; whether to pool, flag or keep the PC apart is Ibrahim's.

## 3. Launch
```powershell
platforms\windows\start_detached.ps1 -Log runs\windows\a3_confirm_chain_stdout.log platforms\windows\a3_confirm_chain.ps1 -Procs 8
```
Hidden and detached (survives closing the window), keeps the PC from sleeping (not from a manual sleep, shutdown or Windows
Update restart: set Power & sleep to Never and pause updates). The chain log is **appended** to `runs\a2_pilot\a3_confirm_pc.log`;
`-Procs N` is the number of job processes (default 8 as on the Mac; one thread each, not part of the protocol; the PC has 32
threads, so 12-16 is possible if memory allows; watch Task Manager). A second chain on the same root is refused (lock file).
Steps and arguments are those of the Mac's `runs/a2_pilot/a3_confirm_chain.sh` (a test compares them there).

## 4. Watch, stop, resume
```powershell
Get-Content runs\a2_pilot\a3_confirm_pc.log -Tail 20 -Wait
& $OcdPython scripts\a3_confirm_status.py                    # batches per run, jobs finished of 640 + 170, jobs/h, ETA
powershell -ExecutionPolicy Bypass -File platforms\windows\stop_a3_confirm.ps1 -List    # what is running; without -List it stops it
```
ETA = jobs left / jobs per hour of the last hour; trust it after about 30 minutes. **Stop** = `stop_a3_confirm.ps1` (chain, scheduler,
job processes, QSS pool). It is safe at any moment: state files are written atomically at batch boundaries, a job counts only with
its `result.json`, so at most the running jobs (a few minutes each) are driven again from their start; a finished job never is.
**Resume** (also after a reboot or crash) = the launch command of section 3 again. If a job crashes it is retried once, then it
is unlabelled (the pre-registered rule), the same as on the Mac. The chain stops at the first failing step: read the last lines of the log.
If `S5` ever fails reading `launch_log.jsonl` (a half-written last line after a hard kill), delete that one line.

## 5. When it ends, and sending results back
The log ends with `== chain end`. Results: `runs\a2_pilot\a3_s5confirm\comparison.txt` (the pre-registered table, also `.json`),
`analysis.txt`. Send these three files and the log first. To bring everything back to the Mac:
```powershell
& $OcdPython scripts\a3_confirm_bundle.py delta --out C:\transfer\a3_confirm_return.zip --light   # new / changed files since the unpack; --light leaves out job policies and traces (*.pt, *.npz)
```
On the Mac (`merge` overwrites state, lists and logs, adds the new jobs, replaces the killed jobs' files, and refuses to replace a finished job's `result.json` by a different one):
```bash
cd /Users/ibrahimkhaled/Documents/RL-SetupOptimization-Agent-a2
.venv/bin/python scripts/a3_confirm_bundle.py merge ~/Downloads/a3_confirm_return.zip --into .
.venv/bin/python scripts/a3_confirm_compare.py        # reproduces comparison.txt from the merged files
```
To move the run back to the Mac before it is finished: `stop_a3_confirm.ps1`, delta without `--light`, merge, then the Mac chain.

## 6. Mixed Mac + PC jobs: what is and is not the same
- **Identical:** the protocol (the pre-registered configs, hash and guard), job ids, seeds, labels' definition, pickled optimiser
  states (numpy only), the QSS cache entries of setups already driven (read as shipped when the PC's reference line hashes the same:
  `check` says so in its R5-cache NOTE), and the R6b driver files (pinned by sha256). Stored absolute `/Users/...` paths are
  located below the checkout, never rewritten (`rlsetup/a2/paths.py`): job ids hash the stored strings.
- **Not identical, by nature:** a job is **not bit-identical across machines**. The repo's own per-platform goldens
  (`tests/platform_golden.py`) differ between Mac (clang) and Windows (MinGW GCC) for rollouts and QSS cache keys; torch is 2.11.0
  on the PC and 2.14.1 on the Mac; BLAS differs. The fine-tune is chaotic, so the same (setup, seed) gives another draw of the same
  distribution: sd of one label at K* is sigma_seed 0.177 s (S1 D-3), of a difference of two draws 0.25 s. The optimisers' next batches
  (GP, actor) also differ in the last bits from what the Mac would have proposed. Job `provenance.json` records the machine
  (`platform`, `python` string, ocd binary digest), so the pooled data can be split later.
- **Effect on the pre-registered rule:** none by construction for the primary endpoint: all S5 jobs (picks and lookup02 on
  920-929) run on the PC, paired by seed on one machine. In the search, the three methods of a repeat run in lockstep rounds,
  so a batch is on one machine for all methods of a repeat (batch 3: repeats 5-8 on the Mac, repeat 9 on the PC bar 2 jobs of rlfix). **Caveat for the secondary table** "rlfix repeats 5-9
  minus 0-4" and the pooled 0-9 means: repeats 0-4 are Mac data, 5-9's S5 is PC data, so a machine effect cannot be told from
  a shrinkage; read those as confounded unless the platform check shows nothing.
- **Platform check (2.6):** compares QSS lap (expect < 1e-6 s), the frozen driver's laps (about 0.05 s) and the label
  (flags only |diff| > 0.75 s = 3 x 0.25 s). Two jobs detect a broken PC set-up, not a bias of 0.1-0.2 s (that needs about 8 pairs:
  se 0.09 s). The 2 jobs: setups `xd2680676c891` (seed 1500) and `x0bdb558eda71` (seed 1503).
- **Reference line:** `check` prints the R5 cache key. If it says NOT in the run cache, this machine's reference line differs from the
  Mac's in the last bits, so the tables of every setup are rebuilt here (slower; same protocol, not a failure). Copying the Mac's
  `results\Catalunya\safe_line.*` (`--ocd-dir` in 2.4, only when absent) makes the track line identical; replacing a PC file that
  differs would change the track of other PC runs and their cache keys, so `unpack` never does it.

## 7. What changed in the code since the pre-registration commit e6c70ce (none of it changes a job id, seed, label or protocol hash)
`rlsetup/a2/paths.py` (new: find a stored path below the checkout; compare paths as `<REPO>/...`); `DriverSource` accepts POSIX and
Windows absolute strings and opens the checkout's copy (sha256 still pinned); `rl.load_a1` the same; `s1.freeze_manifest` accepts the
stored manifest of another machine when only checkout paths or the last digits of the critic annotation differ (`manifest_diff`;
every other difference is refused as before); `protocol_diff` normalises paths; state, method pickles and per-setup cache files are
written with `runs.replace_file` (retry when Windows holds the target); `a2_pilot.py`: interpreter, PYTHONPATH separator, no `pgrep`
on Windows, job provenance records the platform; `a3_search.py check`; `a3_s5.py` unchanged. New files: `scripts/a3_confirm_bundle.py|.sh`,
`a3_confirm_status.py`, `a3_confirm_platform_check.py`, `platforms/windows/a3_confirm_chain.ps1`, `stop_a3_confirm.ps1`, `tests/test_a3_portable.py`.
Tested on the Mac in a relocated copy (no `/Users` paths, `A3_LOCALIZE_STRICT=1`): bundle unpack, verify, `check`, comparison of the old S5 roots and the A3 tests.
**Not tested:** every `.ps1` (no PowerShell on the Mac; read by hand for Windows PowerShell 5.1), anything on Windows itself.
