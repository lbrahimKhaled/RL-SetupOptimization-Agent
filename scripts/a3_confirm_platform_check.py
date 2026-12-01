"""Optional platform check before the PC joins the A3-confirm run: re-drive a few jobs the Mac already finished
(same setup, seed, job id, config) in a SEPARATE root and compare. Not part of the pre-registered run; it changes no
file of the run roots (root runs/a3_platform_check, outside runs/a2_pilot, so the seed guard does not see it).

    python scripts/a3_confirm_platform_check.py run [--n 2]     drive the jobs (a2_pilot scheduler, n processes), then compare
    python scripts/a3_confirm_platform_check.py compare [--n 2]  compare only (jobs already re-driven)

Jobs: the first n finished jobs of round_b1.json (the shared batch 1: the same 8 game setups on seeds 1500..) with a reliable
label and a frozen-driver report that completes its laps, one per setup, in list order (n = 2: setups on seeds 1500 and 1503). The platform check root starts with an empty cache, so the PC also rebuilds the QSS tables.

What differs between machines, and by how much (docs/handoff/A3_confirm_windows.md):
  QSS lap of the setup        pure compiled / numpy arithmetic: expect |diff| < 1e-6 s (QSS_TOL_S; W1 measured 1e-10 s Mac vs Linux)
  frozen-driver report laps   a deterministic closed-loop lap: expect agreement to ~0.05 s (FROZEN_TOL_S, a judgement)
  label (7-clean-in-30 mean)  the fine-tune is chaotic: another machine's float bits give another draw of the same distribution.
                              seed-to-seed sd at K* is sigma_seed = 0.177 s (S1 D-3), so the difference of two draws has
                              sd sqrt(2) sigma = 0.25 s; LABEL_TOL_S = 3 x 0.25 = 0.75 s flags only a gross difference.
                              Two jobs cannot show a bias of 0.1-0.2 s: a bias needs about n >= 8 pairs (se 0.09 s).
The verdict is advisory; it is Ibrahim's call whether to pool, to pool and flag the platform, or to keep the PC apart.
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.runs import read_json   # noqa: E402

CONFIRM = REPO / 'runs/a2_pilot/a3_confirm'
CHECK_ROOT = REPO / 'runs/a3_platform_check'
K_STAR = '10000'
QSS_TOL_S, FROZEN_TOL_S, LABEL_TOL_S = 1e-6, 0.05, 0.75
SIGMA_SEED_S = 0.17657269708275536          # a3_s1 analysis, d3_by_step[10000].sigma_seed_s


def jobdir(root, s):
    return Path(root) / 'jobs' / f"{s['group']}_{s['name']}_s{s['seed']}_{s['job_id']}"


def result_of(root, s):
    r = read_json(jobdir(root, s) / 'result.json')
    return r if r is not None and r.get('job') == s['job_id'] else None


def pick(n, root=CONFIRM):
    """First n specs of round_b1.json finished in `root` with a reliable K* label and a frozen-driver report with laps, one
    per setup name."""
    out, seen = [], set()
    for s in read_json(Path(root) / 'lists/round_b1.json')['jobs']:
        r = result_of(root, s)
        if r is None or s['name'] in seen:
            continue
        if not r['snapshots'][0]['label']['reliable'] or not r['frozen_report']['flying_s']:
            continue                                     # a reliable label, and a frozen driver that completes its laps
        seen.add(s['name'])
        out.append(s)
        if len(out) == n:
            break
    if len(out) < n:
        raise SystemExit(f'only {len(out)} finished batch-1 jobs with a reliable label in {root}')
    return out


def summary(r):
    snap = next(x for x in r['snapshots'] if str(x['step']) == K_STAR)
    return {'label': snap['label']['mean7_s'] if snap['label']['reliable'] else None,
            'clean': f"{snap['label']['n_clean']}/{snap['label']['attempts']}",
            'det_flying_mean': snap['report']['mean_flying_s'], 'det_n': snap['report']['n_flying'],
            'frozen_flying_mean': sum(r['frozen_report']['flying_s']) / max(len(r['frozen_report']['flying_s']), 1),
            'frozen_n': len(r['frozen_report']['flying_s']), 'qss_lap_s': r['qss_lap_s'],
            'line_qss_lap_s': r['line_qss_lap_s'], 'cache_key': r['tables']['cache_key'], 'wall_s': r['wall_s']}


def compare(specs, mac_root=CONFIRM, pc_root=CHECK_ROOT):
    """(text, flags): per job the Mac and this machine's numbers and differences, flags = what is beyond tolerance."""
    L, flags = [f'{"setup":<14}{"seed":>5}  {"label Mac":>9} {"label here":>10} {"diff":>7} | frozen mean diff | QSS lap diff | det mean diff | '
                f'cache key same | clean Mac/here'], []
    for s in specs:
        a, b = result_of(mac_root, s), result_of(pc_root, s)
        if a is None or b is None:
            L.append(f"{s['name'][:13]:<14}{s['seed']:>5}  missing result ({'Mac' if a is None else 'this machine'})")
            flags.append(f"{s['name']} s{s['seed']}: no result")
            continue
        x, y = summary(a), summary(b)
        dl = None if x['label'] is None or y['label'] is None else y['label'] - x['label']
        df, dq, dd = (y['frozen_flying_mean'] - x['frozen_flying_mean'], y['qss_lap_s'] - x['qss_lap_s'],
                      y['det_flying_mean'] - x['det_flying_mean'])
        L.append(f"{s['name'][:13]:<14}{s['seed']:>5}  {x['label'] or float('nan'):>9.3f} {y['label'] or float('nan'):>10.3f} "
                 f"{'-' if dl is None else format(dl, '+.3f'):>7} | {y['frozen_flying_mean']:>8.3f} {df:+.4f} | "
                 f"{y['qss_lap_s']:.6f} {dq:+.1e} | {y['det_flying_mean']:.3f} {dd:+.3f} | "
                 f"{'yes' if x['cache_key'] == y['cache_key'] else 'NO'} | {x['clean']} / {y['clean']}")
        if x['label'] is None or y['label'] is None:
            flags.append(f"{s['name']} s{s['seed']}: label reliable on one machine only")
        elif abs(dl) > LABEL_TOL_S:
            flags.append(f"{s['name']} s{s['seed']}: |label diff| {abs(dl):.3f} s > {LABEL_TOL_S} s")
        if abs(dq) > QSS_TOL_S:
            flags.append(f"{s['name']} s{s['seed']}: QSS lap differs by {dq:.2e} s > {QSS_TOL_S} s")
        if x['frozen_n'] != y['frozen_n'] or abs(df) > FROZEN_TOL_S:
            flags.append(f"{s['name']} s{s['seed']}: frozen-driver report differs ({df:+.4f} s, laps {x['frozen_n']}/{y['frozen_n']})")
    return '\n'.join(L), flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('run', 'compare'))
    ap.add_argument('--n', type=int, default=2)
    a = ap.parse_args()
    specs = pick(a.n)
    print('jobs: ' + ', '.join(f"{s['name']} s{s['seed']} {s['job_id']}" for s in specs))
    if a.cmd == 'run':
        import argparse as ap2
        import a2_pilot
        a2_pilot.cmd_run(ap2.Namespace(root=str(CHECK_ROOT), list=[CONFIRM / 'lists/round_b1.json'],
                                       only=[s['job_id'] for s in specs], procs=a.n, procs_max=a.n, smoke=False))
    text, flags = compare(specs)
    print(text)
    print(f'\nsigma_seed {SIGMA_SEED_S:.3f} s -> sd of a difference of two draws {math.sqrt(2) * SIGMA_SEED_S:.2f} s; tolerances: '
          f'QSS {QSS_TOL_S} s, frozen report {FROZEN_TOL_S} s, label {LABEL_TOL_S} s')
    print('PLATFORM CHECK: ' + ('nothing beyond tolerance' if not flags else 'FLAGGED\n  ' + '\n  '.join(flags)))
    print('(advisory: the labels are different draws, not copies; see docs/handoff/A3_confirm_windows.md)')


if __name__ == '__main__':
    main()
