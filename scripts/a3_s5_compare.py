"""A3 S5 vs A3-fix S5: the per-method comparison table on seeds 900-909 (spec A3_single_track_final.md §0b (7) and the
"A3-fix" amendment). Reads only the stored manifests and job results of the two roots (no OCD, no driving):

    .venv/bin/python scripts/a3_s5_compare.py [--s5 runs/a2_pilot/a3_s5] [--fix runs/a2_pilot/a3_s5fix] [--out DIR]
    -> <fix root>/comparison.txt and comparison.json (a missing or partial fix root is marked, not an error)

Rows: rl, cmaes, turbo, qsscma = the a3_s5 picks (S4b / S4), rlfix, rlfix_noactor = the a3_s5fix picks; then the
single-setup references of a3_s5 (lookup02 = the bar reference, native, lookup01, pert4, residual_actor).
Two metrics, both over the 10 final seeds and K* = 10000 (units: seconds, lower = faster):
 (1) pre-registered pace: the label = mean of the 7 clean stochastic laps of one seed (None when < 7 clean in 30).
     Per pick: mean over its labelled seeds; g = label(lookup02) - label(pick), paired by seed (> 0 = faster than
     lookup02; the 0.40 s bar). A pick with >= 2 unlabelled seeds of 10 is unreliable (a3_s5 rule).
 (2) FASTEST LAP (post hoc, spec §0b (7)): per pick the fastest deterministic flying lap (any seed, also from an
     incomplete det episode) and the fastest clean stochastic lap (the 7 laps of the label) over the seeds.
     Reproduces the numbers of §0b (7) from the a3_s5 root (RL 83.40 / 85.80 best of 5, mean 83.86 / 86.00, ...).
Per method: mean over its repeats' picks, per-repeat values, best of the repeats, and the difference to lookup02.
Method vs rl (S4b): Welch difference of the per-repeat means (5 vs 5, indicative; the runs are not paired).
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rlsetup.a3 import s5, search            # noqa: E402

K_STAR = 10_000
OUT = REPO / 'runs/a2_pilot'
METHODS_S5 = ('rl', 'cmaes', 'turbo', 'qsscma')
METHODS_FIX = ('rlfix', 'rlfix_noactor')
REFS = ('lookup02', 'native', 'lookup01', 'pert4', 'residual_actor')
BASE = 'rl'                                  # the S4b RL arm: the comparison base of the A3-fix
BAR_REF = s5.BAR_REF


def load_root(root):
    """(protocol, seeds, data): data[setup][seed] = {'label', 'laps' (clean stochastic), 'flying' (det), 'full'}.
    Only jobs of the S5-final list with a result of this job id; a seed without result is absent."""
    root = Path(root)
    m = json.loads((root / 'manifest.json').read_text())
    P = m['protocol']
    jobs = json.loads((root / 'lists' / 's5_final.json').read_text())['jobs']
    data = {}
    for s in jobs:
        path = root / 'jobs' / f"{s['group']}_{s['name']}_s{s['seed']}_{s['job_id']}" / 'result.json'
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        if r.get('job') != s['job_id']:
            continue
        lab, _ = search.label_of(r, K_STAR)
        snap = next((x for x in r.get('snapshots', []) if int(x['step']) == K_STAR), None)
        d = {'label': lab, 'laps': [], 'flying': [], 'full': False}
        if snap is not None:
            d['laps'] = [float(x) for x in (snap['label'].get('laps_s') or [])]
            d['flying'] = [float(x) for x in (snap['report'].get('flying_s') or [])]
            d['full'] = snap['report']['n_flying'] >= snap['report']['n_flying_expected']
        data.setdefault(s['name'], {})[s['seed']] = d
    return P, tuple(P['final_seeds']), data


def summarize(by_seed, seeds):
    """One setup over `seeds`: labels {seed: label or None}, mean label, counts, fastest det / stochastic lap."""
    labels = {s: (by_seed[s]['label'] if s in by_seed else None) for s in seeds}
    got = [by_seed[s] for s in seeds if s in by_seed]
    ok = [v for v in labels.values() if v is not None]
    det = [x for d in got for x in d['flying']]
    sto = [x for d in got for x in d['laps']]
    n_un = sum(v is None for v in labels.values())
    return {'labels': labels, 'mean_s': float(np.mean(ok)) if ok else None, 'n_labelled': len(ok),
            'n_results': len(got), 'unreliable': n_un >= 2, 'det_full': sum(d['full'] for d in got),
            'fast_det_s': min(det) if det else None, 'fast_sto_s': min(sto) if sto else None}


def welch(a, b, level=.95):
    """(mean(a) - mean(b), [lo, hi], df) of a Welch interval over the non-None values; None if either has < 2."""
    from scipy.stats import t as student_t
    a, b = [float(x) for x in a if x is not None], [float(x) for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    se = math.sqrt(va + vb)
    d = float(np.mean(a) - np.mean(b))
    if se == 0:
        return d, [d, d], math.nan
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = student_t.ppf(.5 + level / 2, df) * se
    return d, [d - q, d + q], float(df)


def picks_of(P, data, seeds, method, n_rep=search.N_REPEATS, repeats=None):
    """[summary of the pick of repeat r or None] for r in range(n_rep), or in `repeats` (A3-confirm: 5-9); alias: pick ->
    its S5-final setup."""
    out = []
    for r in (range(n_rep) if repeats is None else repeats):
        name = P['alias'].get(s5.pick_name(method, r))
        out.append(summarize(data.get(name, {}), seeds) if name else None)
    return out


def mean_of(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def method_row(picks, ref_labels, seeds, bar_s):
    """Everything of one method from its per-repeat pick summaries."""
    g = [s5.paired(ref_labels, p['labels'], seeds) if p else None for p in picks]
    gm = [x['mean_s'] if x and x['n_pairs'] else None for x in g]
    ok = [x for x in gm if x is not None]
    det = [p and p['fast_det_s'] for p in picks]
    sto = [p and p['fast_sto_s'] for p in picks]
    return {'n_picks': sum(p is not None for p in picks), 'label_mean_s': [p and p['mean_s'] for p in picks],
            'g_s': gm, 'g_mean_s': float(np.mean(ok)) if ok else None, 'n_at_bar': sum(x >= bar_s for x in ok),
            'unreliable': [bool(p and p['unreliable']) for p in picks],
            'n_results': [p and p['n_results'] for p in picks], 'fast_det_s': det, 'fast_sto_s': sto,
            'fast_det_mean_s': mean_of(det), 'fast_sto_mean_s': mean_of(sto),
            'fast_det_best_s': min([x for x in det if x is not None], default=None),
            'fast_sto_best_s': min([x for x in sto if x is not None], default=None)}


def compare(s5_root, fix_root):
    """The whole comparison. fix_root may be missing / partial (then only the a3_s5 rows, or partial fix rows)."""
    P5, seeds, d5 = load_root(s5_root)
    bar = P5['rules']['bar_s']
    ref = summarize(d5.get(P5['alias'][BAR_REF], {}), seeds)
    nat = summarize(d5.get(P5['alias'][s5.NATIVE], {}), seeds)
    rows = {m: method_row(picks_of(P5, d5, seeds, m), ref['labels'], seeds, bar) for m in METHODS_S5}
    complete = True
    if fix_root is not None and (Path(fix_root) / 'manifest.json').exists():
        Pf, seeds_f, df = load_root(fix_root)
        if seeds_f != seeds:
            raise SystemExit(f'final seeds differ: {seeds_f} vs {seeds}')
        for m in METHODS_FIX:
            rows[m] = method_row(picks_of(Pf, df, seeds, m), ref['labels'], seeds, bar)
            complete &= all(n == len(seeds) for n in rows[m]['n_results'] if n is not None) and rows[m]['n_picks'] == 5
    else:
        complete = False
    refs = {}
    for n in REFS:
        s = summarize(d5.get(P5['alias'][n], {}), seeds)
        s['g'] = s5.paired(ref['labels'], s['labels'], seeds)
        refs[n] = s
    for m, r in rows.items():
        r['vs_rl'] = {k: (welch(r[k], rows[BASE][k]) if m != BASE else None) for k in
                      ('g_s', 'fast_det_s', 'fast_sto_s')}
    return {'seeds': list(seeds), 'bar_s': bar, 'k_star': K_STAR, 'complete': bool(complete), 's5_root': str(s5_root),
            'fix_root': None if fix_root is None else str(fix_root), 'methods': rows, 'references': refs,
            'lookup02': {k: ref[k] for k in ('mean_s', 'fast_det_s', 'fast_sto_s')}}


def f(x, d=2):
    return '-' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def fl(v, d=2):
    return '[' + ' '.join(f(x, d) for x in v) + ']'


def w(x):
    return '-' if x is None else f'{x[0]:+.2f} [{x[1][0]:+.2f},{x[1][1]:+.2f}]'


def text(res):
    M, L0 = res['methods'], res['lookup02']
    L = [f"A3 S5 vs A3-fix S5, seeds {res['seeds'][0]}-{res['seeds'][-1]}, K* {res['k_star']}"
         f"{'' if res['complete'] else '   INCOMPLETE (fix root missing or partial)'}",
         f"bar {res['bar_s']} s; g = label(lookup02) - label(pick) [s], paired by seed, > 0 = faster than lookup02",
         '', '(1) pre-registered pace (mean of 7 clean stochastic laps per seed; per pick mean over its seeds)',
         f"{'method':<14} {'picks':>5} {'label mean':>10} {'g per repeat':<32} {'g mean':>7} {'g>=bar':>6} "
         f"{'unrel':>5}  g vs rl S4b (Welch 95% CI)"]
    for m, r in M.items():
        L.append(f"{m:<14} {r['n_picks']:>5} {f(mean_of(r['label_mean_s']), 3):>10} {fl(r['g_s']):<32} "
                 f"{f(r['g_mean_s']):>7} {r['n_at_bar']:>4}/5 {sum(r['unreliable']):>5}  {w(r['vs_rl']['g_s'])}")
    L += ['', f"(2) FASTEST LAP over the seeds (post hoc, §0b (7)); lookup02: det {f(L0['fast_det_s'])}  "
              f"stoch {f(L0['fast_sto_s'])}",
          f"{'method':<14} {'det mean':>8} {'det best':>8} {'vs lu02':>7} {'det per repeat':<34} "
          f"{'sto mean':>8} {'sto best':>8} {'vs lu02':>7} {'sto per repeat':<34} {'vs rl S4b det / sto (Welch)'}"]
    for m, r in M.items():
        dd = None if r['fast_det_mean_s'] is None or L0['fast_det_s'] is None else L0['fast_det_s'] - r['fast_det_mean_s']
        ds = None if r['fast_sto_mean_s'] is None or L0['fast_sto_s'] is None else L0['fast_sto_s'] - r['fast_sto_mean_s']
        L.append(f"{m:<14} {f(r['fast_det_mean_s']):>8} {f(r['fast_det_best_s']):>8} {f(dd):>7} {fl(r['fast_det_s']):<34} "
                 f"{f(r['fast_sto_mean_s']):>8} {f(r['fast_sto_best_s']):>8} {f(ds):>7} {fl(r['fast_sto_s']):<34} "
                 f"{w(r['vs_rl']['fast_det_s'])} / {w(r['vs_rl']['fast_sto_s'])}")
    L += ['', "'vs lu02' = lookup02 - method (> 0 = faster than lookup02). Welch columns = method - rl S4b over the "
              "per-repeat values: for g > 0 = more gain; for the lap times < 0 = faster.",
          '', 'references (single setups)  label mean | g vs lookup02 | fastest det | fastest stoch | labelled/seeds']
    for n, r in res['references'].items():
        L.append(f"  {n:<14} {f(r['mean_s'], 3)} | {f(r['g']['mean_s'])} | {f(r['fast_det_s'])} | {f(r['fast_sto_s'])} | "
                 f"{r['n_labelled']}/{len(res['seeds'])}")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--s5', default=str(OUT / 'a3_s5'))
    ap.add_argument('--fix', default=str(OUT / 'a3_s5fix'))
    ap.add_argument('--out', help='directory for comparison.txt / .json (default: the fix root, else the s5 root)')
    a = ap.parse_args()
    fix = Path(a.fix)
    res = compare(Path(a.s5), fix if (fix / 'manifest.json').exists() else None)
    txt = text(res)
    out = Path(a.out) if a.out else (fix if res['fix_root'] else Path(a.s5))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'comparison.txt').write_text(txt)
    (out / 'comparison.json').write_text(json.dumps(res, indent=1, default=float))
    print(txt + f"-> {out / 'comparison.txt'}")


if __name__ == '__main__':
    main()
