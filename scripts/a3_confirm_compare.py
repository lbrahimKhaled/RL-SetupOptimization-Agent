"""A3-confirm comparison: the pre-registered endpoint and the secondary tables (docs/specs/A3_single_track_final.md,
section "A3-confirm", items 7-9). Reads only stored manifests and job results (no OCD, no driving):

    .venv/bin/python scripts/a3_confirm_compare.py [--new runs/a2_pilot/a3_s5confirm] [--s5 runs/a2_pilot/a3_s5]
        [--fix runs/a2_pilot/a3_s5fix] [--out DIR]
    -> <new root>/comparison.txt and comparison.json (a missing or partial root is marked INCOMPLETE, not an error)

Units: seconds, lower lap time = faster. Gains are always reference - pick, so > 0 = the pick is faster than lookup02.
Repeats 5-9 (the confirmatory data) are on the fresh seeds 920-929 of the new root, each pick paired by seed with
lookup02 of that root; repeats 0-4 (development data, used only for the pooled table) are a3_s5fix (rlfix,
rlfix_noactor) and a3_s5 (turbo) on seeds 900-909, each paired with lookup02 of its own root.
 (1) PRIMARY, pre-registered: g_r = mean over the seeds labelled for both of label(lookup02) - label(pick of repeat r);
     G(m) = mean of the g_r of repeats 5-9. SUCCESS iff G(rlfix) >= bar (0.40 s, the stored bar) AND G(rlfix) >= G(turbo).
     Printed beside it, not gating: t 95 % interval of the five g_r (df 4), picks at the bar, unreliable picks (>= 2
     unlabelled seeds of 10; their g_r is that of the labelled pairs).
 (2) secondary: fastest lap over the seeds of each pick (fastest deterministic flying lap, fastest clean stochastic lap
     of the 7 labelling laps), method mean over repeats, gain vs lookup02's fastest lap on the same seeds.
 (3) secondary: Welch 95 % intervals of method differences on the five repeats, rlfix vs turbo and rlfix vs rlfix_noactor
     (gain differences, > 0 = the first is faster).
 (4) secondary: pooled repeats 0-9 (ten per-repeat values per method; each repeat paired with lookup02 of its own seeds):
     mean with t interval (df 9), the same Welch intervals, and rlfix repeats 5-9 minus repeats 0-4.
The verdict is only evaluated when all 15 picks and both references have all 10 seeds run (else INCOMPLETE).
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a3 import s5, search            # noqa: E402
import a3_s5_compare as cmp                  # noqa: E402

OUT = REPO / 'runs/a2_pilot'
METHODS = search.CONFIRM_METHODS             # rlfix, rlfix_noactor, turbo
PRIMARY, RIVAL, ABLATION = 'rlfix', 'turbo', 'rlfix_noactor'
METRICS = (('g', 'pace gain g'), ('det_gain', 'fastest det lap gain'), ('sto_gain', 'fastest stochastic lap gain'))


def gains(vals, ref):
    """ref - v per value (None when either is missing): > 0 = faster than the reference."""
    return [None if v is None or ref is None else float(ref - v) for v in vals]


def period_row(row, ref):
    """One method over the five repeats of one period from a3_s5_compare.method_row and its reference summary."""
    return {'g': row['g_s'], 'label_mean_s': row['label_mean_s'], 'n_at_bar': row['n_at_bar'],
            'unreliable': row['unreliable'], 'n_results': row['n_results'], 'n_picks': row['n_picks'],
            'det': row['fast_det_s'], 'sto': row['fast_sto_s'],
            'det_gain': gains(row['fast_det_s'], ref['fast_det_s']), 'sto_gain': gains(row['fast_sto_s'], ref['fast_sto_s'])}


def mean_of(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def t_ci(v):
    """(mean, [lo, hi], n) two-sided 95 % t interval of the non-None values (df = n - 1)."""
    m, sd, n, ci = s5.t_interval([x for x in v if x is not None])
    return (None if n == 0 else m), ci, n


def compare_confirm(new_root, s5_root, fix_root):
    """The whole comparison. The new root must have a manifest; the old roots may be missing (pooled part omitted)."""
    new_root = Path(new_root)
    if not (new_root / 'manifest.json').exists():
        raise SystemExit(f'{new_root / "manifest.json"} missing: run `a3_s5.py plan --confirm` first')
    P, seeds, data = cmp.load_root(new_root)
    bar = P['rules']['bar_s']
    ref = cmp.summarize(data.get(P['alias'][s5.BAR_REF], {}), seeds)
    nat = cmp.summarize(data.get(P['alias'][s5.NATIVE], {}), seeds)
    new = {m: period_row(cmp.method_row(cmp.picks_of(P, data, seeds, m, repeats=search.CONFIRM_REPEATS), ref['labels'],
                                        seeds, bar), ref) for m in METHODS}
    n_rep = len(search.CONFIRM_REPEATS)
    complete = (ref['n_results'] == len(seeds) and nat['n_results'] == len(seeds) and
                all(r['n_picks'] == n_rep and all(n == len(seeds) for n in r['n_results']) for r in new.values()))
    G = {m: mean_of(r['g']) for m, r in new.items()}
    rule = {'bar_s': bar, 'G': G, 'rlfix_at_bar': G[PRIMARY] is not None and G[PRIMARY] >= bar,
            'rlfix_vs_turbo': G[PRIMARY] is not None and G[RIVAL] is not None and G[PRIMARY] >= G[RIVAL]}
    rule['success'] = bool(rule['rlfix_at_bar'] and rule['rlfix_vs_turbo'])
    old, old_res = None, None
    if Path(s5_root, 'manifest.json').exists() and Path(fix_root, 'manifest.json').exists():
        old_res = cmp.compare(Path(s5_root), Path(fix_root))
        old = {m: period_row(old_res['methods'][m], old_res['lookup02']) for m in METHODS}
    out = {'seeds': list(seeds), 'bar_s': bar, 'k_star': cmp.K_STAR, 'complete': bool(complete), 'rule': rule,
           'new_root': str(new_root), 'new': new, 'old': old,
           'references': {'lookup02': {k: ref[k] for k in ('mean_s', 'fast_det_s', 'fast_sto_s', 'n_labelled', 'n_results')},
                          'native': {k: nat[k] for k in ('mean_s', 'fast_det_s', 'fast_sto_s', 'n_labelled', 'n_results')}},
           'old_lookup02': None if old_res is None else old_res['lookup02'],
           'old_native_minus_lookup02': None if old_res is None else (
               None if None in (old_res['references']['native']['mean_s'], old_res['lookup02']['mean_s']) else
               old_res['references']['native']['mean_s'] - old_res['lookup02']['mean_s'])}
    out['contrasts_new'] = contrasts(new)
    if old is not None:
        pooled = {m: {k: old[m][k] + new[m][k] for k, _ in METRICS} for m in METHODS}
        out['pooled'] = {m: {k: {'values': v, 'mean_t_ci': t_ci(v)} for k, v in d.items()} for m, d in pooled.items()}
        out['contrasts_pooled'] = contrasts(pooled)
        out['rlfix_new_vs_old'] = {k: cmp.welch(new[PRIMARY][k], old[PRIMARY][k]) for k, _ in METRICS}
        out['contrasts_old'] = contrasts(old)
    return out


def contrasts(rows):
    """Welch (a - b, CI, df) of per-repeat values for rlfix vs turbo and rlfix vs rlfix_noactor, per metric."""
    return {f'{PRIMARY} - {o}': {k: cmp.welch(rows[PRIMARY][k], rows[o][k]) for k, _ in METRICS}
            for o in (RIVAL, ABLATION)}


# --- text ------------------------------------------------------------------------------------------------------------
def ci_txt(ci):
    return '-' if ci is None or any(x is None or math.isnan(x) for x in ci) else f'[{ci[0]:+.2f},{ci[1]:+.2f}]'


def text(res):
    f, fl, w = cmp.f, cmp.fl, cmp.w
    new, r = res['new'], res['rule']
    L = [f"A3-confirm: repeats 5-9 on fresh seeds {res['seeds'][0]}-{res['seeds'][-1]}, K* {res['k_star']}, "
         f"methods {', '.join(METHODS)}" + ('' if res['complete'] else '   INCOMPLETE (jobs missing: verdict not evaluated)'),
         f"gain = label(lookup02) - label(pick) [s], paired by seed, > 0 = faster than lookup02; bar {res['bar_s']} s",
         'pre-registered rule: SUCCESS iff G(rlfix) >= bar AND G(rlfix) >= G(turbo), G = mean over the five repeats', '',
         '(1) PRIMARY: pace gain per repeat (picks r5..r9), G, t 95 % interval (df 4), picks >= bar, unreliable picks',
         f"{'method':<14} {'g per repeat':<32} {'G':>6} {'t95 CI of g_r':>16} {'g>=bar':>6} {'unrel':>5}  label mean per repeat"]
    for m in METHODS:
        v = new[m]
        mean, ci, _ = t_ci(v['g'])
        L.append(f"{m:<14} {fl(v['g']):<32} {f(mean):>6} {ci_txt(ci):>16} {v['n_at_bar']:>4}/5 {sum(v['unreliable']):>5}  "
                 f"{fl(v['label_mean_s'], 3)}")
    verdict = ('NOT EVALUATED (incomplete)' if not res['complete'] else 'SUCCESS' if r['success'] else 'NOT MET')
    L += ['', f"rule: G(rlfix) {f(r['G'][PRIMARY], 3)} >= bar {r['bar_s']}: {r['rlfix_at_bar']};  G(rlfix) >= G(turbo) "
              f"({f(r['G'][PRIMARY], 3)} vs {f(r['G'][RIVAL], 3)}): {r['rlfix_vs_turbo']}  ->  {verdict}"
              + ('' if res['complete'] else f"   (so far: {'success' if r['success'] else 'not met'})")]
    L0, N0 = res['references']['lookup02'], res['references']['native']
    L += ['', f"(2) fastest lap over the 10 seeds (repeats 5-9); lookup02: det {f(L0['fast_det_s'])} stoch {f(L0['fast_sto_s'])}; "
              f"gain = lookup02 - pick",
          f"{'method':<14} {'det mean':>8} {'det best':>8} {'gain':>6} {'det per repeat':<34} {'sto mean':>8} {'sto best':>8} "
          f"{'gain':>6} {'sto per repeat'}"]
    for m in METHODS:
        v = new[m]
        db, sb = min([x for x in v['det'] if x is not None], default=None), min([x for x in v['sto'] if x is not None], default=None)
        L.append(f"{m:<14} {f(mean_of(v['det'])):>8} {f(db):>8} {f(mean_of(v['det_gain'])):>6} {fl(v['det']):<34} "
                 f"{f(mean_of(v['sto'])):>8} {f(sb):>8} {f(mean_of(v['sto_gain'])):>6} {fl(v['sto'])}")
    L += ['', '(3) Welch 95 % intervals on the five repeats, difference of per-repeat gains (> 0 = first is faster); '
              'columns: pace gain | fastest det gain | fastest stochastic gain']
    for k, c in res['contrasts_new'].items():
        L.append(f"  {k:<24} " + ' | '.join(w(c[mk]) for mk, _ in METRICS))
    if res['old'] is None:
        L += ['', '(4) pooled repeats 0-9: omitted (a3_s5 / a3_s5fix roots missing)']
    else:
        L += ['', '(4) pooled repeats 0-9 (0-4: a3_s5fix / a3_s5 on 900-909; 5-9: this root), ten per-repeat values per method']
        for mk, name in METRICS:
            L.append(f"  {name}: mean [t95 CI, df 9] and values")
            for m in METHODS:
                d = res['pooled'][m][mk]
                mean, ci, n = d['mean_t_ci']
                L.append(f"    {m:<14} {f(mean):>6} {ci_txt(ci):>14} (n {n})  {fl(d['values'])}")
        L.append('  Welch 95 % intervals, pooled: pace gain | fastest det gain | fastest stochastic gain')
        for k, c in res['contrasts_pooled'].items():
            L.append(f"    {k:<24} " + ' | '.join(w(c[mk]) for mk, _ in METRICS))
        L.append('  rlfix repeats 5-9 minus repeats 0-4 (Welch; < 0 = shrinkage vs the development repeats): '
                 + ' | '.join(w(res['rlfix_new_vs_old'][mk]) for mk, _ in METRICS))
        L.append('  repeats 0-4 alone (development data), Welch rlfix vs turbo / noactor, same three metrics:')
        for k, c in res['contrasts_old'].items():
            L.append(f"    {k:<24} " + ' | '.join(w(c[mk]) for mk, _ in METRICS))
    L += ['', f"references on the fresh seeds: lookup02 label mean {f(L0['mean_s'], 3)} ({L0['n_labelled']}/10), native "
              f"{f(N0['mean_s'], 3)} ({N0['n_labelled']}/10), det {f(N0['fast_det_s'])}, stoch {f(N0['fast_sto_s'])}; "
              f"native - lookup02 label {f(None if L0['mean_s'] is None or N0['mean_s'] is None else N0['mean_s'] - L0['mean_s'])} s "
              f"(> 0 = lookup02 faster; a3_s5 on 900-909: {f(res['old_native_minus_lookup02'])} s)"]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new', default=str(OUT / 'a3_s5confirm'))
    ap.add_argument('--s5', default=str(OUT / 'a3_s5'))
    ap.add_argument('--fix', default=str(OUT / 'a3_s5fix'))
    ap.add_argument('--out', help='directory for comparison.txt / .json (default: the new root)')
    a = ap.parse_args()
    res = compare_confirm(a.new, a.s5, a.fix)
    txt = text(res)
    out = Path(a.out) if a.out else Path(a.new)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'comparison.txt').write_text(txt)
    (out / 'comparison.json').write_text(json.dumps(res, indent=1, default=float))
    print(txt + f"-> {out / 'comparison.txt'}")


if __name__ == '__main__':
    main()
