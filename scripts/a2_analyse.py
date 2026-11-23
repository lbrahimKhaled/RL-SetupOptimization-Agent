"""A2 round-1 analysis (spec §4, review A9, A10, A15-A17): reads the job results of the given lists, writes
<root>/analysis.json and prints Markdown tables (the write-up in docs/results/a2_pilot.md is made from them).

    PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1:. .venv/bin/python scripts/a2_analyse.py \
        --list runs/a2_pilot/lists/c0.json --list runs/a2_pilot/lists/round1_c234.json [--list .../round1_c1.json]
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
from rlsetup.a2 import analysis as A          # noqa: E402
from rlsetup.runs import read_json, write_json  # noqa: E402
import a2_pilot as R                          # noqa: E402


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '-'
    return f'{x:.{d}f}' if isinstance(x, float) else str(x)


def load(lists, root):
    rows = []
    for spec in R.load_specs(lists):
        r = read_json(R.job_dir(root, spec) / 'result.json')
        if r is not None and r.get('job') == spec['job_id']:
            rows.append((spec, r))
    return rows


def game_nn(P):
    """Distance (p, Euclidean) of each row to the nearest unique real game setup on the Barcelona layouts, and the
    L2 norm of the part of p outside the round-E support box."""
    from rlsetup.a2 import critic_link
    d = critic_link.c3_data()
    rows = np.flatnonzero(np.isin(d.track_key.astype(str), critic_link.BARCELONA_LAYOUTS))
    U = np.unique(np.round(d.p[rows].astype(float), 8), axis=0)
    lo, hi = critic_link.bundle().support_box()
    nn = np.array([np.sqrt(((U - p) ** 2).sum(1)).min() for p in P])
    out = np.array([np.linalg.norm(np.maximum(lo - p, 0) + np.maximum(p - hi, 0)) for p in P])
    return nn, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='append', type=Path, required=True)
    ap.add_argument('--root', type=Path, default=REPO / 'runs/a2_pilot')
    args = ap.parse_args()
    rows = load(args.list, args.root)
    from rlsetup.a2 import setup_map
    base = R.r5_setup()
    p_r5 = setup_map.p_of(base)
    P = np.array([r['p_applied'] for _, r in rows])
    nn, box_out = game_nn(P)
    tab = []
    for (spec, r), n_, bo in zip(rows, nn, box_out):
        p = np.asarray(r['p_applied'])
        js = r.get('J_by_step') or {}
        tab.append({'job': r['job'], 'group': spec['group'], 'name': spec['name'], 'seed': spec['seed'],
                    'finetune': spec['finetune'], 'status': r['status'], 'J': A.j_or_nan(r), 'n_flying': r.get('n_flying'),
                    'J_steps': {k: (v if v is not None else math.nan) for k, v in js.items()}, 'kept': r.get('kept_step'),
                    'frozen_flying': (r.get('frozen_report') or {}).get('flying_s'),
                    'frozen_J': A.j_of_list((r.get('frozen_report') or {}).get('flying_s') or []),
                    'sto_clean': r.get('sto_clean'), 'sto_n': r.get('sto_n'),
                    'sto_mean': r.get('sto_mean_clean_s') if r.get('sto_mean_clean_s') is not None else math.nan,
                    'qss': r.get('qss_lap_s') if r.get('qss_lap_s') is not None else math.nan,
                    'line_qss': r.get('line_qss_lap_s') if r.get('line_qss_lap_s') is not None else math.nan,
                    'q1': spec['critic']['q1'], 'q2': spec['critic']['q2'], 'dist_r5': float(np.linalg.norm(p - p_r5)),
                    'game_nn': float(n_), 'box_out': float(bo), 'source': spec['source'],
                    'n_units_free': (r.get('tables') or {}).get('n_units_free_rebuild'),
                    'reasons': r['feasibility']['reasons'], 'wall_s': r.get('wall_s'),
                    'sel_effect': A.selection_effect(r), 'alpha': (r.get('finetune_record') or {}).get('alpha_end'),
                    'ft_failures': (r.get('finetune_record') or {}).get('terminal_failures'),
                    'ft_episodes': (r.get('finetune_record') or {}).get('episodes')})
    out = {'rows': tab}
    by = lambda name: [t for t in tab if t['group'] == 'C0' and t['name'] == name]
    r5ft = by('r5_ft')
    control = {t['seed']: {'J': t['J'], 'status': t['status'], 'seed': t['seed'], 'job': t['job']} for t in r5ft}
    frozen = by('r5_frozen')
    # A9 noise
    groups = {'r5_ft': [t['J'] for t in r5ft], 'aero0.40_ft': [t['J'] for t in by('aero0.40_ft')],
              'aero0.60_ft': [t['J'] for t in by('aero0.60_ft')]}
    sig, dof = A.pooled_sd(groups.values())
    per = {k: (float(np.std([x for x in v if np.isfinite(x)], ddof=1)) if sum(np.isfinite(v)) > 1 else math.nan,
               int(sum(np.isfinite(v)))) for k, v in groups.items()}
    dd = {}
    for k in ('aero0.40_ft', 'aero0.60_ft'):
        dd[k] = [t['J'] - control[t['seed']]['J'] for t in by(k) if t['seed'] in control]
    sd_d, dof_d = A.pooled_sd(dd.values())
    # A10 fallback sqrt(2) sigma_seed when the paired sd has < 2 dof (one paired difference sd is no estimate)
    sd_d_used = sd_d if (np.isfinite(sd_d) and dof_d >= 2) else math.sqrt(2) * sig
    sd_d_source = 'paired aero differences' if (np.isfinite(sd_d) and dof_d >= 2) else 'fallback sqrt(2) sigma_seed'
    sig5, dof5 = A.pooled_sd([[t['J'] for t in by(n) if t['status'] == 'clean5'] for n in groups])
    ctrl5 = [t['J'] for t in r5ft if t['status'] == 'clean5']
    ctrl5_mean = float(np.mean(ctrl5)) if ctrl5 else math.nan
    rep = [t for t in by('r5_ft_repeat')]
    a4 = None
    if rep and 0 in control:
        r0 = next(t for t in r5ft if t['seed'] == 0)
        a4 = {'J_seed0': r0['J'], 'J_repeat': rep[0]['J'], 'bit_identical': r0['J'] == rep[0]['J'] or
              (not np.isfinite(r0['J']) and not np.isfinite(rep[0]['J']))}
    ft_mean = float(np.nanmean([t['J'] for t in r5ft])) if r5ft else math.nan
    noise = {'sigma_seed': sig, 'dof': dof, 'per_setup_sd': per, 'paired_d_aero': dd, 'sd_d': sd_d, 'sd_d_dof': dof_d,
             'sd_d_used': sd_d_used, 'sd_d_source': sd_d_source, 'sigma_seed_clean5': sig5,
             'sigma_seed_clean5_dof': dof5, 'control_clean5_mean': ctrl5_mean, 'control_clean5_n': len(ctrl5), 'frozen_J': frozen[0]['J'] if frozen else None,
             'frozen_flying': frozen[0]['frozen_flying'] if frozen else None, 'r5_ft_mean_J': ft_mean, 'a4': a4}
    out['noise'] = noise
    # paired differences and 'beats control'
    for t in tab:
        c = control.get(t['seed'])
        t['d'] = t['J'] - c['J'] if c is not None else math.nan
        t['beats'] = bool(t['status'] == 'clean5' and c is not None and c['status'] == 'clean5' and t['d'] < -2 * sd_d_used)
        # secondary (not A10): unpaired vs the mean of the clean5 R5 controls, sd sqrt(s^2 + s^2 / n), s = sigma_seed
        t['d_unpaired'] = t['J'] - ctrl5_mean if t['status'] == 'clean5' else math.nan
        t['beats_unpaired'] = bool(np.isfinite(t['d_unpaired']) and t['d_unpaired'] < -2 * sig * math.sqrt(1 + 1 / max(1, len(ctrl5))))
        t['paired_ok'] = bool(t['status'] == 'clean5' and c is not None and c['status'] == 'clean5')
    # critic vs OCD (distinct setups: C0 replicated setups averaged)
    def distinct(rows_, status=('clean5',)):
        acc = {}
        for t in rows_:
            if t['status'] not in status or (t['group'] == 'C0' and not t['finetune']):
                continue
            key = (t['group'], t['name'])        # C0: one entry per replicated setup (mean over seeds)
            acc.setdefault(key, []).append(t)
        res = []
        for k, ts in acc.items():
            res.append({'group': ts[0]['group'], 'name': ts[0]['name'], 'J': float(np.mean([x['J'] for x in ts])),
                        'q1': ts[0]['q1'], 'qss': ts[0]['qss'], 'dist_r5': ts[0]['dist_r5'],
                        'gap': float(np.mean([x['J'] for x in ts])) - ts[0]['qss'], 'n': len(ts),
                        'sto': float(np.nanmean([x['sto_mean'] for x in ts]))})
        return res
    corr = {}
    for label, status in (('clean5', ('clean5',)), ('clean5+partial', ('clean5', 'partial'))):
        ds = distinct(tab, status)
        c = {}
        for g in ('pooled', 'C1', 'C2', 'C3', 'C4'):
            sub = ds if g == 'pooled' else [x for x in ds if x['group'] == g]
            if len(sub) < 3:
                c[g] = {'n': len(sub)}
                continue
            q1 = [x['q1'] for x in sub]
            negJ = [-x['J'] for x in sub]
            negQ = [-x['qss'] for x in sub]
            c[g] = {'q1_vs_negJ': A.spearman_ci(q1, negJ), 'q1_vs_negQSS': A.spearman_ci(q1, negQ),
                    'QSS_vs_J': A.spearman_ci([x['qss'] for x in sub], [x['J'] for x in sub]),
                    'partial_q1_negJ_given_dist': A.partial_spearman(q1, negJ, [x['dist_r5'] for x in sub]),
                    'gap_vs_dist': A.spearman_ci([x['dist_r5'] for x in sub], [x['gap'] for x in sub]),
                    'q1_vs_negSto': A.spearman_ci(q1, [-x['sto'] for x in sub]),
                    'QSS_vs_Sto': A.spearman_ci([x['qss'] for x in sub], [x['sto'] for x in sub]), 'n': len(sub)}
        corr[label] = c
    # sensitivity: every fine-tuned setup with >= 5 clean stochastic laps, scored by its mean clean stochastic lap
    acc = {}
    for t in tab:
        if t['finetune'] and t['status'] != 'infeasible' and (t['sto_clean'] or 0) >= 5:
            acc.setdefault((t['group'], t['name']), []).append(t)
    ss = [{'group': ts[0]['group'], 'q1': ts[0]['q1'], 'qss': ts[0]['qss'], 'dist_r5': ts[0]['dist_r5'],
           'sto': float(np.mean([x['sto_mean'] for x in ts]))} for ts in acc.values()]
    cs = {}
    for g in ('pooled', 'C1', 'C2', 'C3', 'C4'):
        sub = ss if g == 'pooled' else [x for x in ss if x['group'] == g]
        cs[g] = {'n': len(sub)} if len(sub) < 3 else {
            'q1_vs_negSto': A.spearman_ci([x['q1'] for x in sub], [-x['sto'] for x in sub]),
            'QSS_vs_Sto': A.spearman_ci([x['qss'] for x in sub], [x['sto'] for x in sub]),
            'partial_q1_negSto_given_dist': A.partial_spearman([x['q1'] for x in sub], [-x['sto'] for x in sub],
                                                               [x['dist_r5'] for x in sub]), 'n': len(sub)}
    corr['stochastic_ge5'] = cs
    out['correlations'] = corr
    # C4 sign agreement
    c4 = []
    q1_r5 = next((t['q1'] for t in r5ft), math.nan)
    for t in tab:
        if t['group'] != 'C4':
            continue
        dq = t['q1'] - q1_r5
        crit_better = dq > 0
        if t['paired_ok']:
            d, thr, kind = t['d'], 2 * sd_d_used, 'paired'
        else:     # control seed not clean5: unpaired vs the clean5 control mean (secondary)
            d, thr, kind = t['d_unpaired'], 2 * sig * math.sqrt(1 + 1 / max(1, len(ctrl5))), 'unpaired'
        if t['status'] != 'clean5' or not np.isfinite(d):
            verdict = 'not clean'
        elif abs(d) < thr:
            verdict = 'unresolved'
        else:
            verdict = 'agree' if (d < 0) == crit_better else 'disagree'
        c4.append({'name': t['name'], 'dq1': dq, 'd': d, 'kind': kind, 'threshold': thr, 'verdict': verdict,
                   'status': t['status']})
    out['c4'] = c4
    # groups
    grp = {}
    for g in ('C1', 'C2', 'C3', 'C4'):
        ts = [t for t in tab if t['group'] == g]
        Js = [t['J'] for t in ts if t['status'] == 'clean5']
        grp[g] = {'n': len(ts), 'clean5': sum(t['status'] == 'clean5' for t in ts),
                  'partial': sum(t['status'] == 'partial' for t in ts),
                  'undrivable': sum(t['status'] == 'undrivable' for t in ts),
                  'infeasible': sum(t['status'] == 'infeasible' for t in ts),
                  'median_J_clean5': float(np.median(Js)) if Js else math.nan, 'best_J_clean5': float(min(Js)) if Js else math.nan,
                  'median_d_clean5': float(np.median([t['d'] for t in ts if t['status'] == 'clean5'])) if Js else math.nan,
                  'beats': [t['name'] for t in ts if t['beats']],
                  'n_paired_ok': sum(t['paired_ok'] for t in ts), 'beats_unpaired': [t['name'] for t in ts if t['beats_unpaired']],
                  'worse_unpaired': [t['name'] for t in ts if np.isfinite(t['d_unpaired']) and t['d_unpaired'] > 2 * sig * math.sqrt(1 + 1 / max(1, len(ctrl5)))]}
    out['groups'] = grp
    sel = [t['sel_effect'] for t in tab if t['sel_effect'] is not None]
    out['selection'] = {'n': len(sel), 'mean_J_selected_minus_other': float(np.mean(sel)) if sel else math.nan,
                        'n_selected_worse_on_report': int(sum(s > 0 for s in sel)),
                        'flagged': [f"{t['group']} {t['name']} s{t['seed']}" for t in tab
                                    if t['sel_effect'] is not None and t['sel_effect'] > 0]}
    write_json(args.root / 'analysis.json', out)
    # printed tables
    print('| group | setup | seed | status | J [s] | flying | J 10k / 20k | kept | sto clean | sto mean | QSS lap | gap | q1 | d vs control | dist R5 | game nn |')
    print('|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for t in tab:
        js = ' / '.join(fmt(v) for _, v in sorted(t['J_steps'].items(), key=lambda kv: int(kv[0])))
        print(f"| {t['group']} | {t['name']} | {t['seed']} | {t['status']} | {fmt(t['J'])} | {t['n_flying']} | {js} | "
              f"{t['kept']} | {t['sto_clean']}/{t['sto_n']} | {fmt(t['sto_mean'])} | {fmt(t['qss'])} | "
              f"{fmt(t['J'] - t['qss'])} | {fmt(t['q1'])} | {fmt(t['d'])} | {fmt(t['dist_r5'], 2)} | {fmt(t['game_nn'], 2)} |")
    print(json.dumps({k: out[k] for k in ('noise', 'groups', 'selection', 'c4')}, indent=1, default=str))
    print(json.dumps(out['correlations'], indent=1, default=str))


if __name__ == '__main__':
    main()
