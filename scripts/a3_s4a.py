"""A3 S4a: offline replay test of the selection aggregator (docs/specs/A3_single_track_final.md §6; rlsetup/a3/s4a.py,
rlsetup/a3/ensemble.py). CPU only, no OCD job. Needs the sf70h_f1 car on the path (critic q1 queries):

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a3_s4a.py [--procs 8] [--out DIR]

Folds: R5 forward k = 2, 3 (A2 round data, runs/a2_pilot + round2) and R6b leave-one-setup-out (S1 D-1 / D-2 / D-3 and
S2 jobs, labels at K* = 10k). QSS rows: the A2 QSS batches (rounds 2-3; same base setup bcn_f1_best and car as R6b,
and QSS does not depend on the driver) + the QSS lap of every training setup. Writes <out>/s4a_result.json
(default runs/a2_pilot/a3_s4a).
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a3 import s1, s2, s4a, ensemble   # noqa: E402
from rlsetup.runs import read_json, write_json   # noqa: E402

OUT = s1.C.OUT_ROOT.resolve() / 'a3_s4a'
K = 10_000


def pct(x, ref):
    return 100. * (x - ref) / ref


# --- R5 forward folds ------------------------------------------------------------------------------------------------
def r5_fold(k):
    import a2_round2
    dr_tr, qr_tr, summ = a2_round2.load_data(k - 1)
    dr_all, _, _ = a2_round2.load_data(k)
    D = [{'p': r['p'], 'y_drv': r['y_drv'], 'q1': r['q1'], 'setup_key': r['setup_key']} for r in dr_tr if r['reliable']]
    Q = [{'p': r['p'], 'y_qss': r['y_qss'], 'q1': r['q1'], 'setup_key': r['setup_key']} for r in qr_tr]
    earlier = {r['setup_key'] for r in dr_all if r['round'] < k}
    new = {}
    for r in dr_all:
        if r['round'] == k and r['reliable'] and r['setup_key'] not in earlier and not r['is_control']:
            new.setdefault(r['setup_key'], {'p': r['p'], 'name': r['name'], 'labels': []})['labels'].append(r['mean7_s'])
    test = list(new.values())
    return {'name': f'r5_k{k}', 'D': D, 'Q': Q, 'test': [{'p': t['p'], 'name': t['name'],
                                                           'measured_s': float(np.mean(t['labels'])),
                                                           'n_seeds': len(t['labels'])} for t in test],
            'control_s': summ['control_sto_s']}


# --- R6b rows ------------------------------------------------------------------------------------------------------
def r6b_rows():
    """[{'setup', 'seed', 'p', 'reliable', 'mean7_s', 'qss_s', 'source'}] at K* from S1 (D-1 sources, D-2, D-3) and S2."""
    import a3_s1
    import a3_s2
    sources, _, _ = s1.load_sources()
    resc, _, _ = a3_s1.results_of(s1.ROOT, 'd1', kind='rescore_snapshot')
    rows = [dict(r, qss_s=x['result']['qss_lap_s'], source='d1')
            for r, x in zip(*_src_rows(sources, resc)) if r['step'] == K]
    for diag in ('d2', 'd3'):
        res, _, _ = a3_s1.results_of(s1.ROOT, diag)
        qss = {r['job']: r['qss_lap_s'] for r in res}
        rows += [dict(r, qss_s=qss[r['job']], source=diag) for r in s1.scored_rows(res, diag) if r['step'] == K]
    res, _ = a3_s2.results(s2.ROOT, 'ablation')
    qss = {r['job']: r['qss_lap_s'] for r in res}
    rows += [dict(r, qss_s=qss[r['job']], source='s2') for r in s1.scored_rows(res, 's2') if r['step'] == K]
    return rows


def _src_rows(sources, resc):
    """s1.source_rows with the source job of every row (for its QSS lap)."""
    by = {r['source']['job_id']: r for r in resc}
    rows, srcs = [], []
    for x in sources:
        rr = s1.source_rows([x], by)
        rows += rr
        srcs += [x] * len(rr)
    return rows, srcs


def r6b_fold():
    from rlsetup.a2 import critic_link
    rows = r6b_rows()
    native = [r['mean7_s'] for r in rows if r['setup'] == 'native' and r['source'] == 'd3' and r['reliable']]
    C = float(np.mean(native))
    qss_ref = read_json(s1.C.OUT_ROOT.resolve() / 'round2/qss_r5.json')['qss_r5_s']
    setups = {}
    for r in rows:
        s = setups.setdefault(r['setup'], {'name': r['setup'], 'p': r['p'], 'rows': [], 'qss_s': r['qss_s']})
        if np.max(np.abs(np.subtract(s['p'], r['p']))) > 1e-9 or abs(s['qss_s'] - r['qss_s']) > 1e-9:
            raise ValueError(f"setup {r['setup']}: two p vectors / QSS laps")
        s['rows'].append(r)
    names = sorted(setups)
    q1, _ = critic_link.query(np.array([setups[n]['p'] for n in names]))
    for n, q in zip(names, q1):
        setups[n]['q1'] = float(q)
    return {'setups': setups, 'control_s': C, 'qss_ref_s': qss_ref}


def a2_qss_rows():
    import a2_round2
    out = []
    for r in a2_round2.qss_batch_rows(3):
        if r.get('feasible') and r.get('qss_s') is not None and np.isfinite(r['qss_s']) and \
                r['qss_s'] <= 1.2 * a2_round2.qss_r5():
            out.append({'p': r['p'], 'y_qss': pct(r['qss_s'], a2_round2.qss_r5()), 'q1': r['q1'],
                        'setup_key': r['setup_key']})
    return out


def r6b_loo_one(args):
    """Scores of held-out setup `name` under every arm (critic fitted without its rows and its QSS row)."""
    name, fold, Qa2 = args
    import torch
    torch.set_num_threads(1)
    st, C, qref = fold['setups'], fold['control_s'], fold['qss_ref_s']
    held = st[name]
    D = [{'p': r['p'], 'y_drv': pct(r['mean7_s'], C), 'q1': st[n]['q1'], 'setup_key': n}
         for n in st if n != name for r in st[n]['rows'] if r['reliable']]
    Q = [q for q in Qa2 if np.max(np.abs(np.subtract(q['p'], held['p']))) > 1e-6]
    Q += [{'p': st[n]['p'], 'y_qss': pct(st[n]['qss_s'], qref), 'q1': st[n]['q1'], 'setup_key': n}
          for n in st if n != name]
    critic, _ = ensemble.fit_ensemble(Q, D)
    return name, {a: float(ensemble.arm_scores(a, critic, [held['p']], D)[0]) for a in ensemble.ARMS}


def r5_scores(fold):
    import torch
    torch.set_num_threads(1)
    critic, info = ensemble.fit_ensemble(fold['Q'], fold['D'])
    P = [t['p'] for t in fold['test']]
    return {a: ensemble.arm_scores(a, critic, P, fold['D']).tolist() for a in ensemble.ARMS}, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    out = {'spec': 'docs/specs/A3_single_track_final.md §6 S4a', 'rule': s4a.RULE,
           'critic': ensemble.EnsembleConfig().__dict__, 'arms': list(ensemble.ARMS), 'folds': {}}
    tables = {}
    for k in (2, 3):
        f = r5_fold(k)
        sc, info = r5_scores(f)
        meas = [t['measured_s'] for t in f['test']]
        tables[f['name']] = s4a.fold_table(sc, meas)
        out['folds'][f['name']] = {'n_train_drv_rows': len(f['D']), 'n_qss_rows': len(f['Q']), 'n_test': len(meas),
                                   'test': f['test'], 'scores': sc, 'table': tables[f['name']]}
        print(f"{f['name']}: {len(f['D'])} driven rows, {len(f['Q'])} QSS rows, {len(meas)} new setups", flush=True)
    fold = r6b_fold()
    Qa2 = a2_qss_rows()
    names = [n for n, s in sorted(fold['setups'].items()) if any(r['reliable'] for r in s['rows'])]
    with ProcessPoolExecutor(args.procs) as pool:
        res = dict(pool.map(r6b_loo_one, [(n, fold, Qa2) for n in names]))
    meas = [float(np.mean([r['mean7_s'] for r in fold['setups'][n]['rows'] if r['reliable']])) for n in names]
    sc = {a: [res[n][a] for n in names] for a in ensemble.ARMS}
    tables['r6b_loo'] = s4a.fold_table(sc, meas)
    out['folds']['r6b_loo'] = {'setups': names, 'measured_s': meas, 'n_qss_rows_a2': len(Qa2),
                               'control_s': fold['control_s'], 'scores': sc, 'table': tables['r6b_loo'],
                               'n_seeds': {n: sum(r['reliable'] for r in fold['setups'][n]['rows']) for n in names}}
    print(f"r6b_loo: {len(names)} setups", flush=True)
    dec = s4a.decide(tables)
    out['decision'] = dec
    print('\narm          ' + '  '.join(f'{f:>16}' for f in sorted(tables)) + '   mean regret')
    for a in ensemble.ARMS:
        print(f'{a:<12} ' + '  '.join(f"{tables[f][a]['top3_regret_s']:7.3f} ({tables[f][a]['spearman']:+.2f})"
                                       for f in sorted(tables)) + f"   {dec['mean_regret_s'][a]:.3f}")
    print('DECISION:', dec['arm'], '| beat lcb_1 on every fold:', dec['beats_default_everywhere'])
    path = Path(args.out) / 's4a_result.json'
    write_json(path, out)
    print('wrote', path)


if __name__ == '__main__':
    main()
