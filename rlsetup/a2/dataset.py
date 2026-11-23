"""Round-2 data tables: driven rows (one per fine-tuned job, labels.row_from_result) and QSS rows (one per unique
setup_key: the QSS batch + every driven setup, B6). Rebuilt from stored files each round (labels are a pure
function of stored data, B1)."""
import json
import math
from pathlib import Path
import numpy as np
from .labels import label7, row_from_result, relabel, setup_key

QSS_FAIL_FACTOR = 1.2   # PLACEHOLDER: a QSS lap > 1.2 x the R5 QSS lap (~102 s) is a QSS failure (4 of 937 batch
                        # points: 136 s, 187 s, 309 s, 1.7e7 s), left out of the QSS rows and counted


def job_label(job_dir, res):
    """label7 of a job: label7.json (round-1 re-score) if present, else from result.json (round-2 jobs ran the rule)."""
    f = Path(job_dir) / 'label7.json'
    if f.exists():
        return json.loads(f.read_text())['label']
    return label7(res.get('stochastic') or [])


def driven_rows(sources, job_dir_fn):
    """sources: [(root, specs, round_no)]. Fine-tuned feasible jobs with a result only (the frozen R5 is a different
    protocol, B4); unfinished jobs are skipped."""
    rows = []
    for root, specs, rnd in sources:
        for s in specs:
            d = job_dir_fn(root, s)
            f = d / 'result.json'
            if not f.exists():
                continue
            res = json.loads(f.read_text())
            if res.get('job') != s['job_id'] or res['status'] == 'infeasible' or not s['finetune']:
                continue
            rows.append(row_from_result(res, s, job_label(d, res), rnd))
    return rows


def qss_ok(lap, qss_r5):
    return lap is not None and math.isfinite(lap) and lap <= QSS_FAIL_FACTOR * qss_r5


def qss_rows(batch_rows, drows, qss_r5):
    """Unique-by-setup_key QSS rows (batch first, then driven setups not in the batch); QSS failures left out."""
    out, seen = [], set()
    for r in batch_rows:
        if r.get('feasible') and qss_ok(r.get('qss_s'), qss_r5) and r['setup_key'] not in seen:
            seen.add(r['setup_key'])
            out.append({'setup_key': r['setup_key'], 'p': r['p'], 'qss_s': r['qss_s'], 'q1': r['q1'],
                        'part': r.get('part'), 'source': r.get('source')})
    for r in drows:
        if r['setup_key'] not in seen and qss_ok(r['qss_s'], qss_r5):
            seen.add(r['setup_key'])
            out.append({'setup_key': r['setup_key'], 'p': r['p'], 'qss_s': r['qss_s'], 'q1': r['q1'],
                        'part': 'driven', 'source': {'rule': 'driven', 'job': r['job']}})
    return out


def build(sources, job_dir_fn, batch_rows, qss_r5):
    """(driven rows, qss rows, label summary). y_qss is set on both tables."""
    dr = driven_rows(sources, job_dir_fn)
    summary = relabel(dr, qss_r5)
    qr = qss_rows(batch_rows, dr, qss_r5)
    for r in qr:
        r['y_qss'] = 100. * (r['qss_s'] - qss_r5) / qss_r5
    summary['qss_failed_batch'] = sum(1 for r in batch_rows if r.get('feasible') and not qss_ok(r.get('qss_s'), qss_r5))
    summary['qss_rows'] = len(qr)
    return dr, qr, summary


def setup_table(drows):
    """Per setup_key: mean y_drv over reliable seeds, seeds, clean rates (for anchors, top-k, confirmation)."""
    by = {}
    for r in drows:
        by.setdefault(r['setup_key'], []).append(r)
    out = []
    for k, rs in by.items():
        rel = [r for r in rs if r['reliable']]
        out.append({'setup_key': k, 'p': rs[0]['p'], 'physical': rs[0]['physical'], 'name': rs[0]['name'],
                    'group': rs[0]['group'], 'is_r5': any(r['is_control'] for r in rs),
                    'seeds': sorted(r['seed'] for r in rs), 'n': len(rs), 'n_reliable': len(rel),
                    'all_reliable': len(rel) == len(rs),
                    'y_drv': float(np.mean([r['y_drv'] for r in rel])) if rel else math.nan,
                    'mean7_s': float(np.mean([r['mean7_s'] for r in rel])) if rel else math.nan,
                    'clean_rate': float(np.mean([r['clean_rate'] for r in rs])),
                    'g_det': float(np.nanmean([r['g_det'] for r in rs])) if any(np.isfinite(r['g_det']) for r in rs)
                    else math.nan, 'y_qss': rs[0]['y_qss'], 'rounds': sorted({r['round'] for r in rs})})
    return out


def forward_check(drows, k, predict):
    """Forward critic check of the stop rule (review B17 as decided in spec §0c.8). predict(P (n, 15)) -> y_drv_hat (n,)
    of the critic used for round k (trained on rounds < k). Returns
    {'new_setups': {n, spearman}  -- the decision number: one point per setup first driven in round k (not the R5
     control, not a setup driven in an earlier round), mean y_drv over its reliable round-k seeds,
     'all_rows': {n, spearman}    -- every reliable round-k row (logged only)}."""
    from scipy.stats import spearmanr
    earlier = {r['setup_key'] for r in drows if r['round'] < k}
    rk = [r for r in drows if r['round'] == k and r['reliable']]
    new = {}
    for r in rk:
        if r['setup_key'] not in earlier and not r['is_control']:
            new.setdefault(r['setup_key'], []).append(r)

    def rho(P, y):
        score = math.nan
        if len(y) >= 3 and np.isfinite(y).all() and np.ptp(y) > 0:
            yh = predict(np.asarray(P, float))
            if np.isfinite(yh).all() and np.ptp(yh) > 0:
                score = float(spearmanr(y, yh)[0])
        return {'n': len(y), 'spearman': score}
    return {'new_setups': rho([v[0]['p'] for v in new.values()], [np.mean([r['y_drv'] for r in v]) for v in new.values()]),
            'all_rows': rho([r['p'] for r in rk], [r['y_drv'] for r in rk])}
