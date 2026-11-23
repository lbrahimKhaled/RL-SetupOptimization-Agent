"""Round-2 labels (spec A2_round2_loop.md §0.1, §0b.7, §1; review B1-B4 as overridden by §0b.7). Pure functions of
stored job data; every row is re-labelled whenever the control set grows (LABEL_RULE names the rule version).

Driven label (§0b.7): stochastic 1-lap episodes of the kept checkpoint, seeds 0, 1, 2, ... in order; the first
N_CLEAN = 7 clean laps (at most CAP = 30 episodes) -> mean7 [s] (and best7, attempts, clean rate). Fewer than 7 clean
in 30 -> no driven label, flag 'unreliable' (QSS only). A crashed lap never enters a mean (§0.1).
y_drv [%] = 100 (mean7 - C) / C, C = R5 control mean scored the same way = mean over the fine-tuned R5 control seeds
(B4: never the frozen R5; the bit-identical repeat job dropped, B3) of each seed's mean7 (B1: over seeds, not laps).
Headline / tie-break (B1, §0b.7): the det 6-lap run, g_det [%] vs the control seeds' mean det flying lap.
y_qss [%] = 100 (QSS lap - QSS lap of R5) / QSS lap of R5 (QSS lap on Track.path, the round-1 'qss_lap_s').
Seed noise sigma_drv [s]: pooled sd of mean7 over setups with >= 2 labelled seeds (replicates by setup digest).
"""
import hashlib
import json
import math
import numpy as np

LABEL_RULE = 'r2-v1: first 7 clean stochastic laps of seeds 0..29 (0b.7); control = mean over fine-tuned R5 seeds'
N_CLEAN = 7
CAP = 30


def label7(sto, n_clean=N_CLEAN, cap=CAP):
    """Driven label from stochastic episodes (list of dicts with 'seed', 'clean', 'lap_times_s'), used in seed order."""
    sto = sorted(sto, key=lambda x: x['seed'])[:cap]
    laps, attempts = [], 0
    for x in sto:
        attempts += 1
        if x['clean']:
            laps.append(float(x['lap_times_s'][0]))
            if len(laps) == n_clean:
                break
    reliable = len(laps) == n_clean
    return {'reliable': reliable, 'n_clean': len(laps), 'attempts': attempts,
            'clean_rate': len(laps) / attempts if attempts else math.nan,
            'mean7_s': float(np.mean(laps)) if reliable else math.nan,
            'best7_s': float(np.min(laps)) if reliable else math.nan, 'laps_s': laps,
            'complete': reliable or attempts >= cap}


def setup_key(physical):
    return hashlib.sha256(json.dumps([repr(float(x)) for x in physical]).encode()).hexdigest()[:12]


def control_means(rows):
    """(C_sto [s], C_det [s], n seeds each) from rows with is_control (fine-tuned R5, not the repeat)."""
    ctl = [r for r in rows if r['is_control']]
    sto = [r['mean7_s'] for r in ctl if r['reliable']]
    det = [r['det_mean_s'] for r in ctl if np.isfinite(r['det_mean_s'])]
    return (float(np.mean(sto)) if sto else math.nan, float(np.mean(det)) if det else math.nan, len(sto), len(det))


def pooled_sd(groups):
    num, dof = 0., 0
    for g in groups:
        g = [x for x in g if np.isfinite(x)]
        if len(g) >= 2:
            num += (len(g) - 1) * float(np.var(g, ddof=1))
            dof += len(g) - 1
    return (math.sqrt(num / dof) if dof else math.nan), dof


def sigma_drv(rows):
    by = {}
    for r in rows:
        if r['reliable']:
            by.setdefault(r['setup_key'], []).append(r['mean7_s'])
    return pooled_sd(by.values())


def relabel(rows, qss_r5):
    """Adds y_drv, g_det, y_qss to every row in place; returns the control / noise summary."""
    C, Cd, n, nd = control_means(rows)
    for r in rows:
        r['y_drv'] = 100. * (r['mean7_s'] - C) / C if r['reliable'] else math.nan
        r['g_det'] = 100. * (r['det_mean_s'] - Cd) / Cd if np.isfinite(r['det_mean_s']) else math.nan
        r['y_qss'] = 100. * (r['qss_s'] - qss_r5) / qss_r5
    s, dof = sigma_drv(rows)
    return {'rule': LABEL_RULE, 'control_sto_s': C, 'control_det_s': Cd, 'control_seeds_sto': n,
            'control_seeds_det': nd, 'sigma_drv_s': s, 'sigma_drv_dof': dof, 'qss_r5_s': qss_r5}


def row_from_result(res, spec, label, round_no):
    """One driven row from a job's result.json (+ its label7 dict)."""
    rep = res.get('report') or {}
    flying = rep.get('flying_s') or []
    return {'job': res['job'], 'round': round_no, 'group': spec['group'], 'name': spec['name'], 'seed': spec['seed'],
            'finetune': spec['finetune'], 'physical': spec['physical'], 'p': res['p_applied'],
            'setup_key': setup_key(spec['physical']), 'q1': spec['critic']['q1'], 'qss_s': res.get('qss_lap_s'),
            'status': res['status'], 'det_mean_s': float(np.mean(flying)) if flying else math.nan,
            'det_n_flying': len(flying),
            'is_control': spec['finetune'] and spec['name'].startswith('r5_ft') and spec.get('tag', '') != 'a4_repeat',
            **{k: label[k] for k in ('reliable', 'n_clean', 'attempts', 'clean_rate', 'mean7_s', 'best7_s')}}
