"""A3 QSS batch (docs/specs/A3_single_track_final.md §5 'A3 QSS batch', E13): built again by rule with no driven
information, hashed before S4. QSS laps are free; only the RL agent's critic and QSS-CMA use them.

Points (p in [-1, 1], critic KNOB_ORDER, mapped onto the R6b base setup bcn_f1_best through setup_map, rlsetup.a2.qss_batch
helpers):
  (a) one-knob sweeps +-0.15 / +-0.3 around native and around each of the 8 shared batch-1 lookups (9 x 60 points;
      a move leaving [-1, 1] or infeasible is recorded, not replaced);
  (d) every A1 delivered proposal (all styles x seeds, projected outputs);
  (f) N_FILL uniform draws in the C3 bundle's round-E support box (infeasible -> redrawn), rng default_rng(SEED).
Deduplicated by setup_key. Per search batch the RL agent adds sweeps +-SWEEP_STEP around its top-3 (spec §6 step 1).
QSS rows: y_qss = 100 (QSS - QSS_ref) / QSS_ref [%], QSS_ref = the native setup's QSS lap; a QSS lap above
QSS_FAIL_FACTOR x QSS_ref is a QSS failure and left out (rlsetup.a2.dataset).
"""
import numpy as np
from ..a2 import qss_batch
from ..a2.dataset import QSS_FAIL_FACTOR

SEED = 20261126                 # fixed before the batch is drawn (date of S4 coding)
SWEEP = (-0.3, -0.15, 0.15, 0.3)
N_FILL = 200                    # spec §5 '200 space-fill points'
SWEEP_STEP = 0.1                # spec §6 per-batch sweeps


def build(base, snap, centres, a1_path):
    """centres: [(tag, p)] (native first, then the 8 lookups). Returns (points, rejected, counts)."""
    rng = np.random.default_rng(SEED)
    parts = {'a': [pt for tag, p in centres for pt in qss_batch.sweeps(p, base, snap, tag, SWEEP)],
             'd': qss_batch.a1_proposals(a1_path, base, snap)}
    parts['f'], rf = qss_batch.space_fill(N_FILL, base, snap, rng)
    rejected = [p for k in 'ad' for p in parts[k] if not p['feasible']] + rf
    pts = qss_batch.dedupe([dict(p, part=k) for k in 'adf' for p in parts[k]])
    counts = {k: {'drawn': len(v), 'feasible': sum(p['feasible'] for p in v)} for k, v in parts.items()}
    counts['rejected_redrawn_f'] = len(rf)
    counts['unique_feasible'] = len(pts)
    return pts, rejected, counts


def rows(points, qss_ref):
    """QSS rows {'p', 'y_qss', 'q1', 'setup_key', 'part'} of points carrying 'qss_s' and 'q1' (failures left out)."""
    out = []
    for p in points:
        q = p.get('qss_s')
        if q is not None and np.isfinite(q) and q <= QSS_FAIL_FACTOR * qss_ref:
            out.append({'p': p['p'], 'y_qss': 100. * (q - qss_ref) / qss_ref, 'q1': p['q1'],
                        'setup_key': p['setup_key'], 'part': p.get('part')})
    return out


def sweep_ps(centres, delta=SWEEP_STEP):
    """+-delta one-knob moves around every centre p (moves leaving [-1, 1] dropped)."""
    out = []
    for c in centres:
        for i in range(len(c)):
            for d in (-delta, delta):
                p = np.array(c, float)
                p[i] += d
                if abs(p[i]) <= 1. + 1e-12:
                    out.append(p)
    return out


batch_hash = qss_batch.batch_hash
