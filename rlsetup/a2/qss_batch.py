"""QSS-only batch (review B5, B6; spec §0b.6: ~1,000 + ~100 per round). Built by rule and hashed before it runs.

Initial batch (round 2), p normalised in critic KNOB_ORDER, every point mapped onto the R5 setup (setup_map):
  (a) one-knob sweeps around R5: +-0.15, +-0.3 p for each of the 15 knobs (60 points; a move leaving [-1, 1] or
      infeasible is recorded, not replaced: a sweep point has no substitute).
  (b) the same sweeps around each of the round-1 top-5 setups by y_drv (distinct setups other than R5, reliable
      label, replicates averaged): 300 points.
  (c) Gaussian-direction perturbations around every reliable round-1 setup: direction uniform on the sphere, radius
      uniform in [0.1, 0.6], N_C total spread evenly; an infeasible draw is recorded and redrawn.
  (d) every A1 delivered proposal (all styles x seeds, the projected outputs).
  (e) the top N_E unique real Barcelona setups of the C3 build by critic-1 q1 (as round-1 C2; infeasible -> next).
  (f) N_F uniform draws in the C3 bundle's round-E support box (infeasible -> redrawn).
Per round k >= 3 (B6): (b) +-0.15 sweeps around the previous round's top 3 (by confirmed mean, else wave-1 y_drv)
that are new, then (c) perturbations around them to N_ROUND points in total.
Points are deduplicated by setup_key (physical knobs after the R5 snap). rng: numpy default_rng(SEED + round).
"""
import hashlib
import json
import math
import numpy as np
from . import critic_link, setup_map
from .labels import setup_key

SEED = 20261124                 # fixed before the batch was drawn (round 2 date + 1)
SWEEP = (-0.3, -0.15, 0.15, 0.3)
N_C = 300                       # PLACEHOLDER (B5 '~300')
N_E = 100                       # PLACEHOLDER (B5 'top real Barcelona setups'; 100 chosen here)
N_F = 200                       # B5 '~200, not more'
R_C = (0.1, 0.6)                # B5 radius range of (c)
N_ROUND = 100                   # B6 / 0b.6 '~100 per round': 3 x 15 x 2 sweeps (+-0.15) = 90 + 10 perturbations


def _pt(p, base, snap, source):
    s = setup_map.setup_from_p(np.clip(p, -1., 1.), base, snap)
    x = setup_map.physical_of(s)
    pa = setup_map.p_of(s)
    if np.any(np.abs(np.asarray(p)) > 1. + 1e-9):
        return {'source': source, 'p_req': list(map(float, p)), 'feasible': False, 'reasons': ['p outside [-1, 1]']}
    f = setup_map.feasibility(pa, s)
    return {'source': source, 'p_req': list(map(float, p)), 'p': pa.tolist(), 'physical': x.tolist(),
            'setup_key': setup_key(x), 'feasible': f['feasible'], 'reasons': f['reasons']}


def sweeps(p0, base, snap, tag, deltas=SWEEP):
    out = []
    for i in range(len(p0)):
        for d in deltas:
            p = np.array(p0, float)
            p[i] += d
            out.append(_pt(p, base, snap, {'rule': 'sweep', 'around': tag, 'knob': i, 'delta': d}))
    return out


def perturb(centres, n, base, snap, rng, rule='perturb'):
    """n feasible points spread evenly over the (tag, p) centres; infeasible draws recorded and redrawn."""
    out, rej = [], []
    for j, (tag, c) in enumerate(centres):
        k = n // len(centres) + (1 if j < n % len(centres) else 0)
        got = 0
        while got < k:
            u = rng.normal(size=len(c))
            r = rng.uniform(*R_C)
            pt = _pt(np.asarray(c) + r * u / np.linalg.norm(u), base, snap, {'rule': rule, 'around': tag, 'radius': r})
            if pt['feasible']:
                out.append(pt)
                got += 1
            else:
                rej.append(pt)
            if len(rej) > 50 * n:
                raise RuntimeError(f'perturbations around {tag}: too many infeasible draws')
    return out, rej


def a1_proposals(path, base, snap):
    prop = json.loads(open(path).read())
    return [_pt(np.asarray(rec['projected']['p'], float).reshape(-1), base, snap,
                {'rule': 'A1 proposal', 'actor_seed': k, 'style': rec['style']})
            for k, recs in enumerate(prop['per_seed']) for rec in recs]


def real_top(base, snap, n=N_E):
    d = critic_link.c3_data()
    rows = np.flatnonzero(np.isin(d.track_key.astype(str), critic_link.BARCELONA_LAYOUTS))
    U = np.unique(np.round(d.p[rows].astype(float), 8), axis=0)
    q1, _ = critic_link.query(U)
    out, rej = [], []
    for j in np.argsort(-q1, kind='stable'):
        pt = _pt(U[j], base, snap, {'rule': 'real top q1', 'rank_q1': int(len(out) + len(rej)), 'q1': float(q1[j])})
        (out if pt['feasible'] else rej).append(pt)
        if len(out) == n:
            break
    return out, rej


def space_fill(n, base, snap, rng):
    lo, hi = critic_link.bundle().support_box()
    out, rej = [], []
    while len(out) < n:
        pt = _pt(rng.uniform(lo, hi), base, snap, {'rule': 'uniform support box'})
        (out if pt['feasible'] else rej).append(pt)
    return out, rej


def dedupe(points, seen=()):
    seen, out = set(seen), []
    for p in points:
        if p['feasible'] and p['setup_key'] not in seen:
            seen.add(p['setup_key'])
            out.append(p)
    return out


def initial_batch(base, snap, top5, clean, proposals_path):
    """top5 / clean: lists of (tag, p). Returns (points, rejected, counts)."""
    rng = np.random.default_rng(SEED + 2)
    p_r5 = setup_map.p_of(base)
    parts = {'a': sweeps(p_r5, base, snap, 'R5')}
    parts['b'] = [pt for tag, p in top5 for pt in sweeps(p, base, snap, tag)]
    parts['c'], rc = perturb(clean, N_C, base, snap, rng)
    parts['d'] = a1_proposals(proposals_path, base, snap)
    parts['e'], re_ = real_top(base, snap)
    parts['f'], rf = space_fill(N_F, base, snap, rng)
    rejected = [p for k in 'abd' for p in parts[k] if not p['feasible']] + rc + re_ + rf
    pts = dedupe([dict(p, part=k) for k in 'abcdef' for p in parts[k]])
    counts = {k: {'drawn': len(v), 'feasible': sum(p['feasible'] for p in v)} for k, v in parts.items()}
    counts['rejected_redrawn'] = {'c': len(rc), 'e': len(re_), 'f': len(rf)}
    counts['unique_feasible'] = len(pts)
    return pts, rejected, counts


def round_batch(base, snap, top3, round_no, seen):
    """B6: sweeps (+-0.15) around the round's top 3 that are not yet QSS-scored, then perturbations around them up
    to N_ROUND points in total (sweeps already in an earlier batch do not count). (tag, p) list."""
    rng = np.random.default_rng(SEED + round_no)
    sw = [pt for tag, p in top3 for pt in sweeps(p, base, snap, tag, deltas=(-0.15, 0.15))]
    sw_new = dedupe([dict(p, part='b') for p in sw], seen)
    pe, rej = perturb(top3, max(N_ROUND - len(sw_new), 0), base, snap, rng)
    pts = dedupe(sw_new + [dict(p, part='c') for p in pe], seen)
    return pts, [p for p in sw if not p['feasible']] + rej


def batch_hash(points):
    return hashlib.sha256(json.dumps([p['setup_key'] for p in points]).encode()).hexdigest()


def qss_row(pt, ctx_track, env_cfg, base, snap):
    """QSS lap [s] of one point (compute_qss on Track.path) + critic q1, q2."""
    from .tables import compute_qss
    s = setup_map.setup_from_physical(pt['physical'], base, snap)
    q = compute_qss(ctx_track, s, env_cfg)
    q1, q2 = critic_link.query(np.asarray(pt['p'])[None])
    lap = float(q.lap_time_s)
    return dict(pt, qss_s=lap if math.isfinite(lap) else math.nan, q1=float(q1[0]), q2=float(q2[0]))
