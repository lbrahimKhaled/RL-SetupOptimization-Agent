#!/usr/bin/env python
"""C3 TD3 test (spec section 5, C3-R9 exact, C3-T6: ascent on Q1, q_min secondary) and the R10 selection.

Runs: 5 person splits into halves A / B, roles swapped (10 runs; seeded on the data hash). Per run:
- 'fit' jobs, one per candidate: trained on half A exactly as in production (round E: all A rows; round T: A rows of
  round T): critic 3 TD3 twins (+ Barcelona head), critic 1 at the trial's delivered B23 rung (--rungs; rung 2 picks
  the level with the lowest summed inner-validation MSE), T3 style-on twins. References: the critic 3s, a shuffled-
  setup placebo (T0 critic 3 on p permuted within (game, layout) in A), the C2 bootstrap twins (C3-T1.5, q_min).
- 'referees' job: on round-E rows of half B, targets = residuals of the B7 nuisance-only model fitted on B, inputs
  (p, z^, g^): GBT (sklearn HistGradientBoostingRegressor, fixed settings, early stopping on a 10 % person split by
  warm-started iteration steps), kNN (k = 32 within game on [p, z^]), and 5 T0 critic 3s (reported + gradient cosine,
  not in the primary). Each validated by pair accuracy on held-out A pairs (qualifies iff CI low > 0.5).
- 'ascent' jobs, per candidate: 500 B contexts with style (same for every candidate of the run); normalised
  gradient steps p <- clip(p + 0.05 grad / |grad|, -1, 1) on Q1 (primary) and q_min (secondary); a context freezes
  at its last state when the next step has K_b < 0 or leaves the distance budget D* of its (game, layout). Logged:
  referee gains at the t grid and at the freeze point, the claimed gain, knobs at +-1, the random-direction control
  (same step count and projection), the lookup control, the gradient cosine with the T0 ensemble at p0, the fraction
  of freeze points whose nearest real B neighbour of the layout is an older-game row.
'report': primary = mean over qualifying referees (GBT, kNN) of the referee gain at freeze, % lap time (positive =
faster); person-cluster bootstrap over context persons with runs as strata; floor = beats random and the placebo
(paired CI low > 0); R10 winner among eligible (critic_c3_eval metrics.json) floor-passing candidates.

sklearn is a dev-only dependency loaded lazily from --pylib (default runs/critic_c3/_pylib; version recorded).

Usage: .venv/bin/python scripts/critic_c3_td3.py --sweep runs/critic_c3/sweep_<stamp> --t3 runs/critic_c3/T3_<stamp>
           [--rungs T0=rung0 T1=rung0 ...] [--workers 2] [--smoke] [--resume DIR]
       .venv/bin/python scripts/critic_c3_td3.py --report --resume DIR [--metrics runs/critic_c3/*/metrics.json]
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import os
import pickle
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import critic_c3 as C                                                                # noqa: E402
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c3_config import (BARCELONA_TARGET, BARS_C3, C3_TRIALS, TD3_POINTS, TD3_TEST)  # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                          # noqa: E402

TT = TD3_TEST
CODE_FILES = sorted(set(C.CODE_FILES) | set(C.T3_FILES)) + ['scripts/critic_c3_td3.py']
TRIAL_ORDER = {'T0': 0, 'T1': 1, 'T2': 2, 'REF': 1, 'T3': 3}       # R10.3 tie order (REF points are T1 candidates)


def code_digest() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode())
        h.update((REPO_ROOT / f).read_bytes())
    return h.hexdigest()


def _sklearn(pylib=None):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    p = pylib or os.environ.get('C3_PYLIB') or str(REPO_ROOT / 'runs/critic_c3/_pylib')
    if p not in sys.path:
        sys.path.insert(0, p)
    import sklearn
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    return sklearn


def person_splits(d, n: int):
    """[(A_mask, B_mask)] for 2 n runs: n random halves of the persons (seeded on the data hash), roles swapped."""
    from rlsetup.critic.train import seed_of
    u = np.unique(d.person)
    out = []
    for s in range(n):
        perm = np.random.default_rng(seed_of('td3split', d.data_hash, s)).permutation(u)
        a = np.isin(d.person, perm[:len(u) // 2])
        out += [(a, ~a), (~a, a)]
    return out


# ---------------------------------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------------------------------
def candidate_table(args) -> dict:
    """name -> {'kind': 'nn' | 't3' | 'placebo' | 'boot', 'trial', 'round', 'spec', 'rung', 'n_params'}."""
    import critic_c3_sweep as S
    rungs = dict(x.split('=') for x in (args.rungs or []))
    for mf in args.metrics or []:                    # delivered B23 rung per 'label|round' (critic_c3_eval)
        for k, v in json.loads(Path(mf).read_text()).items():
            if isinstance(v, dict) and v.get('b23_ladder', {}).get('delivered', '').startswith('rung'):
                rungs.setdefault(k, v['b23_ladder']['delivered'])
    out = {}
    line = json.loads((Path(args.sweep) / 'sweep_report.json').read_text())['line'] if args.sweep else {}
    for rnd in ('E', 'T'):
        out[f'T0|{rnd}'] = {'kind': 'nn', 'trial': 'T0', 'round': rnd, 'spec': C3_TRIALS['T0']['c3'],
                            'rung': rungs.get(f'T0|{rnd}', rungs.get('T0', 'rung0'))}
        for tr in ('T1', 'T2'):
            if f'{tr}|{rnd}' in line:
                size = line[f'{tr}|{rnd}']['selected']
                out[f'{tr}|{rnd}'] = {'kind': 'nn', 'trial': tr, 'round': rnd, 'spec': S.size_specs(tr)[size], 'size': size,
                                      'rung': rungs.get(f'{tr}|{rnd}', rungs.get(tr, 'rung0'))}
        if args.t3:
            sel = json.loads((Path(args.t3) / 'selected_size.json').read_text())
            out[f'T3|{rnd}'] = {'kind': 't3', 'trial': 'T3', 'round': rnd, 'spec': sel['spec'], 'size': sel['size'],
                                'rung': 'style_on'}
    for n, sp in TD3_POINTS.items():
        out[f'REF_{n}|E'] = {'kind': 'nn', 'trial': 'REF', 'round': 'E', 'spec': sp, 'size': n,
                             'rung': rungs.get(f'REF_{n}', rungs.get('REF', 'rung0'))}
    out['placebo|E'] = {'kind': 'placebo', 'trial': 'T0', 'round': 'E', 'spec': C3_TRIALS['T0']['c3'], 'rung': 'critic3'}
    out['T0boot|E'] = {'kind': 'boot', 'trial': 'T0', 'round': 'E', 'spec': C3_TRIALS['T0']['c3'], 'rung': 'critic3'}
    if args.smooth:
        base = out[args.smooth]
        out[f'{args.smooth}+smooth'] = dict(base, smoothing=True)
    if getattr(args, 'ensemble', None):              # R9.9 add-on (report only)
        base, E = out[args.ensemble], args.ensemble
        names = [f'{E}+ens{m}' for m in range(TT['ensemble_members'])]
        for m, nm in enumerate(names):
            out[nm] = dict(base, boot_person=m, fit_only=True)
        out[f'{E}+ens'] = {'kind': 'ensemble', 'trial': base['trial'], 'round': base['round'], 'members': names, 'base': E,
                           't3': base['kind'] == 't3'}
    if args.only_cands:
        out = {k: v for k, v in out.items() if k.split('+')[0] in args.only_cands}
    return out


def _rows(d, run, rnd):
    A, B = person_splits(d, TT['n_splits'])[run]
    u = np.ones(d.n, bool) if rnd == 'E' else d.round_T
    return np.flatnonzero(A & u), np.flatnonzero(B), A, B


def seed_name(name: str, cand: dict) -> str:
    """The name that keys a candidate's seeds. C3-T5.2: the smoothing variant 'X+smooth' shares every seed with 'X'
    (init, batch order, guard draws), so on / off differ only by the noise. Ensemble members keep their own name.
    (The 22 Nov run keyed '+smooth' by its own name; fixed after QA M2.)"""
    return name[:-len('+smooth')] if cand.get('smoothing') and name.endswith('+smooth') else name


def fit_candidate(d, cfg, trA, name, cand, key, smoke=False) -> dict:
    """Train a candidate on rows trA exactly as in production (seeds keyed by (name, key)): critic 3 twins (+ Barcelona
    head), critic 1 at cand['rung'] (rung 2: the level with the lowest summed inner-validation MSE), or T3 twins +
    style-on T3; placebo / bootstrap references. Returns {'c3': twins, 'c1': twins | None, 'level'}."""
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_train import Smoothing, finetune_twins, pretrain_twins
    from rlsetup.critic.metrics import strata_shuffle
    trA = np.asarray(trA)
    etr = trA[(d.exact & d.has_style)[trA]]
    sname = seed_name(name, cand)
    ds = T.seed_of('td3', sname, key, 'data')
    inits = (T.seed_of('td3', sname, key, 'init', 0), T.seed_of('td3', sname, key, 'init', 1))   # C3-T6.3
    sm = Smoothing() if cand.get('smoothing') else None
    if cand.get('boot_person') is not None:          # person bootstrap (ensemble add-on): rows of each drawn person
        u = np.unique(d.person[trA])
        draw = np.random.default_rng(T.seed_of('td3ens', name, key)).choice(u, len(u), replace=True)
        by = {q: trA[d.person[trA] == q] for q in u}
        trA = np.sort(np.concatenate([by[q] for q in draw]))
        etr = trA[(d.exact & d.has_style)[trA]]
    out = {'name': name, 'key': key, 'n_train': int(len(trA)), 'n_exact': int(len(etr))}
    if cand['kind'] == 't3':
        from rlsetup.critic.c3_segment import finetune_segment_style, fit_segment_twins
        base = fit_segment_twins(d, trA, cfg, ds, inits, width=cand['spec']['width'], depth=cand['spec']['depth'], smoke=smoke)
        out['c3'] = base
        out['c1'] = finetune_segment_style(d, etr, base, cfg, T.seed_of('td3c1', sname, key), smoke=smoke)
    elif cand['kind'] == 'boot':
        fits = []
        for twin in (0, 1):
            w = T.boot_weights(d.setup_hash[trA], T.seed_of('td3boot', key, twin))
            grp = C.centred_groups(d, trA, cfg.eval.group_k)
            fits.append(T.pretrain(d, trA, 'critic3', grp, cfg, seed=inits[twin], weights=w, smoke=smoke, salt=f'td3boot{key}'))
        out['c3'] = fits
    else:
        spec = cand['spec']
        grp = C.centred_groups(d, trA, cfg.eval.group_k) if spec.get('grouped', True) else None
        P = None
        if cand['kind'] == 'placebo':
            strata = np.array([f'{g}|{t}' for g, t in zip(d.game, d.track)], object)
            P = strata_shuffle(d.p, strata, trA, T.seed_of('td3placebo', key))
        fits = pretrain_twins(d, trA, spec, grp, cfg, ds, inits, smoke=smoke, wd_grid=spec.get('wd_grid'), p_train=P,
                              smoothing=sm)
        if (d.track_key[trA] == BARCELONA_TARGET).sum() >= 20:
            for i, ft in enumerate(fits):
                ft.bcn, ft.info['bcn'] = T.fit_bcn_head(d, trA, ft, cfg.bcn, seed=inits[i], smoke=smoke, salt=f'td3{key}')
        out['c3'] = fits
        if cand['kind'] == 'nn':
            fs = T.seed_of('td3c1', sname, key)
            if cand['rung'] == 'rung0':
                out['c1'] = finetune_twins(d, etr, fits, cfg, fs, smoke=smoke, smoothing=sm)
            else:
                lv = {x[0]: x for x in cfg.ladder.levels}
                cands = ['L3'] if cand['rung'] == 'rung2_L3' else list(lv)
                fl = {n: finetune_twins(d, etr, fits, cfg, fs, smoke=smoke, level=lv[n], smoothing=sm) for n in cands}
                best = min(fl, key=lambda n: fl[n][0].info['inner_val_mse_sum'])
                out['c1'], out['level'] = fl[best], best
    if cand['kind'] == 't3':
        from critic_c3_t3 import t3_n_params
        out['n_params'] = t3_n_params(out['c3'][0].model)
    else:
        from rlsetup.critic.c3_models import n_params
        out['n_params'] = int(n_params(out['c3'][0].model))
    return out


def hard_rule_fit(d, out, rows, cand, seed) -> dict:
    """C3-R15 on the delivered critic of a candidate (Q1): per-knob mean |dq/dp_k| on 256 training rows (with style
    when the critic has it) and on 256 support-box points; recorded, a failure is flagged (not raised)."""
    fits = out.get('c1') or out['c3']
    rows = np.asarray(rows)
    if fits[0].style_tf is not None:
        rows = rows[(d.exact & d.has_style)[rows]]
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(rows, min(256, len(rows)), replace=False))
    sc = Scorer(d, fits, sub, t3=cand['kind'] == 't3')
    low, high = fits[0].support
    res = {}
    for nm, P in (('train', d.p[sub]), ('box', rng.uniform(low, high, (len(sub), 15)))):
        g = np.abs(sc.grad(P, 'q1')).mean(0)
        res[nm] = {'min_mean_abs_grad': float(g.min()), 'passes': bool(np.isfinite(g).all() and (g > 1e-6).all())}
    res['passes'] = all(v['passes'] for v in res.values())
    return res


def fit_job(job: dict) -> dict:
    import torch
    d, cfg, smoke = C._G['d'], C._G['cfg'], C._G['smoke']
    t0 = time.time()
    run, name, cand = job['run'], job['name'], job['cand']
    trA, _, _, _ = _rows(d, run, cand['round'])
    sw = None
    if C._G.get('session_weights') is not None:      # C4: candidate fits weighted (A5); referees stay unweighted
        from rlsetup.critic.c4_clean import fold_weights
        d.sample_weight, sg, ws = fold_weights(d, trA, *C._G['session_weights'])
        sw = {'sigma': sg, 'weights': ws}
    try:
        out = fit_candidate(d, cfg, trA, name, cand, run, smoke)
    finally:
        d.sample_weight = None
    torch.save(out, job['pt'])
    info = {'seconds': time.time() - t0, 'n_train': out['n_train'], 'n_exact': out['n_exact'], 'level': out.get('level'),
            'n_params_critic3_member': int(out['n_params']), 'hard_rule_R15': hard_rule_fit(d, out, trA, cand, run),
            'c4_session_weights': sw}
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': info['seconds']}


# ---------------------------------------------------------------------------------------------------
# referees
# ---------------------------------------------------------------------------------------------------
class Referees:
    """GBT + kNN on (p, z^, g^) residuals of half B; T0 ensemble critic 3s. predict(name, rows, P) -> (n,) % gap
    contribution (lower = faster)."""

    def __init__(self, d, B, cfg, seed, smoke=False, pylib=None):
        from rlsetup.critic import ridge
        from rlsetup.critic.c3_train import pretrain_twins
        from rlsetup.critic.train import context, fit_track_scaler, seed_of
        _sklearn(pylib)
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.neighbors import KNeighborsRegressor
        self.B = B
        self.scaler = fit_track_scaler(d, B)
        nu = ridge.nuisance_only(d, B, B, cfg)['full']
        y = d.gap[B] - nu
        z, g = context(d, B, self.scaler)
        X = np.column_stack([d.p[B], z, g])
        gb = TT['gbt']
        u = np.unique(d.person[B])
        val_p = np.random.default_rng(seed).choice(u, max(1, int(round(gb['val_person_frac'] * len(u)))), replace=False)
        vm = np.isin(d.person[B], val_p)
        kw = {k: gb[k] for k in ('learning_rate', 'max_leaf_nodes', 'min_samples_leaf', 'l2_regularization')}
        m = HistGradientBoostingRegressor(max_iter=gb['iter_step'], early_stopping=False, warm_start=True, random_state=0, **kw)
        curve = []
        for it in range(gb['iter_step'], (30 if smoke else gb['max_iter']) + 1, gb['iter_step']):
            m.set_params(max_iter=it)
            m.fit(X[~vm], y[~vm])
            curve.append((it, float(np.mean((m.predict(X[vm]) - y[vm]) ** 2))))
        self.gbt_iter = min(curve, key=lambda c: c[1])[0]
        self.gbt = HistGradientBoostingRegressor(max_iter=self.gbt_iter, early_stopping=False, random_state=0, **kw).fit(X, y)
        self.knn = {}
        for gi in np.unique(d.game[B]):
            mm = d.game[B] == gi
            self.knn[int(gi)] = KNeighborsRegressor(n_neighbors=min(TT['knn_k'], int(mm.sum())), weights='uniform').fit(
                np.column_stack([d.p[B][mm], z[mm]]), y[mm])
        grp = C.centred_groups(d, B, cfg.eval.group_k)
        self.ens = [pretrain_twins(d, B, C3_TRIALS['T0']['c3'], grp, cfg, seed_of('td3ref', seed, i, 'data'),
                                   (seed_of('td3ref', seed, i, 'init'), ), smoke=smoke)[0] for i in range(TT['ensemble_n'])]
        self.info = {'gbt_iter': self.gbt_iter, 'gbt_curve': curve, 'n_B': int(len(B))}

    def predict(self, d, name, rows, P):
        from rlsetup.critic.train import context
        rows = np.asarray(rows)
        z, g = context(d, rows, self.scaler)
        if name == 'gbt':
            return self.gbt.predict(np.column_stack([P, z, g]))
        if name == 'knn':
            out = np.full(len(rows), np.nan)
            for gi, m in self.knn.items():
                sel = d.game[rows] == gi
                if sel.any():
                    out[sel] = m.predict(np.column_stack([P[sel], z[sel]]))
            return out
        if name == 'ens':
            return np.mean([_J(f, d, rows, P) for f in self.ens], 0)
        raise ValueError(name)

    def ens_grad(self, d, rows, P):
        import torch
        g = []
        for f in self.ens:
            p = _jt(f, d, rows, P, grad=True)
            g.append(p.grad.numpy().astype(float))
        return -np.mean(g, 0)                      # grad of q = -J


def _jt(f, d, rows, P, grad=False):
    """Tensor p after backward of sum J (critic 3 / critic 1 at real s~), incl. the Barcelona head."""
    import torch
    from rlsetup.critic.train import _t, context
    z, g = context(d, rows, f.scaler)
    p = _t(P).requires_grad_(True)
    J = _Jtorch(f, d, rows, p, _t(z), _t(g))
    J.sum().backward()
    return p


def _Jtorch(f, d, rows, p, Z, G, e=None):
    import torch
    from rlsetup.critic.train import _t, style_inputs
    if e is None and f.style_tf is not None and getattr(f, 'kind', '') in ('critic1', 'critic2'):
        e = f.model.encode(_t(style_inputs(d, rows, f.style_tf)[0]), clip=True)
    J = f.model(p, Z, G, e=e)
    if f.bcn is not None:
        m = torch.as_tensor(np.asarray(d.track_key[rows] == BARCELONA_TARGET))
        J = J + torch.where(m, f.bcn(p), torch.zeros_like(J))
    return J


def _J(f, d, rows, P):
    import torch
    from rlsetup.critic.train import _t, context
    z, g = context(d, rows, f.scaler)
    with torch.no_grad():
        return _Jtorch(f, d, rows, _t(P), _t(z), _t(g)).double().numpy()


def referee_job(job: dict) -> dict:
    import torch
    d, cfg, smoke = C._G['d'], C._G['cfg'], C._G['smoke']
    from rlsetup.critic.evaluate import Evaluator
    from rlsetup.critic.train import seed_of
    t0 = time.time()
    run = job['run']
    _, B, A, _ = _rows(d, run, 'E')
    ref = Referees(d, B, cfg, seed_of('td3referee', run), smoke=smoke, pylib=job.get('pylib'))
    ev = Evaluator(d, cfg.eval.n_boot, cfg.eval.boot_seed)
    Arows = np.flatnonzero(A)
    val = {}
    for nm in ('gbt', 'knn', 'ens'):
        pred = np.full((1, d.n), np.nan)
        pred[0, Arows] = ref.predict(d, nm, Arows, d.p[Arows])
        pa = ev.pair_acc(pred, A)
        val[nm] = {'pair_acc_A': pa, 'qualifies': bool(nm != 'ens' and pa['ci'][0] is not None
                                                        and pa['ci'][0] > TT['referee_qualify_ci_low_gt'])}
    ref.info['validation'] = val
    with open(job['pkl'], 'wb') as fh:
        pickle.dump(ref, fh)
    import sklearn
    info = dict(ref.info, seconds=time.time() - t0, sklearn=sklearn.__version__)
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': info['seconds']}


# ---------------------------------------------------------------------------------------------------
# ascent
# ---------------------------------------------------------------------------------------------------
def contexts(d, run, n):
    from rlsetup.critic.train import seed_of
    _, B, _, Bm = _rows(d, run, 'E')
    pool = np.flatnonzero(Bm & d.exact & d.has_style)
    rng = np.random.default_rng(seed_of('td3ctx', run))
    return np.sort(rng.choice(pool, min(n, len(pool)), replace=False))


def budget(d, B, ctx):
    """Per context: (U = unique B setups of its (game, layout), D*) (C3-R9.6)."""
    keys = np.array([f'{g}|{t}' for g, t in zip(d.game, d.track_key)], object)
    U, Dg = {}, {}
    for k in np.unique(keys[B]):
        P = np.unique(np.round(d.p[B][keys[B] == k], 8), axis=0)
        U[k] = P
    loo = {}
    for k, P in U.items():
        if len(P) >= 2:
            D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
            np.fill_diagonal(D, np.inf)
            loo[k] = D.min(1)
    q = TT['budget_quantile']
    for g in np.unique(d.game[B]):
        pooled = np.concatenate([v for k, v in loo.items() if k.split('|')[0] == str(g)] or [np.array([np.inf])])
        Dg[str(g)] = float(np.quantile(pooled, q)) if np.isfinite(pooled).any() else np.inf
    out = []
    for r in ctx:
        k = keys[r]
        Ds = float(np.quantile(loo[k], q)) if k in loo and len(U[k]) >= TT['budget_min_unique'] else Dg[k.split('|')[0]]
        out.append((U[k], Ds))
    return out


def _nn_dist(P, bud):
    return np.array([np.sqrt(((U - p) ** 2).sum(-1)).min() for p, (U, _) in zip(P, bud)])


class Scorer:
    """q_k(p) = -J_k (twin k) at the contexts' state for a candidate's delivered critic (critic 1 / style-on T3 / critic 3)."""

    def __init__(self, d, fits, ctx, t3=False):
        import torch
        from rlsetup.critic.train import _t, context, style_inputs
        self.d, self.fits, self.ctx, self.t3 = d, fits, ctx, t3
        self.Z, self.G, self.E, self.Cc = [], [], [], []
        for f in fits:
            z, g = context(d, ctx, f.scaler)
            self.Z.append(_t(z))
            self.G.append(_t(g))
            e = None
            if f.style_tf is not None:
                s = f.style_tf.transform(d.style_raw[ctx], d.track_key[ctx])[0] if t3 else style_inputs(d, ctx, f.style_tf)[0]
                with torch.no_grad():
                    e = f.model.encode(_t(s), clip=True)
            self.E.append(e)
            if t3:
                from rlsetup.critic.c3_segment import _ctx_tensor
                self.Cc.append(_ctx_tensor(f.seg, ctx))

    def J(self, k, p):
        import torch
        f = self.fits[k]
        if self.t3:
            return f.model(p, self.Z[k], self.G[k], self.Cc[k], e=self.E[k])
        J = f.model(p, self.Z[k], self.G[k], e=self.E[k])
        if getattr(f, 'bcn', None) is not None:
            m = torch.as_tensor(np.asarray(self.d.track_key[self.ctx] == BARCELONA_TARGET))
            J = J + torch.where(m, f.bcn(p), torch.zeros_like(J))
        return J

    def q(self, p, mode='q1'):
        import torch
        if mode == 'q1':
            return -self.J(0, p)
        return torch.minimum(-self.J(0, p), -self.J(1, p))

    def grad(self, P, mode='q1'):
        import torch
        p = torch.as_tensor(P, dtype=torch.float32).requires_grad_(True)
        self.q(p, mode).sum().backward()
        return p.grad.numpy().astype(float)

    def value(self, P, mode='q1'):
        import torch
        with torch.no_grad():
            return self.q(torch.as_tensor(P, dtype=torch.float32), mode).double().numpy()


def ascend(sc: Scorer, P0, bud, mode='q1', max_steps=None, direction=None, rng=None, cap=None):
    """Budgeted normalised ascent; returns (snapshots {t: P}, P_freeze, steps taken per context)."""
    import torch
    from rlsetup.critic.knobs import knob_feasibility
    max_steps = max_steps or TT['max_steps']
    P = P0.copy()
    frozen = np.zeros(len(P), bool)
    steps = np.zeros(len(P), int)
    Ds = np.array([b[1] for b in bud])
    snaps = {0: P.copy()}
    for t in range(1, max_steps + 1):
        if direction == 'random':
            gvec = rng.normal(size=P.shape)
        else:
            gvec = sc.grad(P, mode)
        nrm = np.linalg.norm(gvec, axis=1, keepdims=True)
        step = np.clip(P + TT['step'] * gvec / np.where(nrm > 0, nrm, 1.), -1., 1.)
        if direction == 'random':
            ok = steps < cap
        else:
            ok = (knob_feasibility(step) >= 0) & (_nn_dist(step, bud) <= Ds) & (nrm[:, 0] > 0)
        move = ~frozen & ok
        frozen |= ~ok
        P[move] = step[move]
        steps += move
        if t in TT['t_grid']:
            snaps[t] = P.copy()
        if frozen.all():
            for tt in TT['t_grid']:
                if tt > t:
                    snaps[tt] = P.copy()
            break
    for tt in TT['t_grid']:
        snaps.setdefault(tt, P.copy())
    return snaps, P, steps


class EnsScorer:
    """R9.9: score = mean - k std over the members' Q1 (twin 0 of each member's delivered critic)."""

    def __init__(self, scorers, k):
        self.scorers, self.k = scorers, k

    def q(self, p, mode='q1'):
        import torch
        qs = torch.stack([s.q(p, 'q1') for s in self.scorers])
        return qs.mean(0) - self.k * qs.std(0) if self.k else qs.mean(0)

    def grad(self, P, mode='q1'):
        import torch
        p = torch.as_tensor(P, dtype=torch.float32).requires_grad_(True)
        self.q(p).sum().backward()
        return p.grad.numpy().astype(float)

    def value(self, P, mode='q1'):
        import torch
        with torch.no_grad():
            return self.q(torch.as_tensor(P, dtype=torch.float32)).double().numpy()


def ensemble_ascent_job(job: dict) -> dict:
    import torch
    d, smoke = C._G['d'], C._G['smoke']
    t0 = time.time()
    run, cand = job['run'], job['cand']
    with open(job['ref_pkl'], 'rb') as fh:
        ref = pickle.load(fh)
    _, B, _, Bm = _rows(d, run, cand['round'])
    ctx = contexts(d, run, 50 if smoke else TT['n_contexts'])
    bud = budget(d, np.flatnonzero(Bm), ctx)
    scs = []
    for pth in job['fit_pt']:
        f = torch.load(pth, weights_only=False)
        scs.append(Scorer(d, f.get('c1') or f['c3'], ctx, t3=cand['t3']))
    P0 = d.p[ctx].copy()
    out = {'ctx': ctx, 'person': d.person[ctx]}
    r0 = {nm: ref.predict(d, nm, ctx, P0) for nm in ('gbt', 'knn', 'ens')}
    for k in TT['ensemble_k']:
        es = EnsScorer(scs, k)
        _, Pf, steps = ascend(es, P0, bud, max_steps=20 if smoke else None)
        for nm in r0:
            out[f'ensk{k:g}_gain_{nm}'] = r0[nm] - ref.predict(d, nm, ctx, Pf)
        out[f'ensk{k:g}_claimed'] = es.value(Pf) - es.value(P0)
        out[f'ensk{k:g}_steps'] = steps
    np.savez_compressed(job['npz'], **out)
    info = {'seconds': time.time() - t0, 'n_ctx': int(len(ctx)), 'referee_validation': ref.info['validation'],
            'members': cand['members']}
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': info['seconds']}


def ascent_job(job: dict) -> dict:
    import torch
    d, cfg, smoke = C._G['d'], C._G['cfg'], C._G['smoke']
    if job['cand']['kind'] == 'ensemble':
        return ensemble_ascent_job(job)
    t0 = time.time()
    run, name = job['run'], job['name']
    fit = torch.load(job['fit_pt'], weights_only=False)
    with open(job['ref_pkl'], 'rb') as fh:
        ref = pickle.load(fh)
    trA, B, Am, Bm = _rows(d, run, job['cand']['round'])
    ctx = contexts(d, run, 50 if smoke else TT['n_contexts'])
    bud = budget(d, np.flatnonzero(Bm), ctx)
    t3 = job['cand']['kind'] == 't3'
    fits = fit.get('c1') or fit['c3']
    sc = Scorer(d, fits, ctx, t3=t3)
    P0 = d.p[ctx].copy()
    out = {'ctx': ctx, 'person': d.person[ctx]}
    R = lambda P: {nm: ref.predict(d, nm, ctx, P) for nm in ('gbt', 'knn', 'ens')}
    r0 = R(P0)
    for mode in ('q1', 'qmin'):
        snaps, Pf, steps = ascend(sc, P0, bud, mode, max_steps=20 if smoke else None)
        rf = R(Pf)
        for nm in r0:
            out[f'{mode}_gain_{nm}'] = r0[nm] - rf[nm]
            out[f'{mode}_curve_{nm}'] = np.stack([r0[nm] - R(snaps[t])[nm] for t in TT['t_grid']], 1)
        out[f'{mode}_claimed'] = sc.value(Pf, mode) - sc.value(P0, mode)
        out[f'{mode}_steps'] = steps
        out[f'{mode}_at_bound'] = (np.abs(Pf) >= 1 - 1e-6).mean(1)
        if mode == 'q1':
            Pq1 = Pf
            rng = np.random.default_rng(run * 7919 + 17)
            _, Pr, _ = ascend(sc, P0, bud, direction='random', rng=rng, cap=steps, max_steps=20 if smoke else None)
            rr = R(Pr)
            for nm in r0:
                out[f'random_gain_{nm}'] = r0[nm] - rr[nm]
    if fit.get('c1') is not None and job['cand']['kind'] == 'nn':       # the critic 3 as a reference (R9.1)
        _, Pc, stc = ascend(Scorer(d, fit['c3'], ctx), P0, bud, 'q1', max_steps=20 if smoke else None)
        rc = R(Pc)
        for nm in r0:
            out[f'c3ref_q1_gain_{nm}'] = r0[nm] - rc[nm]
        out['c3ref_q1_steps'] = stc
    # lookup control: best A setup of the same (game, layout) by the candidate's Q1
    keys = np.array([f'{g}|{t}' for g, t in zip(d.game, d.track_key)], object)
    Al = np.flatnonzero(Am)
    Pl = np.full_like(P0, np.nan)
    for i, r in enumerate(ctx):
        cand = np.unique(np.round(d.p[Al[keys[Al] == keys[r]]], 8), axis=0)
        if len(cand):
            sub = Scorer.__new__(Scorer)
            sub.__dict__.update(sc.__dict__)
            sub.Z = [z[i:i + 1].expand(len(cand), -1) for z in sc.Z]
            sub.G = [g[i:i + 1].expand(len(cand), -1) for g in sc.G]
            sub.E = [None if e is None else e[i:i + 1].expand(len(cand), -1) for e in sc.E]
            sub.Cc = [c[i:i + 1].expand(len(cand), -1, -1) for c in sc.Cc] if t3 else []
            sub.ctx = np.repeat(r, len(cand))
            Pl[i] = cand[int(np.argmax(sub.value(cand)))]
    ok = np.isfinite(Pl).all(1)
    for nm in r0:
        g_ = np.full(len(ctx), np.nan)
        if ok.any():
            g_[ok] = r0[nm][ok] - ref.predict(d, nm, ctx[ok], Pl[ok])
        out[f'lookup_gain_{nm}'] = g_
    # gradient cosine with the T0 ensemble at p0; older-game nearest neighbours at the Q1 freeze points
    ga, gr = sc.grad(P0), ref.ens_grad(d, ctx, P0)
    out['cos_ens'] = (ga * gr).sum(1) / (np.linalg.norm(ga, axis=1) * np.linalg.norm(gr, axis=1) + 1e-12)
    older = np.isin(np.array(d.games, object)[d.game], TT['older_games'])
    Bl = np.flatnonzero(Bm)
    nn_old = np.zeros(len(ctx))
    for i, r in enumerate(ctx):
        same = Bl[d.track_key[Bl] == d.track_key[r]]
        j = same[np.argmin(((d.p[same] - Pq1[i]) ** 2).sum(1))]
        nn_old[i] = older[j]
    out['q1_nn_older_game'] = nn_old
    out['budget'] = np.array([b[1] for b in bud])
    np.savez_compressed(job['npz'], **out)
    info = {'seconds': time.time() - t0, 'n_ctx': int(len(ctx)), 'referee_validation': ref.info['validation']}
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': info['seconds']}


# ---------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------
def strat_boot(items: list, n_boot: int, seed: int):
    """items: per run (values (n,), persons (n,)) -> (point, boot means (n_boot,)); persons resampled within run."""
    rng = np.random.default_rng(seed)
    point = float(np.nanmean(np.concatenate([v for v, _ in items])))
    pre = []
    for v, p in items:
        u, inv = np.unique(p, return_inverse=True)
        s = np.bincount(inv, weights=np.nan_to_num(v), minlength=len(u))
        c = np.bincount(inv, weights=np.isfinite(v).astype(float), minlength=len(u))
        pre.append((s, c))
    bs = np.empty(n_boot)
    for b in range(n_boot):
        num = den = 0.
        for s, c in pre:
            idx = rng.integers(0, len(s), len(s))
            num += s[idx].sum()
            den += c[idx].sum()
        bs[b] = num / den if den else np.nan
    return point, bs


def _summ(point, bs):
    return {'point': point, 'ci': [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
            'se': float(np.nanstd(bs))}


def resolve_eligibility(metrics_docs, cands: dict) -> dict:
    """C3-R10.2 per candidate from critic_c3_eval metrics docs: {name: {'rung', 'rung_source', 'eligible', 'diff_vs_T0'}}.
    The rung is the delivered B23 rung. REF points (C3-T4.3) run F_person r1-r2 only, so their ladder (it needs F_cell)
    stays 'pending'; they use the rung the TD3 test fitted. At e = 0 every rung equals critic 3, so the rungs agree
    (verified on the 22 Nov metrics). 'eligible' None = no R10.2 entry for that rung."""
    elig = {}
    for m in metrics_docs:
        for k, v in m.items():
            if isinstance(v, dict) and 'eligibility_R10_2' in v and 'b23_ladder' in v:
                rung = v['b23_ladder'].get('delivered')
                src = 'delivered B23 rung'
                if rung not in v['eligibility_R10_2'] and k in cands and cands[k].get('rung') in v['eligibility_R10_2']:
                    rung, src = cands[k]['rung'], 'TD3-test rung (ladder not evaluable without F_cell, C3-T4.3)'
                e = v['eligibility_R10_2'].get(rung) if rung in v['eligibility_R10_2'] else None
                elig[k] = {'rung': rung, 'rung_source': src, 'eligible': None if e is None else e.get('eligible'),
                           'diff_vs_T0': None if e is None else e.get('diff')}
    return elig


def select_winner(res: dict, cands: dict, elig: dict, paired, informative: bool, tie_act: str):
    """C3-R10.3 on the report numbers: pool = NN candidates (no smoothing variant) that pass the floor and are eligible;
    winner = best Q1-ascent primary; a tie (paired CI of the difference includes 0) goes to the smaller parameter count
    (a missing count never wins: +inf), then T0 > T1 > T2 > T3, then the activation `tie_act` ('relu' | 'silu_ln').
    Raises if a floor-passing NN candidate has no R10.2 result (QA M1: it must not drop out silently)."""
    nn_ = [n for n in res if cands.get(n, {}).get('kind') == 'nn' and not cands[n].get('smoothing')]
    missing = [n for n in nn_ if res[n].get('floor_passes') and elig.get(n, {}).get('eligible') is None]
    if missing:
        raise RuntimeError(f'R10.2 eligibility missing for floor-passing candidates {missing}: pass their metrics.json')
    pool = [n for n in nn_ if res[n].get('floor_passes') and elig[n]['eligible']]
    if not (informative and pool):
        return pool, None
    pref = 'silu' if tie_act == 'silu_ln' else 'relu'
    best = max(pool, key=lambda n: res[n]['q1_gain_primary_mean']['point'])
    ties = [n for n in pool if n == best or (paired(best, n) or {'ci': [1, 1]})['ci'][0] <= 0]
    n_par = lambda n: res[n]['n_params'] if res[n].get('n_params') is not None else math.inf
    winner = min(ties, key=lambda n: (n_par(n), TRIAL_ORDER[cands[n]['trial']],
                                      0 if cands[n].get('spec', {}).get('act', 'silu') == pref else 1))
    return pool, winner


def report(out: Path, metrics_files=(), n_boot=2000):
    conf = json.loads((out / 'config.json').read_text())
    cands = conf['candidates']
    res = {}
    vals = {}
    for name in cands:
        per_run = {}
        for run in range(2 * TT['n_splits']):
            p = out / 'ascent' / f"{_cid(name)}_run{run}.npz"
            if p.exists():
                z = np.load(p)
                qual = [nm for nm in ('gbt', 'knn') if json.loads(p.with_suffix('.json').read_text())['info']
                        ['referee_validation'][nm]['qualifies']]
                per_run[run] = (z, qual)
        if not per_run:
            continue
        vals[name] = per_run
    seed = 12345
    for name in [n for n in vals if cands[n]['kind'] == 'ensemble']:
        per_run = vals.pop(name)
        r = {'kind': 'ensemble', 'members': cands[name]['members'], 'note': 'R9.9 add-on, report only'}
        for k in TT['ensemble_k']:
            items = [(np.nanmean([z[f'ensk{k:g}_gain_{nm}'] for nm in q], 0), z['person']) for z, q in per_run.values() if q]
            r[f'k{k:g}'] = {'primary': _summ(*strat_boot(items, n_boot, seed)) if items else None,
                            'gain_gbt': float(np.mean([np.nanmean(z[f'ensk{k:g}_gain_gbt']) for z, _ in per_run.values()])),
                            'gain_knn': float(np.mean([np.nanmean(z[f'ensk{k:g}_gain_knn']) for z, _ in per_run.values()])),
                            'claimed': float(np.mean([np.nanmean(z[f'ensk{k:g}_claimed']) for z, _ in per_run.values()])),
                            'steps': float(np.mean([np.nanmean(z[f'ensk{k:g}_steps']) for z, _ in per_run.values()]))}
        res[name] = r
    for name, per_run in vals.items():
        r = {'n_runs': len(per_run)}
        for key in ('q1_gain', 'qmin_gain', 'random_gain', 'lookup_gain'):
            items = []
            for run, (z, qual) in per_run.items():
                if not qual:
                    continue
                items.append((np.nanmean([z[f'{key}_{nm}'] for nm in qual], 0), z['person']))
            if items:
                r[key + '_primary_mean' if key == 'q1_gain' else key] = _summ(*strat_boot(items, n_boot, seed))
        for key in ('q1_claimed', 'q1_at_bound', 'cos_ens', 'q1_nn_older_game', 'q1_steps'):
            r[key] = float(np.mean([np.nanmean(z[key]) for z, _ in per_run.values()]))
        for nm in ('gbt', 'knn', 'ens'):
            r[f'q1_gain_{nm}'] = float(np.mean([np.nanmean(z[f'q1_gain_{nm}']) for z, _ in per_run.values()]))
            r[f'q1_curve_{nm}'] = np.mean([np.nanmean(z[f'q1_curve_{nm}'], 0) for z, _ in per_run.values()], 0).tolist()
        r['claimed_minus_referee'] = r['q1_claimed'] - np.mean([r[f'q1_gain_{nm}'] for nm in ('gbt', 'knn')])
        res[name] = r

    def paired(a, b, key_a='q1_gain', key_b='q1_gain'):
        items = []
        for run in set(vals[a]) & set(vals[b]):
            za, qual = vals[a][run]
            zb, _ = vals[b][run]
            if not qual:
                continue
            assert np.array_equal(za['ctx'], zb['ctx'])
            items.append((np.nanmean([za[f'{key_a}_{nm}'] for nm in qual], 0) - np.nanmean([zb[f'{key_b}_{nm}'] for nm in qual], 0),
                          za['person']))
        return _summ(*strat_boot(items, n_boot, seed)) if items else None
    informative = any(q for pr in vals.values() for _, q in pr.values())
    for name in res:
        if name in ('placebo|E', ) or name.startswith('T0boot') or res[name].get('kind') == 'ensemble':
            continue
        res[name]['kind'] = cands[name]['kind']
        vr = paired(name, name, 'q1_gain', 'random_gain')
        vp = paired(name, 'placebo|E') if 'placebo|E' in vals else None
        res[name]['vs_random'], res[name]['vs_placebo'] = vr, vp
        res[name]['floor_passes'] = bool(vr and vp and vr['ci'][0] > 0 and vp['ci'][0] > 0)
    # eligibility (critic_c3_eval metrics.json) and the R10 winner
    elig = resolve_eligibility([json.loads(Path(mf).read_text()) for mf in metrics_files], cands)
    for n in [n for n in res if n in vals]:
        fj = out / 'fits' / f'{_cid(n)}_run{min(vals[n])}.json'
        res[n]['n_params'] = json.loads(fj.read_text())['info'].get('n_params_critic3_member') if fj.exists() else None
        cr = [np.nanmean([z[f'c3ref_q1_gain_{nm}'] for nm in q], 0).mean() for z, q in vals[n].values()
              if q and f'c3ref_q1_gain_{q[0]}' in z.files]
        if cr:
            res[n]['critic3_reference_q1_primary_point'] = float(np.mean(cr))
    from rlsetup.critic.c3_config import ACTIVATION_TIE_DEFAULT
    pool, winner = select_winner(res, cands, elig, paired, informative, ACTIVATION_TIE_DEFAULT)
    ref_name = winner or 'T0|E'
    if ref_name in vals:                             # descriptive: every candidate vs the winner (or the fallback)
        for n in [n for n in res if n in vals and n != ref_name]:
            if vals[n] and next(iter(vals[n].values()))[0]['ctx'].shape == next(iter(vals[ref_name].values()))[0]['ctx'].shape:
                res[n]['q1_primary_minus_' + ref_name] = paired(n, ref_name)
    smooth = {}
    for n in [n for n in res if n in vals]:
        if cands[n].get('smoothing'):
            b = n.split('+')[0]
            dlt = paired(n, b) if b in vals else None
            smooth[n] = {'vs_off': dlt, 'adopt_on': bool(dlt and dlt['ci'][0] > 0 and res[n].get('floor_passes')),
                         'note': 'C3-T5.3: adopt iff the Q1-ascent primary improves with paired CI low > 0 and the model '
                                 'stays eligible (R10.2, to be checked on its own evaluation)'}
    sel = {'informative': informative, 'eligible': elig, 'pool': pool, 'winner': winner, 'smoothing': smooth,
           't3_note': 'T3 becomes TD3 Q only by Ibrahim\'s call (R10.4); reported, not in the pool',
           'fallback': None if winner else 'TD3 Q stays the C2-procedure critic 1 (T0, round E): no architecture shows a '
                                            'usable gradient advantage on game data (R10.4)',
           'rule': BARS_C3['selection']['rule']}
    runs.write_json(out / 'td3_report.json', {'candidates': res, 'selection': sel, 'created_utc': runs.utc_now()})
    for n, r in res.items():
        pm = r.get('q1_gain_primary_mean', {})
        print(f"{n:28s} primary {pm.get('point')} ci {pm.get('ci')} floor {r.get('floor_passes')}")
    print('winner', winner)
    return res, sel


# ---------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------
def _cid(name):
    return name.replace('|', '_').replace('+', '_')


def _init(data_dir, smoke, pylib, session_weights=False):
    import torch
    from rlsetup.critic.c2_config import C2bConfig
    from rlsetup.critic.c3_train import set_barcelona
    from rlsetup.critic.c3data import load_c3data
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    set_barcelona(BARCELONA_TARGET)
    cfg = C2bConfig()
    if smoke:
        from dataclasses import replace
        cfg = replace(cfg, pretrain=replace(cfg.pretrain, max_epochs=cfg.pretrain.smoke_epochs, patience=cfg.pretrain.smoke_patience),
                      finetune=replace(cfg.finetune, max_steps=cfg.finetune.smoke_steps))
    C._G.update(d=load_c3data(data_dir), cfg=cfg, smoke=smoke, session_weights=None)
    if session_weights:                              # C4 (A5): per-training-half session weights for the fits
        z = np.load(Path(data_dir) / 'dataset.npz')
        C._G['session_weights'] = (z['c4_k2_n'], z['c4_k2_ss'])
    if pylib:
        os.environ['C3_PYLIB'] = pylib


def _pool(fn, todo, workers, init_args, tag, out):
    t0, timing = time.time(), []
    print(f'{out} [{tag}]: {len(todo)} jobs on {workers} workers', flush=True)
    if todo:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=init_args) as ex:
            for i, fu in enumerate(as_completed([ex.submit(fn, j) for j in todo]), 1):
                res = fu.result()
                timing.append(res)
                print(f"[{tag} {i}/{len(todo)}] {res['id']}: {res['seconds']:.1f} s (wall {time.time() - t0:.0f} s)", flush=True)
    runs.write_json(out / f"timing_{tag}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')}.json",
                    {'wall_s': time.time() - t0, 'workers': workers, 'jobs': timing})


def _todo(jobs, base, out, sub, ext):
    todo = []
    for j in jobs:
        j['hash'] = hashlib.sha256(json.dumps({**base, **{k: j[k] for k in sorted(j) if k not in ('id', )}}, sort_keys=True,
                                              default=str).encode()).hexdigest()
        j['json'] = str(out / sub / f"{j['id']}.json")
        j[ext] = str(out / sub / f"{j['id']}.{ext}")
        jp = Path(j['json'])
        if jp.exists() and Path(j[ext]).exists() and json.loads(jp.read_text()).get('hash') == j['hash']:
            continue
        todo.append(j)
    return todo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--sweep', default=None)
    ap.add_argument('--t3', default=None)
    ap.add_argument('--rungs', nargs='*', default=None, help='e.g. T0=rung0 T1|E=rung2_selected (from critic_c3_eval)')
    ap.add_argument('--smooth', default=None, help='add the C3-T5 smoothing variant of this candidate (the R10 winner)')
    ap.add_argument('--ensemble', default=None, help='add the R9.9 ensemble add-on of this candidate (report only)')
    ap.add_argument('--only-cands', nargs='*', default=None)
    ap.add_argument('--runs', nargs='*', type=int, default=None)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', default=None)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--metrics', nargs='*', default=[])
    ap.add_argument('--pylib', default=str(REPO_ROOT / 'runs/critic_c3/_pylib'))
    ap.add_argument('--pin-code', action='store_true', help='on --resume: keep the recorded code digest (log the current)')
    ap.add_argument('--data', default=None, help='data build dir (default: the latest C3 build)')
    ap.add_argument('--out', default=str(REPO_ROOT / 'runs/critic_c3'), help='parent dir of a new run')
    ap.add_argument('--session-weights', action='store_true', help='C4 A5: per-half session weights in the fits')
    args = ap.parse_args(argv)
    if args.report:
        return report(Path(args.resume), args.metrics)
    if args.workers > 4:
        raise SystemExit('at most 4 worker processes')
    from rlsetup.critic.c3data import latest_c3_dir, load_c3data
    import torch
    sk = _sklearn(args.pylib)
    data_dir = Path(args.data) if args.data else latest_c3_dir()
    d = load_c3data(data_dir)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.resume) if args.resume else Path(args.out) / f"td3{'_smoke' if args.smoke else ''}_{stamp}"
    for sub in ('fits', 'referees', 'ascent'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    C.write_bars(out)
    cands = candidate_table(args)
    code = code_digest()
    rp = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
          for k, v in __import__('rlsetup.provenance', fromlist=['run_provenance']).run_provenance().items()}
    resumes = []
    if args.resume and (out / 'config.json').exists():
        c0 = json.loads((out / 'config.json').read_text())
        resumes = c0.get('resumes', []) + [{'utc': runs.utc_now(), 'argv': sys.argv[1:], 'code_sha256_now': code,
                                            'pinned': bool(args.pin_code), 'code_sha256_launch': c0['code_sha256']}]
        if args.pin_code:
            code = c0['code_sha256']
    runs.write_json(out / 'config.json', {'resumes': resumes, 'argv': sys.argv[1:], 'data_dir': data_dir.name,
                                          'data_path': str(data_dir), 'session_weights': bool(args.session_weights),
                                          'data_hash': d.data_hash,
                                          'build_sha256': d.build_sha256, 'code_sha256': code, 'smoke': args.smoke,
                                          'candidates': cands, 'td3_test': TT, 'sklearn': sk.__version__,
                                          'torch': torch.__version__, 'provenance': rp})
    base = {'build': d.build_sha256, 'code': code, 'smoke': args.smoke}
    run_ids = args.runs if args.runs is not None else ([0] if args.smoke else list(range(2 * TT['n_splits'])))
    init = (str(data_dir), bool(args.smoke), args.pylib, bool(args.session_weights))
    fit_jobs = [dict(id=f'{_cid(n)}_run{r}', run=r, name=n, cand=c) for r in run_ids for n, c in cands.items()
                if c['kind'] != 'ensemble']
    fit_jobs.sort(key=lambda j: (j['cand']['round'] != 'E', j['cand']['kind'] != 't3'))
    ref_jobs = [dict(id=f'referees_run{r}', run=r, pylib=args.pylib) for r in run_ids]
    ref_todo, fit_todo = _todo(ref_jobs, base, out, 'referees', 'pkl'), _todo(fit_jobs, base, out, 'fits', 'pt')
    fh = {j['id']: j['hash'] for j in fit_jobs + ref_jobs}
    _pool(referee_job, ref_todo, args.workers, init, 'referees', out)
    _pool(fit_job, fit_todo, args.workers, init, 'fit', out)
    asc = [dict(id=f'{_cid(n)}_run{r}', run=r, name=n, cand=c, fit_pt=str(out / 'fits' / f'{_cid(n)}_run{r}.pt'),
                ref_pkl=str(out / 'referees' / f'referees_run{r}.pkl'), fit_hash=fh[f'{_cid(n)}_run{r}'],
                ref_hash=fh[f'referees_run{r}']) for r in run_ids for n, c in cands.items()
           if c['kind'] != 'ensemble' and not c.get('fit_only')]
    asc += [dict(id=f'{_cid(n)}_run{r}', run=r, name=n, cand=c, ref_pkl=str(out / 'referees' / f'referees_run{r}.pkl'),
                 fit_pt=[str(out / 'fits' / f'{_cid(m)}_run{r}.pt') for m in c['members']],
                 fit_hash=[fh[f'{_cid(m)}_run{r}'] for m in c['members']], ref_hash=fh[f'referees_run{r}'])
            for r in run_ids for n, c in cands.items() if c['kind'] == 'ensemble']
    _pool(ascent_job, _todo(asc, base, out, 'ascent', 'npz'), args.workers, init, 'ascent', out)
    report(out, args.metrics)
    return out


if __name__ == '__main__':
    main()
