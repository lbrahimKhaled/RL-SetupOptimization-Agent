#!/usr/bin/env python
"""A1 offline test of the TD3 setup actor (spec 3 with review A1-A10 and lead amendment L1), the pre-registered
selection, and the delivery (spec 4, A11).

Offline test: the C3 TD3 test's 10 person-split runs are reused read-only (fits on half A: T0|E critic 1 and critic 3
twins, the placebo critic 3; referees on half B; the 500 B contexts; D*; the C3 per-context Q1 ascent / lookup /
random-walk gains). Per run x arm (23) x critic in {c1 real, c3 real, pl placebo critic 3} one job:
  1. states of A's rows as the critic sees them (s~ from the run's critic-1 style transform, z^ from the fit's track
     scaler, own g^ and uniform g^); A's support box; lam = alpha D*_ref / (7.5 G) from A (A1); K_ref from A (A7a);
     top sets from A's unique setups ranked by the job's own critic and score (A3);
  2. train the actor (rlsetup.actor.train);
  3. on the 500 B contexts (own g^ and uniform g^): output, feasibility before projection, D8 projection toward the
     nearest feasible top-set member (A setups ranked at the B row's state), referee gains (GBT, kNN, T0 ensemble) of
     the projected output over the row's own setup, claimed gain, distance to B's unique setups of the cell / D*,
     box-edge share, the distance-matched straight random control (A9 ii), hard rule at the outputs (A12.6), gradient
     cosine with the placebo critic at p0 and at the output (A12.2).
Report: SEL / REP person split by hash (A8); gates (i)-(v), winner, ties, fallback (config.SELECTION); winner numbers on
REP; C3 controls paired on the same contexts.
Delivery: the winner on all round-E rows against the delivered T0|E critic-1 bundle, 5 seeds; Barcelona proposals.

Critic paths are arguments (no default critic): CRIT = --c3-run RUN_DIR --fit STEM --placebo STEM, e.g.
  --c3-run runs/critic_c3/td3_<stamp> --fit T0_E --placebo placebo_E
Usage: .venv/bin/python scripts/actor_a1.py CRIT --smoke [--workers 2]          (2 jobs, run 0, 2k steps, timing)
       .venv/bin/python scripts/actor_a1.py CRIT --workers 4 [--steps 20000] [--resume DIR]
       .venv/bin/python scripts/actor_a1.py --report --resume DIR            (critic paths read from DIR/config.json)
       .venv/bin/python scripts/actor_a1.py --deliver --resume DIR --critic-bundle BUNDLE.pt [--arm NAME] [--workers 4]
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import pickle
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import critic_c3_td3 as TD                                                            # noqa: E402
from rlsetup import runs                                                              # noqa: E402
from rlsetup.actor.config import ActorConfig, ArmSpec, CRITICS, SELECTION, arms      # noqa: E402
from rlsetup.critic.c3_config import BARCELONA_TARGET                                 # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                           # noqa: E402

C3_DATA_ROOT = REPO_ROOT / 'runs/critic_c3/data'     # C3 data builds (the run dir's config names the build)
CODE_FILES = sorted(str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / 'rlsetup/actor').glob('*.py')) + \
    ['scripts/actor_a1.py', 'scripts/critic_c3_td3.py', 'scripts/critic_c3.py', 'rlsetup/critic/c3_bundle.py',
     'rlsetup/critic/knobs.py', 'rlsetup/critic/train.py']
_G = {}


def code_digest() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode())
        h.update((REPO_ROOT / f).read_bytes())
    return h.hexdigest()


class _RefUnpickler(pickle.Unpickler):
    """The C3 referee pickles name their class `__mp_main__.Referees` (pickled inside the C3 worker)."""

    def find_class(self, module, name):
        if module in ('__mp_main__', '__main__') and name == 'Referees':
            return TD.Referees
        return super().find_class(module, name)


def rel(path) -> str:
    """Path as stored in run configs: relative to the repo when inside it."""
    p = Path(path).resolve() if not Path(path).is_absolute() else Path(path)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def absp(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_referees(c3: Path, run):
    with open(c3 / 'referees' / f'referees_run{run}.pkl', 'rb') as fh:
        return _RefUnpickler(fh).load()


def qualifying(c3: Path, run) -> list:
    v = json.loads((c3 / 'referees' / f'referees_run{run}.json').read_text())['info']['validation']
    return [nm for nm in ('gbt', 'knn') if v[nm]['qualifies']]


def sel_mask(persons) -> np.ndarray:
    """A8: person -> SEL (True) / REP (False), by hash, fixed across runs."""
    from rlsetup.critic.train import seed_of
    return np.array([seed_of('a1split', p) % 2 == 0 for p in persons])


def _init(data_dir, pylib):
    import torch
    from rlsetup.critic.c3_train import set_barcelona
    from rlsetup.critic.c3data import load_c3data
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    set_barcelona(BARCELONA_TARGET)
    TD._sklearn(pylib)
    _G['d'] = load_c3data(data_dir)


# ---------------------------------------------------------------------------------------------------
# states
# ---------------------------------------------------------------------------------------------------
def states(d, rows, style_tf, scaler):
    """(S_own, S_uni, bmask): [s~, z^, g^] as the critic sees it (A4), own and uniform g^."""
    from rlsetup.critic.train import context, style_inputs
    s = style_inputs(d, rows, style_tf)[0] if style_tf is not None else np.zeros((len(rows), 9))
    z, g = context(d, rows, scaler)
    S_own = np.column_stack([s, z, g]).astype(np.float32)
    S_uni = np.column_stack([s, z, np.full_like(g, 1. / g.shape[1])]).astype(np.float32)
    return S_own, S_uni, np.asarray(d.track_key[rows] == BARCELONA_TARGET)


def dstar_ref(d, rows) -> float:
    """A1: median over the (game, layout) cells of `rows` of the C3 budget D* computed on `rows`."""
    keys = np.array([f'{g}|{t}' for g, t in zip(d.game[rows], d.track_key[rows])], object)
    _, first = np.unique(keys, return_index=True)
    reps = np.asarray(rows)[np.sort(first)]
    return float(np.median([b[1] for b in TD.budget(d, np.asarray(rows), reps)]))


def topsets_for(score, mode, S_own, S_uni, bmask, game, layout, pools, cfg):
    from rlsetup.actor.anchors import build_topsets
    n = len(S_own)
    fn = lambda P, S, bm: score.value(P, S, bm, mode)
    sets, mask, idx, info = build_topsets(fn, np.concatenate([S_own, S_uni]), np.concatenate([bmask, bmask]),
                                          np.concatenate([game, game]), np.concatenate([layout, layout]),
                                          np.r_[np.zeros(n, bool), np.ones(n, bool)], pools, cfg.top_frac, cfg.top_min)
    return sets, mask, idx[:n], idx[n:], info


# ---------------------------------------------------------------------------------------------------
# one offline-test job
# ---------------------------------------------------------------------------------------------------
def job(j: dict) -> dict:
    import torch
    from rlsetup.actor.anchors import Pools, project
    from rlsetup.actor.model import feasible, lift_warn
    from rlsetup.actor.score import TwinScore
    from rlsetup.actor.train import box_edge_share, grad_norm_median, k_ref_of, lam_of, train_actor
    from rlsetup.critic.knobs import knob_feasibility
    from rlsetup.critic.train import seed_of
    d = _G['d']
    t0 = time.time()
    run, arm, crit = j['run'], ArmSpec(**j['arm']), j['critic']
    cfg = ActorConfig(steps=j['steps'])
    trA, B, _, Bm = TD._rows(d, run, 'E')
    c3 = absp(j['c3_run'])
    fit = torch.load(c3 / 'fits' / f"{j['fit']}_run{run}.pt", weights_only=False)
    plf = torch.load(c3 / 'fits' / f"{j['placebo']}_run{run}.pt", weights_only=False)['c3']
    fits = {'c1': fit['c1'], 'c3': fit['c3'], 'pl': plf}[crit]
    score, placebo = TwinScore.from_fits(fits), TwinScore.from_fits(plf)
    style_tf = fit['c1'][0].style_tf                 # every arm's actor sees the same state (s~ of critic 1)
    S_own, S_uni, bm = states(d, trA, style_tf, fits[0].scaler)
    P_A = d.p[trA].astype(float)
    low, high = (np.asarray(x, float) for x in fits[0].support)     # A2: A's support box
    mode = arm.score
    G = grad_norm_median(score, S_own, bm, P_A, mode)
    Dref = dstar_ref(d, trA)
    lam = 0. if arm.kind == 'bc_only' else lam_of(arm.alpha, Dref, G)
    k_ref = k_ref_of(P_A)
    pools = Pools(P_A, d.game[trA], d.track_key[trA])
    t_prep = time.time()
    ts = topsets_for(score, mode, S_own, S_uni, bm, d.game[trA], d.track_key[trA], pools, cfg)
    t_top = time.time()
    crit_before = [q.detach().clone() for q in score.parameters()]
    actor, log = train_actor(score, S_own, S_uni, bm, P_A, low, high, mode=mode,
                             anchor='own' if arm.anchor == 'own' else 'top', lam=lam,
                             bc_weight=0. if arm.kind == 'free' else 1., topsets=ts[:4], k_ref=k_ref, cfg=cfg,
                             seed=seed_of('a1actor', run, arm.name, crit), dstar_ref=Dref)
    t_train = time.time()
    unchanged = all(torch.equal(a, b) for a, b in zip(crit_before, score.parameters()))
    # ---- evaluation on B's contexts ----
    ctx = TD.contexts(d, run, j['n_ctx'])
    bud = TD.budget(d, B, ctx)
    Dst = np.array([b[1] for b in bud])
    Sc_own, Sc_uni, bmc = states(d, ctx, style_tf, fits[0].scaler)
    sets, mask, io, iu, tinfo = topsets_for(score, mode, Sc_own, Sc_uni, bmc, d.game[ctx], d.track_key[ctx], pools, cfg)
    ref = load_referees(c3, run)
    P0 = d.p[ctx].astype(float)
    R = lambda P: {nm: ref.predict(d, nm, ctx, P) for nm in ('gbt', 'knn', 'ens')}
    r0 = R(P0)
    out = {'ctx': ctx, 'person': d.person[ctx], 'budget': Dst, 'bcn': bmc}
    with torch.no_grad():
        pis = {'own': actor(torch.as_tensor(Sc_own)).numpy().astype(float),
               'uni': actor(torch.as_tensor(Sc_uni)).numpy().astype(float)}
    for g_, S_, ii in (('own', Sc_own, io), ('uni', Sc_uni, iu)):
        pi = pis[g_]
        Pp, infeas, moved, skips = project(pi, sets, mask, ii, feasible, cfg.bisect_halvings)
        rp = R(Pp)
        for nm in r0:
            out[f'{g_}_gain_{nm}'] = r0[nm] - rp[nm]
        out[f'{g_}_kb_neg'] = knob_feasibility(pi) < 0
        out[f'{g_}_lift'] = lift_warn(pi)
        out[f'{g_}_infeasible_before'] = infeas
        out[f'{g_}_feasible_after'] = feasible(Pp)
        out[f'{g_}_moved'] = moved
        out[f'{g_}_dist_over_dstar'] = TD._nn_dist(Pp, bud) / Dst
        out[f'{g_}_disp'] = np.linalg.norm(Pp - P0, axis=1)
        out[f'{g_}_edge'] = ((pi - low <= cfg.edge_tol * (high - low)) | (high - pi <= cfg.edge_tol * (high - low))).mean(1)
        sm = 'q1' if arm.kind == 'bc_only' else mode
        out[f'{g_}_claimed'] = score.value(Pp, Sc_own, bmc, sm) - score.value(P0, Sc_own, bmc, sm)
        if g_ == 'own':
            out['own_P'] = Pp.astype(np.float32)
            # A9 (ii): straight random direction from p0, same length, A's box, same projection
            rng = np.random.default_rng(seed_of('a1rand', run))
            u = rng.normal(size=P0.shape)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            Pr = np.clip(P0 + out['own_disp'][:, None] * u, low, high)
            Pr, _, _, _ = project(Pr, sets, mask, ii, feasible, cfg.bisect_halvings)
            rr = R(Pr)
            for nm in r0:
                out[f'rand_gain_{nm}'] = r0[nm] - rr[nm]
            # A12.6 hard rule at the outputs (critic 1 / arm critic, Q1), A12.2 cosine with the placebo
            ga = score.grad(pi, Sc_own, bmc, 'q1')
            out['hard_rule_mean_abs_grad'] = np.abs(ga).mean(0)
            gp = placebo.grad(pi, Sc_own, bmc, 'q1')
            g0a, g0p = score.grad(P0, Sc_own, bmc, 'q1'), placebo.grad(P0, Sc_own, bmc, 'q1')
            cos = lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
            out['cos_placebo_at_out'], out['cos_placebo_at_p0'] = cos(ga, gp), cos(g0a, g0p)
    np.savez_compressed(j['npz'], **out)
    info = {'seconds': time.time() - t0, 'seconds_prep': t_prep - t0, 'seconds_topsets': t_top - t_prep,
            'seconds_train': t_train - t_top, 'seconds_eval': time.time() - t_train, 'arm': arm.name, 'critic': crit,
            'run': run, 'G': G, 'dstar_ref': Dref, 'lam': lam, 'k_ref': k_ref, 'topsets_train': ts[4],
            'topsets_ctx': tinfo, 'critic_unchanged': bool(unchanged), 'train_log': log,
            'qualifying': qualifying(c3, run), 'n_ctx': int(len(ctx)), 'box': [low.tolist(), high.tolist()]}
    runs.write_json(j['json'], {'hash': j['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': j['id'], 'seconds': info['seconds'], 'train_s': info['seconds_train']}


# ---------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------
def _load(out):
    res = {}
    for jp in sorted((out / 'jobs').glob('*.json')):
        npz = jp.with_suffix('.npz')
        if not npz.exists():
            continue
        info = json.loads(jp.read_text())['info']
        res[(info['arm'], info['critic'], info['run'])] = (dict(np.load(npz)), info)
    return res


def _prim(z, qual, key):
    return np.nanmean([z[f'{key}_{nm}'] for nm in qual], 0)


def report(out: Path, n_boot: int = 2000) -> dict:
    from rlsetup.actor.config import ALPHAS
    res = _load(out)
    if not res:
        raise SystemExit('no finished jobs')
    conf = json.loads((out / 'config.json').read_text())
    c3, fitname = absp(conf['c3_td3_run']), conf['fit']
    run_ids = sorted({k[2] for k in res})
    c3z = {r: dict(np.load(c3 / 'ascent' / f'{fitname}_run{r}.npz')) for r in run_ids
           if (c3 / 'ascent' / f'{fitname}_run{r}.npz').exists()}     # C3 controls, reported when present
    qual = {r: qualifying(c3, r) for r in run_ids}
    arm_names = [a.name for a in arms()]
    seed = 4321

    def items(arm, crit, key, part, other=None):
        """per-run (values, persons) of a referee-mean quantity (minus `other` = (arm, crit, key) or a C3 key)."""
        it = []
        for r in run_ids:
            if (arm, crit, r) not in res or not qual[r]:
                continue
            z = res[(arm, crit, r)][0]
            m = sel_mask(z['person']) if part == 'SEL' else ~sel_mask(z['person']) if part == 'REP' else \
                np.ones(len(z['ctx']), bool)
            v = _prim(z, qual[r], key)
            if other is not None:
                if isinstance(other, str):           # a C3 control from the C3 ascent npz (same contexts)
                    if r not in c3z:
                        continue
                    assert np.array_equal(c3z[r]['ctx'], z['ctx'])
                    v = v - np.nanmean([c3z[r][f'{other}_{nm}'] for nm in qual[r]], 0)
                else:
                    if (other[0], other[1], r) not in res:
                        continue
                    zo = res[(other[0], other[1], r)][0]
                    assert np.array_equal(zo['ctx'], z['ctx'])
                    v = v - _prim(zo, qual[r], other[2])
            it.append((v[m], z['person'][m]))
        return it

    def summ(it):
        return TD._summ(*TD.strat_boot(it, n_boot, seed)) if it else None

    def pooled(arm, crit, key, part):
        vals = [(res[(arm, crit, r)][0], res[(arm, crit, r)][1]) for r in run_ids if (arm, crit, r) in res]
        out_ = []
        for z, _ in vals:
            m = sel_mask(z['person']) if part == 'SEL' else ~sel_mask(z['person']) if part == 'REP' else \
                np.ones(len(z['ctx']), bool)
            out_.append(np.asarray(z[key])[m])
        return np.concatenate(out_) if out_ else np.array([])

    table = {}
    for part in ('SEL', 'REP', 'ALL'):
        for a in arm_names:
            for c in CRITICS:
                if not any((a, c, r) in res for r in run_ids):
                    continue
                t = {'primary': summ(items(a, c, 'own_gain', part)),
                     'primary_uniform': summ(items(a, c, 'uni_gain', part)),
                     'vs_placebo_same_arm': summ(items(a, c, 'own_gain', part, (a, 'pl', 'own_gain'))),
                     'vs_placebo_uniform': summ(items(a, c, 'uni_gain', part, (a, 'pl', 'uni_gain'))),
                     'vs_random_straight': summ(items(a, c, 'own_gain', part, (a, c, 'rand_gain'))),
                     'vs_c3_random_walk': summ(items(a, c, 'own_gain', part, 'random_gain')),
                     'vs_c3_lookup': summ(items(a, c, 'own_gain', part, 'lookup_gain')),
                     'vs_c3_q1_ascent': summ(items(a, c, 'own_gain', part, 'q1_gain')),
                     'random_straight': summ(items(a, c, 'rand_gain', part)),
                     'feasible_before_share': float(1 - pooled(a, c, 'own_infeasible_before', part).mean()),
                     'feasible_before_share_uniform': float(1 - pooled(a, c, 'uni_infeasible_before', part).mean()),
                     'kb_neg_share': float(pooled(a, c, 'own_kb_neg', part).mean()),
                     'lift_warn_share': float(pooled(a, c, 'own_lift', part).mean()),
                     'feasible_after_share': float(pooled(a, c, 'own_feasible_after', part).mean()),
                     'median_dist_over_dstar': float(np.nanmedian(pooled(a, c, 'own_dist_over_dstar', part))),
                     'share_beyond_dstar': float(np.nanmean(pooled(a, c, 'own_dist_over_dstar', part) > 1)),
                     'median_dist_over_dstar_uniform': float(np.nanmedian(pooled(a, c, 'uni_dist_over_dstar', part))),
                     'box_edge_share': float(pooled(a, c, 'own_edge', part).mean()),
                     'claimed': float(np.nanmean(pooled(a, c, 'own_claimed', part))),
                     'median_disp': float(np.nanmedian(pooled(a, c, 'own_disp', part))),
                     'cos_placebo_at_out': float(np.nanmean(pooled(a, c, 'cos_placebo_at_out', part))),
                     'cos_placebo_at_p0': float(np.nanmean(pooled(a, c, 'cos_placebo_at_p0', part))),
                     'n_ctx': int(len(pooled(a, c, 'ctx', part)))}
                if t['primary']:
                    t['claimed_minus_referee'] = t['claimed'] - t['primary']['point']
                infos = [res[(a, c, r)][1] for r in run_ids if (a, c, r) in res]
                t['lam_median'] = float(np.median([i['lam'] for i in infos]))
                t['G_median'] = float(np.median([i['G'] for i in infos]))
                t['dstar_ref_median'] = float(np.median([i['dstar_ref'] for i in infos]))
                t['train_disp_over_dstar_ref'] = float(np.median([i['train_log']['curve'][-1]['disp_over_dstar_ref']
                                                                  for i in infos]))
                t['train_box_edge'] = float(np.median([i['train_log']['curve'][-1]['box_edge_share'] for i in infos]))
                t['critic_unchanged_all'] = all(i['critic_unchanged'] for i in infos)
                t['hard_rule_min_mean_abs_grad'] = float(min(res[(a, c, r)][0]['hard_rule_mean_abs_grad'].min()
                                                             for r in run_ids if (a, c, r) in res))
                table[f'{part}|{a}|{c}'] = t

    def gates(a, part):
        g = table.get(f'{part}|{a}|c1')
        g3 = table.get(f'{part}|{a}|c3')
        if g is None or g3 is None:
            return None
        ok = lambda s: bool(s and s['ci'][0] > 0)
        pu = g['primary_uniform']['point'] if g['primary_uniform'] else None
        plu = table.get(f'{part}|{a}|pl', {}).get('primary_uniform')
        r = {'i_c3_real_beats_placebo': ok(g3['vs_placebo_same_arm']),
             'ii_beats_straight_random': ok(g['vs_random_straight']),
             'iii_feasible_before': g['feasible_before_share'] >= SELECTION['feasible_share_min'],
             'iv_median_dist': g['median_dist_over_dstar'] <= SELECTION['median_dist_over_dstar_max'],
             'v_uniform': bool(pu is not None and pu > 0 and plu is not None and pu > plu['point'])}
        r['eligible'] = all(r.values())
        return r

    pool_arms = [a for a in arms() if a.kind == 'anchored']
    gsel = {a.name: gates(a.name, 'SEL') for a in pool_arms}
    elig = [a for a in pool_arms if gsel[a.name] and gsel[a.name]['eligible']]
    winner, ties = None, []
    if elig:
        best = max(elig, key=lambda a: table[f'SEL|{a.name}|c1']['primary']['point'])
        for a in elig:
            if a.name == best.name:
                ties.append(a)
                continue
            dd = summ(items(best.name, 'c1', 'own_gain', 'SEL', (a.name, 'c1', 'own_gain')))
            if dd is None or dd['ci'][0] <= 0:
                ties.append(a)
        winner = min(ties, key=lambda a: (a.alpha, a.score != 'q1', a.anchor != 'top'))
    fallback = None if winner else 'bconly_top'
    wname = winner.name if winner else fallback
    grep = gates(wname, 'REP') if winner else None
    sel = {'rule': SELECTION['rule'], 'gates_SEL': gsel, 'eligible': [a.name for a in elig],
           'tied_with_best': [a.name for a in ties], 'winner': winner.name if winner else None, 'fallback': fallback,
           'delivered_arm': wname,
           'confirmed_on_REP': bool(grep and grep['i_c3_real_beats_placebo'] and grep['ii_beats_straight_random'])
           if winner else None, 'gates_REP': grep}
    if wname and f'SEL|{wname}|c1' in table and f'REP|{wname}|c1' in table:
        s_, r_ = table[f'SEL|{wname}|c1']['primary'], table[f'REP|{wname}|c1']['primary']
        sel['sel_minus_rep_primary'] = (s_['point'] - r_['point']) if s_ and r_ else None
    # A12.1 lambda calibration and A12.2 / A3 lambda = 0 real vs placebo
    calib = {f'{a.name}|{c}': {'alpha': a.alpha, 'train_disp_over_dstar_ref': table[f'ALL|{a.name}|{c}']['train_disp_over_dstar_ref'],
                               'B_median_disp_over_dstar_ref': table[f'ALL|{a.name}|{c}']['median_disp']
                               / table[f'ALL|{a.name}|{c}']['dstar_ref_median']}
             for a in arms() for c in CRITICS if f'ALL|{a.name}|{c}' in table}
    doc = {'table': table, 'selection': sel, 'lambda_calibration': calib, 'runs': run_ids, 'qualifying': qual,
           'n_jobs': len(res), 'created_utc': runs.utc_now()}
    runs.write_json(out / 'a1_report.json', doc)
    for a in arm_names:
        t = table.get(f'SEL|{a}|c1')
        if t and t['primary']:
            print(f"{a:16s} SEL c1 primary {t['primary']['point']:+.4f} [{t['primary']['ci'][0]:+.4f}, "
                  f"{t['primary']['ci'][1]:+.4f}]  feas {t['feasible_before_share']:.2f}  dist {t['median_dist_over_dstar']:.2f}"
                  f"  gates {gsel.get(a)}")
    print('winner', sel['winner'], 'delivered', wname, 'confirmed', sel['confirmed_on_REP'])
    return doc


# ---------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------
def _todo(jobs, base, out):
    todo = []
    for j in jobs:
        j['hash'] = hashlib.sha256(json.dumps({**base, **{k: j[k] for k in sorted(j) if k != 'id'}}, sort_keys=True,
                                              default=str).encode()).hexdigest()
        j['json'], j['npz'] = str(out / 'jobs' / f"{j['id']}.json"), str(out / 'jobs' / f"{j['id']}.npz")
        jp = Path(j['json'])
        if jp.exists() and Path(j['npz']).exists() and json.loads(jp.read_text()).get('hash') == j['hash']:
            continue
        todo.append(j)
    return todo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--runs', nargs='*', type=int, default=None)
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--critics', nargs='*', default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', default=None)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--deliver', action='store_true')
    ap.add_argument('--arm', default=None, help='--deliver: arm name (default: the report\'s delivered arm)')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--pylib', default=str(REPO_ROOT / 'runs/critic_c3/_pylib'))
    ap.add_argument('--c3-run', default=None, help='C3 TD3-test run dir (fits/, referees/, ascent/, config.json)')
    ap.add_argument('--fit', default=None, help="fit file stem in <c3-run>/fits, e.g. 'T0_E' (-> T0_E_run{r}.pt, "
                    "a dict with 'c1' and 'c3' twins)")
    ap.add_argument('--placebo', default=None, help="placebo fit stem in <c3-run>/fits (a dict with 'c3' twins)")
    ap.add_argument('--data-dir', default=None, help='C3 data build (default: the one named in <c3-run>/config.json)')
    ap.add_argument('--critic-bundle', default=None, help='--deliver: the critic-1 bundle the actor is trained against')
    args = ap.parse_args(argv)
    if args.workers > 8:
        raise SystemExit('at most 8 worker processes')
    if args.report:
        return report(Path(args.resume))
    if args.deliver:
        import actor_a1_deliver as DL
        return DL.deliver(Path(args.resume), args)
    from rlsetup.critic.c3data import load_c3data
    import torch
    if not (args.c3_run and args.fit and args.placebo):
        raise SystemExit('--c3-run, --fit and --placebo are required (no default critic)')
    c3 = absp(args.c3_run)
    for f in (c3 / 'config.json', c3 / 'fits' / f'{args.fit}_run0.pt', c3 / 'fits' / f'{args.placebo}_run0.pt'):
        if not f.exists():
            raise SystemExit(f'missing {f}')
    sk = TD._sklearn(args.pylib)
    c3cfg = json.loads((c3 / 'config.json').read_text())
    data_dir = absp(args.data_dir) if args.data_dir else C3_DATA_ROOT / c3cfg['data_dir']
    d = load_c3data(data_dir)
    if c3cfg['data_hash'] != d.data_hash or c3cfg['build_sha256'] != d.build_sha256:
        raise SystemExit('the C3 TD3-test artefacts were made from another data build')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.resume) if args.resume else REPO_ROOT / 'runs/actor_a1' / f"offline{'_smoke' if args.smoke else ''}_{stamp}"
    (out / 'jobs').mkdir(parents=True, exist_ok=True)
    steps = args.steps or (2000 if args.smoke else ActorConfig().steps)
    code = code_digest()
    rp = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
          for k, v in __import__('rlsetup.provenance', fromlist=['run_provenance']).run_provenance().items()}
    cfg0 = json.loads((out / 'config.json').read_text()) if (out / 'config.json').exists() else {}
    resumes = cfg0.get('resumes', []) + ([{'utc': runs.utc_now(), 'argv': sys.argv[1:], 'code_sha256_now': code}]
                                         if cfg0 else [])
    runs.write_json(out / 'config.json', {
        'argv': cfg0.get('argv', sys.argv[1:]), 'resumes': resumes, 'data_dir': data_dir.name, 'data_hash': d.data_hash,
        'build_sha256': d.build_sha256, 'code_sha256': cfg0.get('code_sha256', code), 'code_files': CODE_FILES,
        'c3_td3_run': rel(c3), 'fit': args.fit, 'placebo': args.placebo, 'c3_td3_code_sha256': c3cfg['code_sha256'], 'steps': steps, 'smoke': args.smoke,
        'actor_config': ActorConfig(steps=steps).__dict__, 'arms': [a.__dict__ for a in arms()],
        'selection': SELECTION, 'sklearn': sk.__version__, 'torch': torch.__version__, 'provenance': rp})
    run_ids = args.runs if args.runs is not None else ([0] if args.smoke else list(range(2 * TD.TT['n_splits'])))
    arm_list = [a for a in arms() if args.arms is None or a.name in args.arms]
    crits = args.critics or (['c1', 'pl'] if args.smoke else list(CRITICS))
    if args.smoke and args.arms is None:
        arm_list = [a for a in arm_list if a.name == 'top_a1_q1']
    jobs = [dict(id=f'run{r}_{a.name}_{c}', run=r, arm=a.__dict__, critic=c, steps=steps,
                 n_ctx=TD.TT['n_contexts'], c3_run=rel(c3), fit=args.fit, placebo=args.placebo) for r in run_ids for a in arm_list for c in crits]
    jobs.sort(key=lambda j: (j['run'], j['arm']['kind'] != 'anchored'))
    todo = _todo(jobs, {'build': d.build_sha256, 'code': code}, out)
    t0, timing = time.time(), []
    print(f'{out}: {len(todo)} of {len(jobs)} jobs on {args.workers} workers', flush=True)
    if todo:
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(str(data_dir), args.pylib)) as ex:
            for i, fu in enumerate(as_completed([ex.submit(job, j) for j in todo]), 1):
                r = fu.result()
                timing.append(r)
                print(f"[{i}/{len(todo)}] {r['id']}: {r['seconds']:.1f} s (train {r['train_s']:.1f} s, wall "
                      f"{time.time() - t0:.0f} s)", flush=True)
    runs.write_json(out / f"timing_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')}.json",
                    {'wall_s': time.time() - t0, 'workers': args.workers, 'jobs': timing})
    if not args.smoke:
        report(out)
    return out


if __name__ == '__main__':
    main()
