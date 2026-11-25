"""A1 delivery (spec 4 with review A11): the selected arm trained on all round-E rows against the critic-1 bundle given by
`--critic-bundle`, 5 seeds; Barcelona proposals at uniform g^ for the median style (s~ = 0) and every Barcelona
person with a style (up to 8), in normalised and OCD units, before and after the D8 projection.

Called through `scripts/actor_a1.py --deliver --resume OFFLINE_DIR --critic-bundle B.pt [--arm NAME] [--workers 4]`; writes
OFFLINE_DIR/../deliver_<stamp>/ (actor bundles seed{k}.pt + .json, proposals.json, config.json).
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import datetime
import json
import os
import time
import numpy as np

import actor_a1 as A
import critic_c3_td3 as TD
from rlsetup import runs
from rlsetup.actor.config import ActorConfig, ArmSpec, arms
from rlsetup.critic.c3_config import BARCELONA_TARGET
from rlsetup.critic.config import KNOB_ORDER

COAST_NOTE = 'OCD ignores lsd_lock_coast (C3 sim compliance issue 2); the knob is output and scored but has no effect in OCD.'
_G = {}


def bundle_states(d, b, rows):
    """States of `rows` exactly as `C3Bundle.state(track, style, source)` builds them (own g^ and uniform g^)."""
    from rlsetup.critic.train import style_inputs
    rows = np.asarray(rows)
    s = style_inputs(d, rows, b.style_scaler)[0]
    s = np.where(d.has_style[rows][:, None], s, 0.)
    z = b.track_scaler.transform(d.z_raw, d.track[rows])
    z = np.where(np.isfinite(z), z, 0.)
    if list(b.sources) != list(d.games):
        raise ValueError('bundle sources differ from the data games')
    g = np.eye(len(b.sources))[d.game[rows]]
    S_own = np.column_stack([s, z, g]).astype(np.float32)
    S_uni = np.column_stack([s, z, np.full_like(g, 1. / len(b.sources))]).astype(np.float32)
    return S_own, S_uni, np.asarray(d.track_key[rows] == BARCELONA_TARGET)


def _init(data_dir):
    import torch
    from rlsetup.critic.c3_train import set_barcelona
    from rlsetup.critic.c3data import load_c3data
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    set_barcelona(BARCELONA_TARGET)
    _G['d'] = load_c3data(data_dir)


def prep(d, b, arm: ArmSpec, cfg):
    from rlsetup.actor.anchors import Pools
    from rlsetup.actor.score import TwinScore
    from rlsetup.actor.train import grad_norm_median, k_ref_of, lam_of
    rows = np.arange(d.n)
    score = TwinScore.from_bundle(b)
    S_own, S_uni, bm = bundle_states(d, b, rows)
    P = d.p[rows].astype(float)
    low, high = b.support_box()
    G = grad_norm_median(score, S_own, bm, P, arm.score)
    Dref = A.dstar_ref(d, rows)
    lam = 0. if arm.kind == 'bc_only' else lam_of(arm.alpha, Dref, G)
    pools = Pools(P, d.game[rows], d.track_key[rows])
    return dict(rows=rows, score=score, S_own=S_own, S_uni=S_uni, bm=bm, P=P, low=low, high=high, G=G, Dref=Dref,
                lam=lam, k_ref=k_ref_of(P), pools=pools)


def seed_job(j):
    import torch
    from rlsetup.actor.bundle import save_actor, sha256_file
    from rlsetup.actor.train import train_actor
    from rlsetup.critic.c3_bundle import C3Bundle
    from rlsetup.critic.train import seed_of
    d = _G['d']
    t0 = time.time()
    bpath = Path(j['bundle'])
    b = C3Bundle.load(bpath, require_td3_q=True)
    arm, cfg = ArmSpec(**j['arm']), ActorConfig(steps=j['steps'])
    x = prep(d, b, arm, cfg)
    ts = A.topsets_for(x['score'], arm.score, x['S_own'], x['S_uni'], x['bm'], d.game[x['rows']],
                       d.track_key[x['rows']], x['pools'], cfg)
    seed = seed_of('a1deliver', arm.name, j['k'])
    before = [q.detach().clone() for q in x['score'].parameters()]
    actor, log = train_actor(x['score'], x['S_own'], x['S_uni'], x['bm'], x['P'], x['low'], x['high'], mode=arm.score,
                             anchor='own' if arm.anchor == 'own' else 'top', lam=x['lam'],
                             bc_weight=0. if arm.kind == 'free' else 1., topsets=ts[:4], k_ref=x['k_ref'], cfg=cfg,
                             seed=seed, dstar_ref=x['Dref'])
    unchanged = all(torch.equal(a, c) for a, c in zip(before, x['score'].parameters()))
    meta = {'critic_bundle': bpath.name, 'critic_bundle_sha256': sha256_file(bpath), 'arm': arm.__dict__,
            'arm_name': arm.name, 'seed_index': j['k'], 'seed': seed, 'steps': cfg.steps, 'lam': x['lam'], 'G': x['G'],
            'dstar_ref': x['Dref'], 'k_ref': x['k_ref'], 'mode': arm.score,
            'state_convention': 'C3Bundle.state(track, style, source): [s~ 9, z^ 5, g^ 5], no extra scaling (A4)',
            'data_hash': d.data_hash, 'build_sha256': d.build_sha256, 'code_sha256': j['code'],
            'provenance': j['prov'], 'critic_unchanged': bool(unchanged), 'train_curve': log['curve'],
            'topsets': ts[4], 'created_utc': runs.utc_now()}
    save_actor(j['out'], actor, meta)
    return {'k': j['k'], 'seconds': time.time() - t0, 'curve': log['curve'][-1]}


def proposals(d, b, bpath, arm: ArmSpec, bundles, cfg):
    """Barcelona proposals at uniform g^ per seed and style; projection toward the nearest feasible member of the
    Barcelona layout's top set (all rows, ranked by the critic at that state)."""
    import torch
    from rlsetup.actor.anchors import Pools, build_topsets, project
    from rlsetup.actor.bundle import ActorBundle
    from rlsetup.actor.model import feasible, lift_warn, to_setup
    from rlsetup.actor.score import TwinScore
    from rlsetup.critic.c3_bundle import hard_rule
    from rlsetup.critic.knobs import denormalise, knob_feasibility
    from ocd_lap import aero_map
    if b.car != __import__('rlsetup.critic.config', fromlist=['CarConfig']).CarConfig():
        raise ValueError('bundle car differs from the default CarConfig used by the penalties')
    rows = np.arange(d.n)
    score = TwinScore.from_bundle(b)
    bm_rows = np.flatnonzero((d.track_key == BARCELONA_TARGET) & d.has_style)
    persons = sorted({int(p) for p in d.person[bm_rows]})[:8]
    styles = [('median', None)] + [(f'person{i + 1}', d.style_raw[bm_rows[d.person[bm_rows] == p][0]])
                                   for i, p in enumerate(persons)]
    U = np.unique(np.round(d.p[d.track_key == BARCELONA_TARGET].astype(float), 8), axis=0)
    bud = TD.budget(d, rows, np.flatnonzero(d.track_key == BARCELONA_TARGET))
    dstar_bcn = float(np.median([x[1] for x in bud]))
    pools = Pools(d.p.astype(float), d.game, d.track_key)
    crit = b.critic(BARCELONA_TARGET, None)
    out = {'dstar_barcelona_median': dstar_bcn, 'n_barcelona_unique_setups': int(len(U)), 'note_coast': COAST_NOTE,
           'styles': [s for s, _ in styles], 'per_seed': []}
    acts = [ActorBundle.load(p) for p in bundles]
    for k, ab in enumerate(acts):
        ab.check_critic(bpath)
        recs = []
        for name, sty in styles:
            st = b.state(BARCELONA_TARGET, sty, None).numpy()[None]
            pi = ab.act(st)
            sets, mask, idx, _ = build_topsets(lambda P, S, bm: score.value(P, S, bm, arm.score), st, np.ones(1, bool),
                                               np.zeros(1, int), np.array([BARCELONA_TARGET], object), np.ones(1, bool),
                                               pools, cfg.top_frac, cfg.top_min)
            pp, infeas, moved, _ = project(pi, sets, mask, idx, feasible, cfg.bisect_halvings)
            rec = {'style': name}
            for tag, p in (('raw', pi), ('projected', pp)):
                with torch.no_grad():
                    q1, q2 = crit(torch.as_tensor(st), torch.as_tensor(p, dtype=torch.float32))
                nn = np.sqrt(((U - p[0]) ** 2).sum(1))
                j = int(np.argmin(nn))
                x = denormalise(p[0])
                s_ = to_setup(p[0])
                rec[tag] = {'p': p[0].tolist(), 'ocd': {kk: float(v) for kk, v in zip(KNOB_ORDER, x)},
                            'q1': float(q1[0]), 'q2': float(q2[0]), 'K_b': float(knob_feasibility(p)[0]),
                            'lift_warnings': aero_map.lift_warnings(s_), 'feasible': bool(feasible(p)[0]),
                            'nn_dist': float(nn[j]), 'nn_dist_over_dstar': float(nn[j] / dstar_bcn),
                            'nearest_real_ocd': {kk: float(v) for kk, v in zip(KNOB_ORDER, denormalise(U[j]))},
                            'lsd_lock_coast': float(x[KNOB_ORDER.index('lsd_lock_coast')])}
            rec['projection_moved'] = float(moved[0])
            rec['infeasible_before'] = bool(infeas[0])
            rec['hard_rule_mean_abs_grad'] = hard_rule(crit, torch.as_tensor(st[0]), pp).tolist()
            recs.append(rec)
        out['per_seed'].append(recs)
    # between-seed spread per style (D* units, projected)
    spread = {}
    for i, (name, _) in enumerate(styles):
        Pk = np.array([out['per_seed'][k][i]['projected']['p'] for k in range(len(acts))])
        D = np.sqrt(((Pk[:, None] - Pk[None]) ** 2).sum(-1))
        spread[name] = {'max_pairwise_over_dstar': float(D.max() / dstar_bcn),
                        'mean_pairwise_over_dstar': float(D[np.triu_indices(len(Pk), 1)].mean() / dstar_bcn)}
    out['between_seed_spread'] = spread
    return out


def deliver(offline: Path, args):
    from rlsetup.critic.c3_bundle import C3Bundle
    from rlsetup.critic.c3data import load_c3data
    if not args.critic_bundle:
        raise SystemExit('--critic-bundle is required (no default critic)')
    bpath = A.absp(args.critic_bundle)
    rep = json.loads((offline / 'a1_report.json').read_text())
    name = args.arm or rep['selection']['delivered_arm']
    arm = next(a for a in arms() if a.name == name)
    b = C3Bundle.load(bpath, require_td3_q=True)
    bp = b.meta.get('provenance', {})
    data_dir = A.absp(args.data_dir) if args.data_dir else A.C3_DATA_ROOT / bp['data_dir']
    d = load_c3data(data_dir)
    if bp.get('build_sha256') not in (None, d.build_sha256):
        raise SystemExit('the critic bundle was built from another data build')
    # the bundle's state convention reproduced row-wise (A4): spot check
    S_own, S_uni, _ = bundle_states(d, b, np.arange(d.n))
    for r in list(np.flatnonzero(d.has_style)[:20]) + list(np.flatnonzero(~d.has_style)[:20]):
        ref = b.state(d.track_key[r], d.style_raw[r] if d.has_style[r] else None, d.games[d.game[r]]).numpy()
        if not np.allclose(ref, S_own[r], atol=1e-6):
            raise AssertionError(f'state convention differs from C3Bundle.state at row {r}')
    off_cfg = json.loads((offline / 'config.json').read_text())
    steps = args.steps or off_cfg['steps']
    out = offline.parent / f"deliver_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')}"
    out.mkdir(parents=True)
    code = A.code_digest()
    from rlsetup.provenance import run_provenance
    prov = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
            for k, v in run_provenance().items()}
    runs.write_json(out / 'config.json', {'offline_run': offline.name, 'arm': arm.__dict__, 'arm_name': name,
                                          'selection': rep['selection'], 'steps': steps, 'seeds': args.seeds,
                                          'critic_bundle': A.rel(bpath), 'critic_bundle_sha256': __import__(
                                              'rlsetup.actor.bundle', fromlist=['sha256_file']).sha256_file(bpath),
                                          'data_dir': data_dir.name,
                                          'data_hash': d.data_hash, 'build_sha256': d.build_sha256,
                                          'code_sha256': code, 'provenance': prov})
    jobs = [dict(k=k, arm=arm.__dict__, steps=steps, code=code, prov=prov, out=str(out / f'seed{k}.pt'),
                 bundle=str(bpath))
            for k in range(args.seeds)]
    t0 = time.time()
    with ProcessPoolExecutor(min(args.workers, args.seeds), initializer=_init, initargs=(str(data_dir),)) as ex:
        res = list(ex.map(seed_job, jobs))
    for r in res:
        print(f"seed {r['k']}: {r['seconds']:.0f} s, final {r['curve']}", flush=True)
    _init(str(data_dir))
    props = proposals(d, b, bpath, arm, [j['out'] for j in jobs], ActorConfig(steps=steps))
    props['wall_s'] = time.time() - t0
    runs.write_json(out / 'proposals.json', props)
    print(out)
    return out
