"""A2 round 2 runner (docs/specs/A2_round2_loop.md §0, §0b; review A2_round2_review.md B1-B18). Needs the sf70h_f1 car:

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a2_round2.py CMD ...

    b18                          compare the B18 re-runs (cap 8) with their round-1 results (bit-identity)
    rescore [--procs 8]          round-1 jobs -> label7.json (7 clean stochastic laps, extra seeds as needed)
    rescore-worker --dirs D ...  (used by rescore)
    qss-list --round K           build + hash the QSS batch of round K (2: initial ~1,000; >= 3: ~100 around the top 3)
    qss-run --round K [--procs 8]   QSS lap of every point (workers: qss-worker)
    data [--upto K]              driven + QSS tables and labels from everything stored (rounds 1..K)
    critic --round K             two-head critic of round K: grouped CV of all arms, gates, twins (data of rounds < K)
    propose --round K            actor update + wave-1 list of round K (2 controls, 12 proposals, 6 perturbations)
    wave2 --round K              wave-2 list (top 3 of wave 1 + round 1's top 3 in round 2; 2 fresh seeds each)
    close --round K              round summary: confirmed best, stop rule (B17), forward CV, next radius
    loop [--round K] [--last 4]  rounds K..last: qss-list/run, critic, propose, run wave 1, wave2, run, close, stop?
Options: --smoke (root runs/a2_pilot/round2/smoke, short fine-tune, tiny critic / actor grids, 1 round).
Everything is written under runs/a2_pilot/round2 (the round-1 job folders get label7.json only).
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a2 import config as C          # noqa: E402
from rlsetup.provenance import sha256_file  # noqa: E402
from rlsetup.runs import write_json, read_json   # noqa: E402
from a2_pilot import PY, ENV, now, load_specs, job_dir, done   # noqa: E402

R1 = C.OUT_ROOT
R2 = C.OUT_ROOT / 'round2'
R1_LISTS = [R1 / 'lists/c0.json', R1 / 'lists/round1_c234.json', R1 / 'lists/round1_c1.json']


ROOT = R2          # set to R2 / 'smoke' by --smoke
SMOKE = False
POOL = {2: (5, 6), 3: (7, 8), 4: (9, 10)}      # B15: R5 control seeds per round (proposals use the same pool)
FIRST_ROUND, LAST_ROUND = min(POOL), max(POOL)  # B17 hard cap
QSS_GATE_SCOPE = 'actor region excluding the space-filling sample (f)'
CONFIRM_SEED0 = 11                              # confirmation seeds beyond the pool: 11, 12, ... (fresh per setup)
A1_PROPOSALS = C.ACTOR_WORKTREE / 'runs/actor_a1/deliver_20261123_120856Z/proposals.json'


def r1_specs():
    """Round-1 specs, the A4 repeat dropped (B3)."""
    return [s for s in load_specs(R1_LISTS) if s.get('tag') != 'a4_repeat']


# --- B18 ----------------------------------------------------------------------------------------------------------
def strip_wall(x):
    """x without wall-clock fields (any key containing 'wall'), recursively."""
    if isinstance(x, dict):
        return {k: strip_wall(v) for k, v in x.items() if 'wall' not in k}
    if isinstance(x, list):
        return [strip_wall(v) for v in x]
    return x


def cmd_b18(args):
    keys = ('J', 'n_flying', 'status', 'kept_step', 'J_by_step', 'report', 'stochastic', 'frozen_report')
    out, all_ok = [], True
    for s in load_specs([R2 / 'lists/b18.json']):
        a = read_json(job_dir(R2 / 'b18', s) / 'result.json')
        b = read_json(job_dir(R1, s) / 'result.json')
        if a is None:
            print('pending', s['name'], s['seed'])
            all_ok = False
            continue
        diff = [k for k in keys if json.dumps(strip_wall(a.get(k)), sort_keys=True)
                != json.dumps(strip_wall(b.get(k)), sort_keys=True)]
        ha = [c['policy_sha256'] for c in a['candidates']]
        hb = [c['policy_sha256'] for c in b['candidates']]
        if ha != hb:
            diff.append('policy_sha256')
        ra, rb = a.get('finetune_record') or {}, b.get('finetune_record') or {}
        ra, rb = strip_wall(ra), strip_wall(rb)
        fr = [k for k in sorted(set(ra) | set(rb)) if json.dumps(ra.get(k), sort_keys=True) != json.dumps(rb.get(k), sort_keys=True)]
        rec = {'job': s['job_id'], 'name': f"{s['group']}_{s['name']}_s{s['seed']}", 'identical': not diff and not fr,
               'diff': diff, 'finetune_record_diff': fr, 'J': a['J'], 'J_round1': b['J']}
        all_ok &= rec['identical']
        out.append(rec)
        print(json.dumps(rec))
    write_json(R2 / 'b18/compare.json', {'created': now(), 'all_identical': all_ok, 'jobs': out})
    print('ALL IDENTICAL' if all_ok else 'NOT IDENTICAL / INCOMPLETE')


# --- re-scoring of round 1 (B3, 0b.7) --------------------------------------------------------------------------------
def cmd_rescore_worker(args):
    import torch as th
    from rlsetup.a2.job import Context
    from rlsetup.a2.rescore import rescore_job
    th.set_num_threads(1)
    ctx = Context(C.A2Config(), R1 / 'cache')
    for d in args.dirs:
        rescore_job(d, ctx, log=lambda m: print(now(), m, flush=True))


def rescore_dirs(specs, root):
    """Job folders needing a label7.json, the ones with most missing clean laps first."""
    from rlsetup.a2.labels import label7
    todo = []
    for s in specs:
        d = job_dir(root, s)
        r = read_json(d / 'result.json')
        if not r or r.get('job') != s['job_id']:
            raise SystemExit(f'{d.name}: missing matching result.json')
        saved = read_json(d / 'label7.json')
        if saved and saved.get('job') == s['job_id'] and (saved['label']['complete'] or r['status'] == 'infeasible'):
            continue
        lab = label7(r.get('stochastic') or [])
        todo.append((0 if lab['complete'] else -(7 - lab['n_clean']), str(d)))
    return [d for _, d in sorted(todo)]


def run_workers(dirs, procs, logname):
    """Round-robin the folders over `procs` worker processes; wait for all."""
    if procs < 1:
        raise SystemExit('Re-score worker limit must be positive')
    chunks = [dirs[i::procs] for i in range(procs) if dirs[i::procs]]
    R2.mkdir(parents=True, exist_ok=True)
    procs_ = []
    for i, ch in enumerate(chunks):
        fh = open(R2 / f'{logname}_{i}.log', 'a')
        procs_.append(subprocess.Popen([PY, str(Path(__file__).resolve()), 'rescore-worker', '--dirs', *ch], env=ENV,
                                       stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO)))
    rc = [p.wait() for p in procs_]
    if any(rc):
        raise SystemExit(f'rescore workers failed: {rc}')


def cmd_rescore(args):
    specs = r1_specs()
    dirs = rescore_dirs(specs, R1)
    print(f'{now()} rescore {len(dirs)} job folders on {args.procs} processes', flush=True)
    run_workers(dirs, args.procs, 'rescore')
    missing = rescore_dirs(specs, R1)
    if missing:
        raise SystemExit(f'Re-score workers left {len(missing)} jobs without labels')
    print(f'{now()} rescore done', flush=True)


# --- shared helpers -------------------------------------------------------------------------------------------------
def require_round(k):
    if not FIRST_ROUND <= k <= LAST_ROUND:
        raise SystemExit(f'B17: round must be in {FIRST_ROUND}..{LAST_ROUND}, got {k}')


def forward_passed(rho):
    return rho is not None and math.isfinite(rho) and rho > 0


def previous_summary(k):
    prev = read_json(rdir(k - 1) / 'summary.json')
    if prev is None:
        raise SystemExit(f'B17: round {k - 1} has no summary; round {k} cannot start')
    return prev


def require_open_round(k):
    """Check continuation before starting any new acquisition, including standalone commands."""
    require_round(k)
    if k > FIRST_ROUND:
        prev = previous_summary(k)
        rho = prev.get('forward_cv', {}).get('spearman')
        if prev.get('round') != k - 1 or prev.get('continue') is not True or not forward_passed(rho):
            raise SystemExit(f'B17: round {k - 1} did not authorize round {k}')


def require_completed_wave(k, wave):
    path = ROOT / 'lists' / f'r{k}_{wave}.json'
    data = read_json(path)
    if data is None:
        raise SystemExit(f'Round {k} {wave} has no job list: {path}')
    missing = [sp['job_id'] for sp in data['jobs'] if not done(ROOT, sp)]
    if missing:
        raise SystemExit(f'Round {k} {wave} is missing job results: {", ".join(missing)}')
    return data


def base_env():
    """(R5 TrainConfig, Track, R5 setup)."""
    from ocd_lap.track import Track
    from rlsetup.driving import setups
    from rlsetup.driving.train_config import train_config_from_dict
    cfg = train_config_from_dict(json.loads((C.R5_MODEL_DIR / 'config.json').read_text()))
    return cfg, Track(cfg.env.track), setups.get(cfg.env.setup)


def qss_r5():
    f = R2 / 'qss_r5.json'
    if not f.exists():
        from rlsetup.a2.tables import compute_qss
        cfg, tr, base = base_env()
        write_json(f, {'qss_r5_s': float(compute_qss(tr, base, cfg.env).lap_time_s), 'created': now()})
    return read_json(f)['qss_r5_s']


def round_sources(upto):
    """[(root, specs, round)] of every driven list up to round `upto`."""
    src = [(R1, r1_specs(), 1)]
    for k in range(2, upto + 1):
        for f in sorted((ROOT / 'lists').glob(f'r{k}_*.json')):
            src.append((ROOT, read_json(f)['jobs'], k))
    return src


def qss_batch_rows(upto):
    rows = []
    for k in range(2, upto + 1):
        for f in sorted((R2 / 'qss').glob(f'batch_r{k}_rows_*.jsonl')):
            rows += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return rows


def require_qss_batch(k):
    path = R2 / 'qss' / f'batch_r{k}.json'
    batch = read_json(path)
    if batch is None:
        raise SystemExit(f'Round {k} has no QSS batch list: {path}')
    done_keys = {json.loads(line)['setup_key'] for f in (R2 / 'qss').glob(f'batch_r{k}_rows_*.jsonl')
                 for line in f.read_text().splitlines() if line.strip()}
    missing = {point['setup_key'] for point in batch['points']} - done_keys
    if missing:
        raise SystemExit(f'Round {k} QSS batch is missing {len(missing)} results')


def load_data(upto):
    """Driven rows of rounds <= upto; QSS batches of rounds <= upto + 1 (a round's batch is run before its critic)."""
    from rlsetup.a2 import dataset
    return dataset.build(round_sources(upto), job_dir, qss_batch_rows(upto + 1), qss_r5())


# --- QSS batch (B5, B6) ----------------------------------------------------------------------------------------------
def cmd_qss_list(args):
    from rlsetup.a2 import qss_batch, dataset
    k = args.round
    require_open_round(k)
    out = R2 / 'qss' / f'batch_r{k}.json'
    if out.exists():
        print('exists', out, read_json(out)['hash'][:16])
        return
    cfg, _, base = base_env()
    snap = C.A2Config().snap_rel_tol
    dr, qr, summ = load_data(k - 1)
    st = [s for s in dataset.setup_table(dr) if s['n_reliable'] > 0]
    if k == 2:
        top5 = sorted([s for s in st if not s['is_r5']], key=lambda s: s['y_drv'])[:5]
        clean = [(s['name'], s['p']) for s in st]
        pts, rej, counts = qss_batch.initial_batch(base, snap, [(s['name'], s['p']) for s in top5], clean,
                                                    C.ACTOR_WORKTREE / 'runs/actor_a1/deliver_20261123_120856Z/proposals.json')
        extra = {'top5': [(s['name'], s['y_drv']) for s in top5], 'n_clean_centres': len(clean)}
    else:
        top3 = previous_summary(k)['top3_for_qss']
        seen = {r['setup_key'] for r in qr}
        pts, rej = qss_batch.round_batch(base, snap, [(t['name'], t['p']) for t in top3], k, seen)
        counts, extra = {'unique_feasible': len(pts)}, {'top3': top3}
    write_json(out, {'round': k, 'hash': qss_batch.batch_hash(pts), 'n': len(pts), 'counts': counts,
                     'rules': qss_batch.__doc__, 'seed': qss_batch.SEED, 'points': pts, 'rejected': rej,
                     'created': now(), **extra})
    print(f'wrote {out}: {len(pts)} points, hash {qss_batch.batch_hash(pts)[:16]}', counts)


def cmd_qss_worker(args):
    from rlsetup.a2 import qss_batch
    require_open_round(args.round)
    cfg, tr, base = base_env()
    snap = C.A2Config().snap_rel_tol
    b = read_json(R2 / 'qss' / f'batch_r{args.round}.json')
    f = R2 / 'qss' / f'batch_r{args.round}_rows_{args.worker}.jsonl'
    done = {json.loads(x)['setup_key'] for x in f.read_text().splitlines() if x.strip()} if f.exists() else set()
    with open(f, 'a') as fh:
        for i, pt in enumerate(b['points']):
            if i % args.procs != args.worker or pt['setup_key'] in done:
                continue
            fh.write(json.dumps(dict(qss_batch.qss_row(pt, tr, cfg.env, base, snap), batch_round=args.round)) + '\n')
            fh.flush()


def cmd_qss_run(args):
    require_open_round(args.round)
    if args.procs < 1:
        raise SystemExit('QSS worker limit must be positive')
    print(f'{now()} QSS batch round {args.round} on {args.procs} processes', flush=True)
    ps = [subprocess.Popen([PY, str(Path(__file__).resolve()), 'qss-worker', '--round', str(args.round),
                            '--procs', str(args.procs), '--worker', str(i)], env=ENV, cwd=str(REPO))
          for i in range(args.procs)]
    rc = [p.wait() for p in ps]
    n = sum(len(f.read_text().splitlines()) for f in (R2 / 'qss').glob(f'batch_r{args.round}_rows_*.jsonl'))
    print(f'{now()} QSS batch done rc {rc}, {n} rows', flush=True)
    if any(rc):
        raise SystemExit(1)
    require_qss_batch(args.round)


def cmd_data(args):
    from rlsetup.a2 import dataset
    dr, qr, summ = load_data(args.upto)
    print(json.dumps(summ, indent=1))
    print(len(dr), 'driven rows,', sum(r['reliable'] for r in dr), 'reliable;', len(qr), 'QSS rows')
    for s in sorted(dataset.setup_table(dr), key=lambda s: (np.isnan(s['y_drv']), s['y_drv'])):
        print(f"{s['group']:3} {s['name']:28} n {s['n']} rel {s['n_reliable']} y_drv {s['y_drv']:+.3f} % "
              f"y_qss {s['y_qss']:+.3f} % clean {s['clean_rate']:.2f} g_det {s['g_det']:+.3f}")


# --- critic (B7-B10) ------------------------------------------------------------------------------------------------
def critic_cfg():
    from rlsetup.a2.critic2 import CriticConfig
    return CriticConfig(steps_grid=(100, 200), w_drv_grid=(1., 3.), n_boot=200, gp_restarts=1) if SMOKE else CriticConfig()


def rdir(k):
    return ROOT / f'round{k}'


def train_rows(dr, qr):
    """Driven training rows: reliable labels only (0b.7: unreliable = QSS only)."""
    return [r for r in dr if r['reliable']], qr


def cmd_critic(args):
    from rlsetup.a2 import critic2
    k = args.round
    require_open_round(k)
    out = rdir(k) / 'critic.pt'
    if out.exists():
        read_accepted_critic(k)
        print('exists', out)
        return
    if not SMOKE:
        require_qss_batch(k)
        if rescore_dirs(r1_specs(), R1):
            raise SystemExit('Round-1 labels are incomplete; finish the re-score before fitting the critic')
    cfg = critic_cfg()
    dr, qr, summ = load_data(k - 1 if not SMOKE else 1)
    D, Q = train_rows(dr, qr)
    sd, sq = summ['control_sto_s'] / 100., summ['qss_r5_s'] / 100.
    t = time.time()
    rep, chosen = critic2.cv_report(Q, D, cfg, sd, sq)
    rep['wall_s'] = time.time() - t
    prim = rep['arms']['residual']
    gate_qss = prim['qss_actor_region']['r2'] > cfg.qss_r2_gate
    gate_fields = {'gate_qss_r2': gate_qss, 'gate_qss_scope': QSS_GATE_SCOPE,
                   'gate_qss_all_rows_pass': prim['qss']['r2'] > cfg.qss_r2_gate}
    deployed_rmse = rep['arms']['base3_deployed']['drv']['rmse_s']
    beats_base3 = prim['drv']['rmse_s'] < deployed_rmse
    write_json(rdir(k) / 'critic_cv.json', {**rep, **gate_fields, 'mlp_beats_base3': beats_base3,
                                            'base3_comparison': 'base3_deployed', 'labels': summ,
                                            'chosen': {a: list(v) for a, v in chosen.items()}})
    arm = 'residual'
    if not gate_qss:
        raise SystemExit(f'B10: QSS head CV R² {prim["qss_actor_region"]["r2"]:.3f} did not exceed '
                         f'{cfg.qss_r2_gate:g} in the {QSS_GATE_SCOPE}')
    w, st = chosen[arm]
    tc, tinfo = critic2.fit_twins(Q, D, arm, w, st, cfg)
    # 3-number baseline on all training rows (used by the actor if the MLP does not beat it, B9)
    Pd = np.array([r['p'] for r in D])
    keys = np.array([r['setup_key'] for r in D])
    b3 = critic2.base3_fit(np.array([r['y_qss'] for r in D]), critic2.nearest_dist(Pd, Pd, keys, keys),
                           np.array([r['y_drv'] for r in D]))
    meta = {'round': k, 'arm': arm, 'w_drv': w, 'steps': st, 'twins': tinfo, **gate_fields,
            'mlp_beats_base3': beats_base3, 'actor_score': 'mlp' if beats_base3 else 'base3',
            'base3_w': b3.tolist(), 'labels': summ, 'config': critic2.config_dict(cfg), 'created': now(),
            'measured_P': sorted({tuple(r['p']) for r in D}), 'n_train_drv': len(D), 'n_train_qss': len(Q)}
    critic2.save(out, tc, meta)
    print(f'{now()} critic round {k}: QSS R2 {prim["qss"]["r2"]:.3f} (actor region '
          f'{prim["qss_actor_region"]["r2"]:.3f}) drv RMSE {prim["drv"]["rmse_s"]:.3f} s '
          f'(deployed base3 {deployed_rmse:.3f} s) rho {prim["drv"]["spearman"]:.2f} '
          f'chosen w {w} steps {st}; actor score {meta["actor_score"]}; {rep["wall_s"]:.0f} s', flush=True)


def read_accepted_critic(k):
    import torch
    path = rdir(k) / 'critic.pt'
    if not path.exists():
        raise SystemExit(f'Round {k} has no accepted critic checkpoint: {path}')
    checkpoint = torch.load(path, weights_only=False)
    meta = checkpoint.get('meta', {})
    if meta.get('round') != k or meta.get('gate_qss_r2') is not True:
        raise SystemExit(f'B10: cached critic did not pass the gate for round {k}; archive {path} before refitting')
    return checkpoint


def load_critic(k):
    from rlsetup.a2 import critic2
    d = read_accepted_critic(k)
    feat = critic2.Features([0., 1.], d['feat']['use_q1'])
    feat.mu, feat.sd = d['feat']['mu'], d['feat']['sd']
    cfg = critic2.CriticConfig(**{kk: tuple(v) if isinstance(v, list) else v for kk, v in d['meta']['config'].items()})
    models = []
    for stt in d['states']:
        m = critic2.TwoHead(15 + feat.use_q1, cfg.hidden, 'free' if d['mode'] == 'drv_only' else d['mode'], 0)
        m.load_state_dict(stt)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
    return critic2.TwinCriticOCD(models, feat, d['mode']), d['meta']


def acquisition_score(tc, meta):
    from rlsetup.a2.actor2 import Score
    return Score(tc, meta['actor_score'], meta['base3_w'], measured=meta['measured_P'])


def check_wave_critic(k, wave, meta):
    """Prevent scoring an existing proposal batch with a different critic."""
    digest = wave.get('critic_sha256')
    if digest is not None and digest != sha256_file(rdir(k) / 'critic.pt'):
        raise SystemExit(f'Round {k} wave 1 was generated by a different critic checkpoint')
    score_kind = wave.get('actor', {}).get('score_kind')
    if score_kind is not None and score_kind != meta['actor_score']:
        raise SystemExit(f'Round {k} wave 1 used a different acquisition score')


# --- actor + job lists ------------------------------------------------------------------------------------------------
def a2cfg_r2():
    from dataclasses import replace
    c = C.smoke_config() if SMOKE else C.A2Config()
    return replace(c, eval=replace(c.eval, sto_until_clean=7, sto_max=30))


def feasible_fn_of(base):
    from rlsetup.a2 import setup_map
    snap = C.A2Config().snap_rel_tol

    def f(P):
        out = []
        for p in np.atleast_2d(P):
            if np.any(np.abs(p) > 1 + 1e-9):
                out.append(False)
                continue
            st = setup_map.setup_from_p(p, base, snap)
            out.append(setup_map.feasibility(setup_map.p_of(st), st)['feasible'])
        return np.array(out, bool)
    return f


def a1_inits():
    prop = read_json(A1_PROPOSALS)
    return {k: np.asarray(next(r for r in recs if r['style'] == 'median')['projected']['p'], float).reshape(-1)
            for k, recs in enumerate(prop['per_seed'])}


def state_of(k):
    """Loop state before round k: radius, incumbent (setup_key, name, p)."""
    if k == 2:
        return {'r': 0.3, 'incumbent': None}
    return previous_summary(k)['next_state']


def write_round_list(k, wave, specs, extra):
    from rlsetup.a2.joblist import list_hash
    path = ROOT / 'lists' / f'r{k}_{wave}.json'
    if path.exists():
        old = read_json(path)
        if old['list_hash'] != list_hash(specs):
            raise SystemExit(f'{path} exists with another hash')
        print('list unchanged', path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {'list_hash': list_hash(specs), 'n_jobs': len(specs), 'created_utc': now(), 'jobs': specs,
                      **extra})
    print(f'wrote {path}: {len(specs)} jobs')
    return path


def cmd_propose(args):
    import torch
    from dataclasses import replace
    from rlsetup.a2 import actor2, dataset, setup_map
    from rlsetup.a2.joblist import make_spec
    k = args.round
    require_open_round(k)
    torch.set_num_threads(1)
    tc, meta = load_critic(k)
    existing = read_json(ROOT / 'lists' / f'r{k}_w1.json')
    if existing is not None:
        check_wave_critic(k, existing, meta)
        print('exists', k)
        return
    cfg_a = actor2.Actor2Config(steps=100, n_proposals=2, n_perturb=1, alphas=(0.5, 1.)) if SMOKE else actor2.Actor2Config()
    dr, qr, summ = load_data(k - 1 if not SMOKE else 1)
    stable = dataset.setup_table(dr)
    measured = np.array([s['p'] for s in stable], float)
    score = acquisition_score(tc, meta)
    st = state_of(k)
    _, _, base = base_env()
    p_r5 = setup_map.p_of(base)
    inc = st['incumbent']
    inc_p = np.asarray(inc['p'], float) if inc else p_r5
    t = time.time()
    props, perts, info = actor2.update(score, stable, a1_inits(), st['r'], feasible_fn_of(base), measured, inc_p,
                                       cfg_a, log=lambda m: print(now(), m, flush=True))
    info['wall_s'] = time.time() - t
    info['score_kind'] = meta['actor_score']
    info['incumbent'] = inc['name'] if inc else 'R5'
    write_json(rdir(k) / 'actor.json', {'proposals': props, 'perturbations': perts, 'info': info, 'created': now()})
    a2 = a2cfg_r2().to_dict()
    pool = POOL.get(k, (5, 6))
    snap = C.A2Config().snap_rel_tol
    specs = []
    n_ctl = 1 if SMOKE else 2
    for i in range(n_ctl):
        specs.append(make_spec(f'R{k}', 'r5_ft', setup_map.physical_of(base), pool[i], True, a2,
                               {'rule': 'R5 control (B15)', 'round': k}))
    for i, c in enumerate(props):
        x = setup_map.physical_of(setup_map.setup_from_p(c['p'], base, snap))
        specs.append(make_spec(f'R{k}', f'prop{i + 1:02d}', x, pool[i % 2], True, a2,
                               {'rule': 'actor proposal (B13)', 'round': k, **{kk: v for kk, v in c.items()
                                                                               if kk not in ('p', 'p_pre')}}))
    for i, c in enumerate(perts):
        x = setup_map.physical_of(setup_map.setup_from_p(c['p'], base, snap))
        specs.append(make_spec(f'R{k}', f'pert{i + 1}', x, pool[i % 2], True, a2,
                               {'rule': f'perturbation of the incumbent ({info["incumbent"]}) at radius r', 'round': k,
                                **{kk: v for kk, v in c.items() if kk != 'p'}}))
    write_round_list(k, 'w1', specs, {'round': k, 'wave': 1, 'critic_sha256': sha256_file(rdir(k) / 'critic.pt'),
                                      'actor': {kk: v for kk, v in info.items() if kk != 'candidates'}})
    print(f'{now()} propose round {k}: alpha {info["alpha"]}, {len(props)} proposals, {len(perts)} perturbations, '
          f'projection rate {info["projection_rate"]:.2f}, {info["wall_s"]:.0f} s', flush=True)


def fresh_seeds(used, pool, n):
    out = [s for s in pool if s not in used][:n]
    s = CONFIRM_SEED0
    while len(out) < n:
        if s not in used and s not in out:
            out.append(s)
        s += 1
    return out


def cmd_wave2(args):
    from rlsetup.a2 import dataset
    from rlsetup.a2.joblist import make_spec
    k = args.round
    require_open_round(k)
    wave1 = require_completed_wave(k, 'w1')
    check_wave_critic(k, wave1, read_accepted_critic(k)['meta'])
    w1 = wave1['jobs']
    if (ROOT / 'lists' / f'r{k}_w2.json').exists():
        print('exists', k)
        return
    dr, qr, summ = load_data(k if not SMOKE else 1)
    if SMOKE:
        dr = dr + dataset.driven_rows([(ROOT, w1, k)], job_dir)
        from rlsetup.a2.labels import relabel
        relabel(dr, summ['qss_r5_s'])
    stable = {s['setup_key']: s for s in dataset.setup_table(dr)}
    w1_ids = {sp['job_id'] for sp in w1}
    w1_rows = [r for r in dr if r['job'] in w1_ids and not r['is_control'] and r['reliable']]
    top = []
    for r in sorted(w1_rows, key=lambda r: r['y_drv']):
        if r['setup_key'] not in [t['setup_key'] for t in top]:
            top.append(r)
    n_top = 1 if SMOKE else 3
    picks = [(r, 'wave-1 top 3') for r in top[:n_top]]
    if k == 2 and not SMOKE:
        r1 = sorted([s for s in stable.values() if 1 in s['rounds'] and not s['is_r5'] and s['n_reliable'] > 0
                     and s['all_reliable']], key=lambda s: s['y_drv'])[:3]
        picks += [(s, 'round-1 top 3 (B16)') for s in r1]
    a2 = a2cfg_r2().to_dict()
    pool = POOL.get(k, (5, 6))
    specs, log = [], []
    for r, why in picks:
        s = stable[r['setup_key']]
        need = 1 if SMOKE else max(0, 3 - s['n']) if why.startswith('round-1') else 2
        seeds = fresh_seeds(set(s['seeds']), pool, need)
        log.append({'name': s['name'], 'group': s['group'], 'setup_key': s['setup_key'], 'why': why,
                    'y_drv_before': s['y_drv'], 'seeds_before': s['seeds'], 'new_seeds': seeds})
        for sd in seeds:
            specs.append(make_spec(f'R{k}', f"{s['name']}", s['physical'], sd, True, a2,
                                   {'rule': f'confirmation ({why}, B16)', 'round': k, 'of_group': s['group']}))
    write_round_list(k, 'w2', specs, {'round': k, 'wave': 2, 'picks': log})


def run_list(k, wave):
    require_open_round(k)
    cmd = [PY, str(REPO / 'scripts/a2_pilot.py'), 'run', '--root', str(ROOT), '--list',
           str(ROOT / 'lists' / f'r{k}_{wave}.json'), '--procs', '8', '--procs-max', '8']
    if SMOKE:
        cmd.append('--smoke')
    print(f'{now()} run round {k} {wave}', flush=True)
    with open(ROOT / f'run_r{k}_{wave}.log', 'a') as log:
        rc = subprocess.run(cmd, env=ENV, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT).returncode
    print(f'{now()} round {k} {wave} done rc {rc}', flush=True)
    if rc:
        raise SystemExit(rc)


def confirmed(stable, n_min=3):
    """Setups with >= n_min seeds, every seed reliable (0b.7) -> confirmed mean y_drv."""
    return [s for s in stable if s['n'] >= n_min and s['all_reliable']]


def cmd_close(args):
    from rlsetup.a2 import dataset
    k = args.round
    require_round(k)
    require_round(args.last)
    wave1 = require_completed_wave(k, 'w1')
    w2 = require_completed_wave(k, 'w2')
    dr, qr, summ = load_data(k)
    stable = dataset.setup_table(dr)
    by = {s['setup_key']: s for s in stable}
    sig_s = summ['sigma_drv_s']
    C_s = summ['control_sto_s']
    thr_s = 2. * sig_s * np.sqrt(2. / 3.)
    st = state_of(k)
    inc = st['incumbent']
    inc_row = by[inc['setup_key']] if inc else next(s for s in stable if s['is_r5'])
    cand_keys = {p['setup_key'] for p in w2['picks']}
    conf = [s for s in confirmed(stable) if s['setup_key'] in cand_keys]
    best = min(conf, key=lambda s: s['y_drv']) if conf else None
    gain_s = (inc_row['y_drv'] - best['y_drv']) * C_s / 100. if best else math.nan
    improved = bool(best is not None and gain_s > thr_s)
    # forward critic check (B9 / B17 as decided in spec 0c.8): the critic used for round k (trained on rounds < k),
    # judged on the setups new in round k (per-setup means); the all-rows number is logged only
    tc, meta = load_critic(k)
    check_wave_critic(k, wave1, meta)
    fwd = dataset.forward_check(dr, k, acquisition_score(tc, meta).np)
    fwd['score_kind'] = meta['actor_score']
    if meta['actor_score'] != 'mlp':
        fwd['raw_mlp'] = dataset.forward_check(dr, k, lambda P: tc.predict_np(P, 0)[1])
    fwd['spearman'] = fwd['new_setups']['spearman']
    fwd['rule'] = 'spec 0c.8: new setups of the round only'
    actor = read_json(rdir(k) / 'actor.json')
    claims = []
    for sp in wave1['jobs']:
        if sp['name'] == 'r5_ft':
            continue
        from rlsetup.a2.labels import setup_key
        s = by.get(setup_key(sp['physical']))
        row = next((r for r in dr if r['job'] == sp['job_id']), None)
        claims.append({'name': sp['name'], 'claim_y_drv': sp['source'].get('claim_y_drv'),
                       'twin_gap': sp['source'].get('twin_gap'), 'projection_active': sp['source'].get('projection_active'),
                       'd_anchor': sp['source'].get('d_anchor'), 'anchor': sp['source'].get('anchor'),
                       'radius': sp['source'].get('radius'),
                       'measured_y_drv': row['y_drv'] if row else None, 'reliable': row['reliable'] if row else None,
                       'clean_rate': row['clean_rate'] if row else None, 'attempts': row['attempts'] if row else None,
                       'g_det': row['g_det'] if row else None, 'y_qss': row['y_qss'] if row else None,
                       'confirmed_y_drv': s['y_drv'] if s and s['n'] >= 3 else None})
    stop_fwd = not forward_passed(fwd['spearman'])
    from rlsetup.a2.actor2 import next_radius
    r_next = next_radius(st['r'], improved)
    new_inc = ({'setup_key': best['setup_key'], 'name': best['name'], 'p': best['p']} if improved else inc)
    top3 = sorted(conf, key=lambda s: s['y_drv'])[:3] or sorted(
        [s for s in stable if k in s['rounds'] and s['n_reliable'] > 0 and not s['is_r5']], key=lambda s: s['y_drv'])[:3]
    cont = improved and not stop_fwd and k < args.last
    summary = {'round': k, 'labels': summ, 'sigma_drv_s': sig_s, 'threshold_s': thr_s,
               'incumbent_before': {'name': inc_row['name'], 'y_drv': inc_row['y_drv'], 'n': inc_row['n']},
               'confirmed_this_round': [{kk: s[kk] for kk in ('name', 'group', 'y_drv', 'mean7_s', 'n', 'seeds',
                                                           'clean_rate', 'y_qss', 'g_det')} for s in conf],
               'best_confirmed': ({kk: best[kk] for kk in ('name', 'group', 'y_drv', 'mean7_s', 'n', 'clean_rate')}
                                  if best else None),
               'gain_vs_incumbent_s': gain_s, 'improved': improved, 'forward_cv': fwd, 'stop_forward_cv': stop_fwd,
               'continue': cont, 'claims': claims, 'actor_info': {kk: v for kk, v in actor['info'].items()
                                                                  if kk != 'candidates'},
               'next_state': {'r': r_next, 'incumbent': new_inc},
               'top3_for_qss': [{'name': s['name'], 'p': s['p']} for s in top3], 'created': now()}
    write_json(rdir(k) / 'summary.json', summary)
    print(f"{now()} close round {k}: best confirmed {summary['best_confirmed']}, gain {gain_s:.3f} s vs threshold "
          f"{thr_s:.3f} s, forward rho {fwd.get('spearman')}, continue {cont}", flush=True)
    return summary


def cmd_loop(args):
    k = args.round
    require_open_round(k)
    require_round(args.last)
    if k > args.last:
        raise SystemExit(f'First round {k} is after last round {args.last}')
    while True:
        if not SMOKE:
            args.round = k
            cmd_qss_list(args)
            cmd_qss_run(args)
        args.round = k
        cmd_critic(args)
        cmd_propose(args)
        run_list(k, 'w1')
        cmd_wave2(args)
        run_list(k, 'w2')
        if SMOKE:
            print('smoke loop done')
            return
        s = cmd_close(args)
        if not s['continue']:
            print(f'{now()} stop after round {k}', flush=True)
            return
        k += 1


# --- tables for the write-up ------------------------------------------------------------------------------------------
def format_metric(value, digits):
    return 'n/a' if value is None or not math.isfinite(value) else f'{value:.{digits}f}'


def cmd_report(args):
    """Markdown tables of every closed (or running) round -> stdout."""
    from rlsetup.a2 import dataset, setup_map
    from rlsetup.a2.labels import setup_key
    dr, qr, summ = load_data(args.upto)
    C_s = summ['control_sto_s'] / 100.
    stable = {s['setup_key']: s for s in dataset.setup_table(dr)}
    _, _, base = base_env()
    x5 = setup_map.physical_of(base)
    names = setup_map.knob_order()
    print(f"labels: control {summ['control_sto_s']:.3f} s over {summ['control_seeds_sto']} seeds, sigma_drv "
          f"{summ['sigma_drv_s']:.3f} s ({summ['sigma_drv_dof']} dof), QSS rows {summ['qss_rows']}\n")
    for k in range(2, args.upto + 1):
        cv = read_json(rdir(k) / 'critic_cv.json')
        if cv:
            print(f'## round {k} critic CV (rows: {cv["n_qss_rows"]} QSS, {cv["n_drv_rows"]} driven, '
                  f'{cv["n_drv_setups"]} driven setups)\n')
            print('| arm | drv R2 | drv Spearman [95% CI] | drv RMSE s | QSS R2 (all / actor region) |\n|---|---|---|---|---|')
            for a, v in cv['arms'].items():
                d = v['drv']
                qq = (f"{format_metric(v['qss']['r2'], 3)} / {format_metric(v['qss_actor_region']['r2'], 3)}"
                      if 'qss' in v else '')
                low, high = (format_metric(x, 2) for x in d['spearman_ci'])
                print(f"| {a} | {format_metric(d['r2'], 2)} | {format_metric(d['spearman'], 2)} [{low}, {high}] "
                      f"| {format_metric(d['rmse_s'], 2)} | {qq} |")
        lst = ROOT / 'lists' / f'r{k}_w1.json'
        if not lst.exists():
            continue
        print(f'\n## round {k} wave 1\n')
        print('| job | seed | claim % | measured % | measured s | clean | attempts | det % | QSS % | from | d | proj |\n'
              '|---|---|---|---|---|---|---|---|---|---|---|---|')
        rows = {r['job']: r for r in dr}
        for sp in read_json(lst)['jobs']:
            r = rows.get(sp['job_id'])
            src = sp['source']
            cl = src.get('claim_y_drv')
            if r is None:
                print(f"| {sp['name']} | {sp['seed']} | pending |")
                continue
            print(f"| {sp['name']} | {sp['seed']} | {'' if cl is None else f'{cl:+.2f}'} | "
                  f"{r['y_drv']:+.2f} | {r['y_drv'] * C_s:+.2f} | {r['clean_rate']:.2f} | {r['attempts']} | "
                  f"{r['g_det']:+.2f} | {r['y_qss']:+.2f} | {src.get('anchor', src.get('rule', ''))[:28]} | "
                  f"{src.get('d_anchor', src.get('radius', math.nan)):.2f} | {src.get('projection_active', '')} |")
        w2 = ROOT / 'lists' / f'r{k}_w2.json'
        if w2.exists():
            print(f'\n## round {k} confirmations\n')
            print('| setup | why | seeds | mean y_drv % | s | clean rate | all reliable |\n|---|---|---|---|---|---|---|')
            for pk in read_json(w2)['picks']:
                st = stable[pk['setup_key']]
                print(f"| {st['group']} {st['name']} | {pk['why']} | {st['seeds']} | {st['y_drv']:+.2f} | "
                      f"{st['y_drv'] * C_s:+.2f} | {st['clean_rate']:.2f} | {st['all_reliable']} |")
        sm = read_json(rdir(k) / 'summary.json')
        if sm:
            print(f"\nclose: best confirmed {sm['best_confirmed']}, gain {format_metric(sm['gain_vs_incumbent_s'], 3)} s, "
                  f"threshold {format_metric(sm['threshold_s'], 3)} s, forward {sm['forward_cv']}, continue {sm['continue']}")
            best = sm['best_confirmed']
            if best:
                st = next(s for s in stable.values() if s['name'] == best['name'] and s['group'] == best['group'])
                x = np.asarray(st['physical'])
                mv = [(n, x5[i], x[i]) for i, n in enumerate(names) if abs(x[i] - x5[i]) > 1e-9 * max(1, abs(x5[i]))]
                print('knobs vs R5: ' + ', '.join(f'{n} {a:.4g} -> {b:.4g}' for n, a, b in mv))
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--dirs', nargs='*')
    ap.add_argument('--round', type=int, default=2)
    ap.add_argument('--upto', type=int, default=1)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--last', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    global ROOT, SMOKE
    if args.smoke:
        ROOT, SMOKE = R2 / 'smoke', True
    {'b18': cmd_b18, 'rescore': cmd_rescore, 'rescore-worker': cmd_rescore_worker, 'qss-list': cmd_qss_list,
     'qss-worker': cmd_qss_worker, 'qss-run': cmd_qss_run, 'data': cmd_data, 'critic': cmd_critic,
     'propose': cmd_propose, 'wave2': cmd_wave2, 'close': cmd_close, 'loop': cmd_loop,
     'report': cmd_report}[args.cmd](args)


if __name__ == '__main__':
    main()
