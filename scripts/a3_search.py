"""A3 S3/S4 search runner (docs/specs/A3_single_track_final.md §5; rlsetup/a3/search.py, baselines.py, curves.py).
Needs the sf70h_f1 car, and pycma 4.6.0 for cmaes / qsscma:

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a3_search.py CMD ...

    plan                       shared batch 1 (top-8 game setups by C3 q1 on the Barcelona layouts, on the R6b native
                               base) and its check against the A2 lookup01-08; no job runs
    run [--smoke] [--methods M ...] [--repeats R ...] [--procs 8] [--procs-max 8]
                               all runs (method x repeat) batch by batch in lockstep on one A2 scheduler: per round
                               every run makes its next batch (state saved), the union of jobs runs (a (setup, seed)
                               job is driven once, whichever run asked for it), then every run is told its labels
                               (state saved). Resumable at any point. A failed job is retried once, then unreliable.
                               --smoke: repeat 0, batches 1-2 only (B = 16) + QSS-CMA with its 8 jobs.
    status                     per run: batches done, H(n), final pick
    curves [--final-extra F]   S5-curve hook: the H(n) re-test list on seeds 900-903 (written, not run); S5-final
                               setups = every run's final pick (+ the physical vectors in JSON file F)
Methods: cmaes, turbo, local (driven, B = 48) and qsscma (QSS search, 16 driven incl. batch 1). The RL agent is S4.
Root: runs/a2_pilot/a3_s3 (smoke: runs/a2_pilot/a3_s3_smoke). State: <root>/state/<method>_r<r>/, round job lists:
<root>/lists/round_b<b>.json, jobs: <root>/jobs/.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a3 import s1, search, baselines, curves     # noqa: E402
from rlsetup.runs import read_json, write_json   # noqa: E402
import a2_pilot                      # noqa: E402

K_STAR = 10_000                      # Ibrahim, 25 Nov 2026 (spec §0b (4))
GROUP, TAG = 'a3s3', 'a3-s3'
ROOT = s1.C.OUT_ROOT.resolve() / 'a3_s3'
SMOKE_ROOT = s1.C.OUT_ROOT.resolve() / 'a3_s3_smoke'
S1_ANALYSIS = s1.ROOT / 'analysis/s1_analysis.json'
A2_ROUND1 = s1.C.OUT_ROOT.resolve() / 'lists/round1_c234.json'


# --- protocol ----------------------------------------------------------------------------------------------------------
def sigma_seed_s():
    """sigma_seed(R6b native) at K* from S1 D-3 (the noise level of TuRBO's GP and success rule, and RL's ball)."""
    g = read_json(S1_ANALYSIS)['d3_by_step'][str(K_STAR)]
    if not g['passes']:
        raise SystemExit('S1 gate failed at K*; no search')
    return float(g['sigma_seed_s'])


def protocol(args, base, prot, batch1):
    return {'stage': 'A3 S3' + (' smoke' if args.smoke else ''), 'spec': 'docs/specs/A3_single_track_final.md §5',
            'driver': s1.pinned_driver(prot), 'label_rule': s1.LABEL_RULE, 'base_config_sha256': s1.sha256_json(base),
            'k_star': K_STAR, 'sigma_seed_s': sigma_seed_s(), 'methods': list(args.methods),
            'repeats': list(args.repeats), 'budget': budget_of(args, 'cmaes'), 'budget_qsscma': search.QSSCMA_B,
            'batch': search.BATCH, 'seed_rule': '1000 + 100 r + j; optimiser seed r + 1',
            'reserved_s5_seeds': list(search.S5_SEEDS), 'dup_tol': search.DUP_TOL, 'step_sigma': search.STEP_SIGMA,
            'cma_version': baselines.CMA_VERSION, 'turbo': baselines.TURBO,
            'qsscma': {'popsize': baselines.QSSCMA_POPSIZE, 'generations': baselines.QSSCMA_GENERATIONS,
                       'top': baselines.QSSCMA_TOP, 'dedupe': baselines.QSSCMA_DEDUPE},
            'batch1': [{'name': b['name'], 'physical': b['physical']} for b in batch1]}


def budget_of(args, method):
    if method == 'qsscma':
        return search.QSSCMA_B
    return 2 * search.BATCH if args.smoke else search.B


# --- OCD side: context, feasibility, batch 1, specs ---------------------------------------------------------------
class Env:
    def __init__(self, base, cache_dir):
        from rlsetup.a2.job import Context
        self.a2 = s1.C.config_from_dict(base)
        self.ctx = Context(self.a2, Path(cache_dir))
        self.cfg = s1.scored_config(base, K_STAR, (K_STAR,))

    def setup_of(self, p):
        from rlsetup.a2 import setup_map
        return setup_map.setup_from_p(np.asarray(p, float), self.ctx.r5_setup, self.a2.snap_rel_tol)

    def feasible(self, p):
        from rlsetup.a2 import setup_map
        if np.any(np.abs(np.asarray(p, float)) > 1. + setup_map.P_BOUND_TOL):
            return False
        s = self.setup_of(p)
        e = self.ctx.cfg.env
        return setup_map.feasibility(setup_map.p_of(s), s, car=e.car, max_brake_torque_Nm=e.max_brake_torque_Nm)['feasible']

    def spec(self, physical, seed):
        from rlsetup.a2.joblist import make_spec
        from rlsetup.a2.labels import setup_key
        return make_spec(GROUP, f'x{setup_key(physical)}', physical, seed, True, self.cfg,
                         {'rule': 'A3 S3 search evaluation (setup, seed)'}, TAG)


def p_of_physical(x):
    from rlsetup.a2.critic_link import knobs
    return knobs().normalise(np.asarray(x, float)).tolist()


def physical_of_p(p):
    from rlsetup.a2.critic_link import knobs
    return knobs().denormalise(np.asarray(p, float)).tolist()


def shared_batch1(env):
    """[{'name', 'physical', 'p', 'source'}]: the A2 C2 rule (joblist.c2) on the R6b native base, first 8."""
    from rlsetup.a2 import joblist
    specs, rejected = joblist.c2(env.ctx.r5_setup, env.cfg, env.a2.snap_rel_tol, n=search.BATCH)
    return [{'name': s['name'], 'physical': s['physical'], 'p': s['p'], 'source': s['source']} for s in specs], rejected


def check_batch1(batch1):
    """Per lookup: max |physical - A2 round-1 physical| (0 = the A2 list is reproduced)."""
    a2 = {s['name']: s['physical'] for s in read_json(A2_ROUND1)['jobs'] if s['group'] == 'C2'}
    return {b['name']: (float(np.max(np.abs(np.asarray(b['physical']) - np.asarray(a2[b['name']]))))
                        if b['name'] in a2 else None) for b in batch1}


# --- QSS for QSS-CMA (parallel over a process pool; one Context per worker) -----------------------------------------
_W = {}


def _qss_init(base, cache_dir):
    _W['env'] = Env(base, cache_dir)


def _qss_one(p):
    from rlsetup.a2 import tables
    env = _W['env']
    if not env.feasible(p):
        return None
    return float(tables.compute_qss(env.ctx.track, env.setup_of(p), env.ctx.cfg.env).lap_time_s)


def qss_runner(base, cache_dir, procs):
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(procs, initializer=_qss_init, initargs=(base, str(cache_dir)))

    def f(X):
        return list(pool.map(_qss_one, [np.asarray(x, float) for x in X]))
    return f, pool


# --- one run ----------------------------------------------------------------------------------------------------------
class Run:
    def __init__(self, root, method, repeat, budget):
        self.dir = root / 'state' / f'{method}_r{repeat}'
        self.path = self.dir / 'run.json'
        self.st = (search.RunState.load(self.path) if self.path.exists()
                   else search.RunState(method, repeat, budget))
        if self.st.budget != budget:
            raise SystemExit(f'{self.path}: budget {self.st.budget} != {budget}')
        self.method = None

    def save(self):
        self.st.save(self.path)

    def save_method(self, b, phase):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f'method_b{b}_{phase}.pkl.tmp'
        tmp.write_bytes(pickle.dumps(self.method))
        tmp.replace(self.dir / f'method_b{b}_{phase}.pkl')

    def load_method(self, b, phase):
        self.method = pickle.loads((self.dir / f'method_b{b}_{phase}.pkl').read_bytes())

    def planned(self, b):
        return self.st.batches[str(b)]['proposals']


def plan_batch(run, b, env, batch1, sigma_seed, qss_fn, cma_module=None):
    """Make (or reload) the proposals of batch b of a run; returns [{'j', 'seed', 'p', 'physical', ...}]."""
    st, r = run.st, run.st.repeat
    rec = st.batches.get(str(b))
    if rec is not None and rec.get('proposals') is not None:
        if 2 <= b <= 5 and st.method != 'qsscma':
            run.load_method(b, 'proposed')
        return rec['proposals']
    log, extra = {}, {}
    if b == 1:
        props = [{'p': x['p'], 'physical': x['physical'], 'source': x['name']} for x in batch1]
    elif st.method == 'qsscma':
        h = search.hand_over(st.evals, search.BATCH)
        ck = run.dir / 'method_b2_running.pkl'
        m = (pickle.loads(ck.read_bytes()) if ck.exists()
             else baselines.make_method('qsscma', r, h['p'], sigma_seed, cma_module=cma_module))
        run.method = m
        m.run(qss_fn, checkpoint=lambda mm: run.save_method(2, 'running'))
        top = m.top_distinct(st.evaluated_p())
        props = []
        for i, a in enumerate(top):
            phys = physical_of_p(a['p'])
            props += [{'p': a['p'], 'physical': phys, 'source': f"qss rank {i + 1}", 'qss_s': a['qss_s']}] * 2
        extra = {'n_qss': len(m.archive), 'top': top, 'x0': h['p']}
        run.save_method(b, 'told')
    elif b < search.CONFIRM_BATCH:
        n = (b - 1) * search.BATCH
        h = search.hand_over(st.evals, n)
        if h is None:
            raise SystemExit(f'{st.method} r{r}: no reliable setup after {n} evaluations')
        if b == 2:
            run.method = baselines.make_method(st.method, r, h['p'], sigma_seed, cma_module=cma_module)
        else:
            run.load_method(b - 1, 'told')
        run.method.begin_batch(b, st.evals, h['p'])
        acc, log = search.assemble_batch(run.method.propose, st.evaluated_p(), h['p'], env.feasible)
        props = [{**a, 'physical': physical_of_p(a['p']), 'source': st.method} for a in acc]
        run.save_method(b, 'proposed')
    else:
        n = search.B - search.BATCH
        h = search.hand_over(st.evals, n)
        run.load_method(search.CONFIRM_BATCH - 1, 'told')
        x = run.method.confirmation_extra()
        if x is not None:
            x, info = search.repair(x, h['p'], env.feasible)
            extra['xfavorite'] = {'p': x.tolist(), **info}
        conf = search.confirmation_setups(st.evals, n, None if x is None else x.tolist())
        props = []
        for c in conf:
            phys = c['physical'] if c['physical'] is not None else physical_of_p(c['p'])
            props += [{'p': c['p'], 'physical': phys, 'source': c['source']}] * search.CONFIRM_SEEDS
        extra['confirm'] = [c['source'] for c in conf]
    j0 = (b - 1) * search.BATCH
    out = [{**x, 'j': j0 + i, 'batch': b, 'seed': search.eval_seed(r, j0 + i)} for i, x in enumerate(props)]
    for x in out:
        x['job_id'] = env.spec(x['physical'], x['seed'])['job_id']
    st.batches[str(b)] = {'proposals': out, 'log': log, 'extra': extra, 'done': False,
                          'unused': [j for j in range(j0, j0 + search.BATCH) if j >= j0 + len(out)]}
    run.save()
    return out


def tell_batch(run, b, results):
    """Labels of batch b -> evals; method told (batches 2-5); state saved."""
    from rlsetup.a2.labels import setup_key
    st = run.st
    props = st.batches[str(b)]['proposals']
    labels = []
    for x in props:
        lab, clean = search.label_of(results.get(x['job_id']), K_STAR)
        labels.append(lab)
        st.evals.append({'j': x['j'], 'batch': b, 'seed': x['seed'], 'p': x['p'], 'physical': x['physical'],
                         'key': setup_key(x['physical']), 'job_id': x['job_id'], 'label_s': lab, 'clean': clean,
                         'crashed': results.get(x['job_id']) is None, 'repaired': x.get('repaired', False),
                         'source': x.get('source')})
    if 2 <= b <= 5 and st.method != 'qsscma':
        run.method.observe(b, props, labels)
        run.save_method(b, 'told')
    if (b == search.CONFIRM_BATCH or (st.method == 'qsscma' and b == 2)):
        keys = {setup_key(x['physical']) for x in props}
        fp = search.final_pick(st.evals, keys)
        st.info['final_pick'] = fp and {k: fp[k] for k in ('key', 'p', 'physical', 'mean_s', 'labels')}
    if b * search.BATCH >= st.budget:
        unused = [j for v in st.batches.values() for j in v.get('unused', [])]
        search.check_budget(st.evals, st.repeat, st.budget, unused)
    st.batches[str(b)]['done'] = True
    run.save()


# --- commands -----------------------------------------------------------------------------------------------------------
def root_of(args):
    return Path(args.root) if args.root else (SMOKE_ROOT if args.smoke else ROOT)


def run_jobs(root, specs, b, protocol_sha, args):
    """Run the round's jobs (A2 scheduler); a failed job is retried once. Returns {job_id: result or None}."""
    lists = [root / 'lists' / f'round_b{b}.json']
    s1.freeze_manifest(lists[0], specs, {'protocol_sha256': protocol_sha, 'batch': b},
                       provenance_fn=a2_pilot.provenance, now=a2_pilot.now())
    for attempt in (1, 2):
        try:
            a2_pilot.cmd_run(argparse.Namespace(root=str(root), list=lists, only=None, procs=args.procs,
                                                procs_max=args.procs_max, smoke=False))
            break
        except SystemExit as e:
            print(f'round b{b} attempt {attempt}: {e}')
    out = {}
    for s in specs:
        r = read_json(a2_pilot.job_dir(root, s) / 'result.json')
        out[s['job_id']] = r if r is not None and r.get('job') == s['job_id'] else None
    return out


def cmd_run(args):
    root = root_of(args)
    if args.smoke:
        args.repeats = [0]
    if {'cmaes', 'qsscma'} & set(args.methods):
        baselines.load_cma()                                   # fail before any job if pycma is missing / not 4.6.0
    sources, base, prot = s1.load_sources()
    env = Env(base, root / 'cache')
    batch1, _ = shared_batch1(env)
    p = protocol(args, base, prot, batch1)
    m = s1.freeze_manifest(root / 'protocol.json', [], p, provenance_fn=a2_pilot.provenance, now=a2_pilot.now())
    sig = p['sigma_seed_s']
    runs = [Run(root, mth, r, budget_of(args, mth)) for r in args.repeats for mth in args.methods]
    qss_fn, pool = (qss_runner(base, root / 'cache', args.procs_max) if 'qsscma' in args.methods else (None, None))
    try:
        while True:
            active = [(run, run.st.next_batch()) for run in runs if run.st.next_batch() is not None]
            if not active:
                break
            b = min(bb for _, bb in active)
            active = [(run, bb) for run, bb in active if bb == b]          # lockstep: one batch number per round
            by_id = {}
            for run, _ in active:
                for x in plan_batch(run, b, env, batch1, sig, qss_fn):
                    by_id.setdefault(x['job_id'], env.spec(x['physical'], x['seed']))
            print(f'round b{b}: {len(active)} runs, {len(by_id)} distinct jobs')
            results = run_jobs(root, list(by_id.values()), b, m['manifest_sha256'], args)
            for run, _ in active:
                tell_batch(run, b, results)
    finally:
        if pool is not None:
            pool.shutdown()
    cmd_status(args)


def cmd_plan(args):
    _, base, _ = s1.load_sources()
    env = Env(base, root_of(args) / 'cache')
    batch1, rejected = shared_batch1(env)
    chk = check_batch1(batch1)
    for b in batch1:
        print(f"  {b['name']} q1 {b['source']['q1']:.4f} rank {b['source']['rank_q1']} "
              f"max |x - A2| {chk[b['name']]}")
    print(f'{len(rejected)} infeasible skipped; reproduces A2 lookup01-08: {all(v == 0. for v in chk.values())}')


def cmd_status(args):
    root = root_of(args)
    for path in sorted((root / 'state').glob('*/run.json')):
        st = search.RunState.load(path)
        done = [b for b, v in sorted(st.batches.items()) if v.get('done')]
        n = len(st.evals)
        h = search.hand_over(st.evals, n) if n else None
        fp = st.info.get('final_pick')
        print(f"{st.method:>7} r{st.repeat}: batches done {done}, {n} evals, "
              f"{sum(e['label_s'] is None for e in st.evals)} unreliable, H({n}) "
              f"{h and round(h['mean_s'], 3)} ({h and h['key']}), final {fp and round(fp['mean_s'], 3)}")


def cmd_curves(args):
    from rlsetup.a2.labels import setup_key
    root = root_of(args)
    sts = [search.RunState.load(p) for p in sorted((root / 'state').glob('*/run.json'))]
    cv = {(st.method, st.repeat): curves.handover_curve(st.evals, (st.info.get('final_pick') or {}).get('key'),
                                                        st.method) for st in sts}
    finals = [st.info['final_pick']['p'] for st in sts if st.info.get('final_pick')]
    if args.final_extra:
        finals += [p_of_physical(x) for x in json.loads(Path(args.final_extra).read_text())]
    setups, mapping = curves.retest_setups(cv, finals)
    from rlsetup.a2.joblist import make_spec
    _, base, _ = s1.load_sources()
    for s in setups:
        s['key'] = setup_key(s['physical'])
    specs = curves.retest_specs(setups, s1.scored_config(base, K_STAR, (K_STAR,)), make_spec)
    write_json(root / 'lists/s5_curve_plan.json', {'setups': setups, 'mapping': {f'{m}|{r}|{n}': v for (m, r, n), v
                                                                                in mapping.items()},
                                                    'n_jobs': len(specs), 'seeds': list(curves.CURVE_SEEDS)})
    print(f'{len(setups)} curve setups x {len(curves.CURVE_SEEDS)} seeds = {len(specs)} jobs (plan only) -> '
          f'{root / "lists/s5_curve_plan.json"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('plan', 'run', 'status', 'curves'))
    ap.add_argument('--root')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--methods', nargs='*', default=list(baselines.METHODS), choices=baselines.METHODS)
    ap.add_argument('--repeats', nargs='*', type=int, default=list(range(search.N_REPEATS)))
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--procs-max', type=int, default=8)
    ap.add_argument('--final-extra')
    args = ap.parse_args()
    {'plan': cmd_plan, 'run': cmd_run, 'status': cmd_status, 'curves': cmd_curves}[args.cmd](args)


if __name__ == '__main__':
    main()
