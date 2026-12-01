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
    check                      read-only pre-flight of a launch / resume on this machine (environment, ocd_first_lap,
                               protocol against the stored one, saved states, job ids of the batch in flight, finished
                               and unfinished jobs); starts no job, writes nothing (--confirm for A3-confirm)
    prepare [--procs-max 8]    before S4, no driven job: the A3 QSS batch (built by rule, hashed, QSS laps on a
                               process pool), the zero-driven guesses Z_RL and Z_QSS, and the S4a arm; written once to
                               runs/a2_pilot/a3_s4_prep and verified afterwards. `run` with 'rl' needs it and hashes
                               it (with the §7 bars and rules) into <root>/protocol.json at the first launch.
Methods: rl (spec §6), cmaes, turbo, local (driven, B = 48) and qsscma (QSS search, 16 driven incl. batch 1);
A3-fix (spec "A3-fix"): rlfix (RL agent with the A3-fix changes, actor slots) and rlfix_noactor (the same, actor slots
replaced by diverse far points) = rl.variant_config presets of the one agent. They are driven like rl (prepare outputs
needed); the incumbent re-drive is a forced slot of batches 3 and 5 (search.assemble_batch `forced`).
Root: runs/a2_pilot/a3_s4 (smoke: runs/a2_pilot/a3_s3_smoke). State: <root>/state/<method>_r<r>/, round job lists:
<root>/lists/round_b<b>.json, jobs: <root>/jobs/.
Extra options: --clone-from ROOT copies the finished job directories of ROOT (same setup, seed and job id: bit-identical
results) into this root before a round instead of driving them again (the shared batch 1 of an A3-fix root);
--smoke-batches N sets the smoke budget to N batches (default 2).
--confirm (spec "A3-confirm", pre-registered): methods rlfix, rlfix_noactor, turbo on the NEW repeats 5-9 (the defaults;
anything else is refused), root runs/a2_pilot/a3_confirm (smoke: a3_confirm_smoke, repeat 5). Before any job: the
protocol must equal the frozen a3_fix and a3_s4b protocols in every field except stage, spec, methods and repeats
(budget too in smoke), and no new fine-tune seed may be within ENV_SPAN of a seed in any other job directory on
disk. Repeat r uses seeds 1000 + 100 r + j, optimiser seed r + 1, ensemble seeds 10 r + m, as before: nothing is shared
with repeats 0-4 and nothing is cloned (--clone-from is refused); the methods of one repeat share only their identical
batch-1 jobs (same setup and seed = one job id).
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a3 import s1, search, baselines, curves, rl, qss3, ensemble     # noqa: E402
from rlsetup.runs import read_json, write_json, replace_file   # noqa: E402
import a2_pilot                      # noqa: E402

K_STAR = 10_000                      # Ibrahim, 25 Nov 2026 (spec §0b (4))
GROUP, TAG = 'a3s3', 'a3-s3'
ROOT = s1.C.OUT_ROOT.resolve() / 'a3_s4'
SMOKE_ROOT = s1.C.OUT_ROOT.resolve() / 'a3_s3_smoke'
OUT = s1.C.OUT_ROOT.resolve()
FIX_ROOT, S4B_ROOT = OUT / 'a3_fix', OUT / 'a3_s4b'                 # the frozen protocols of A3-confirm
CONFIRM_ROOT, CONFIRM_SMOKE_ROOT = OUT / 'a3_confirm', OUT / 'a3_confirm_smoke'
CONFIRM_OWN = ('a3_confirm',)       # roots (name prefix) the A3-confirm seed check does not count as "used by others"
CONFIRM_SKIP = ('stage', 'spec', 'methods', 'repeats', 'confirm')    # protocol fields A3-confirm may differ in
S4B_SKIP = ('s4.rl_config',)        # the a3_s4b RLConfig predates the A3-fix fields (their defaults = its behaviour); a3_fix has it
PREP = s1.C.OUT_ROOT.resolve() / 'a3_s4_prep'
S1_ANALYSIS = s1.ROOT / 'analysis/s1_analysis.json'
S4A_RESULT = s1.C.OUT_ROOT.resolve() / 'a3_s4a/s4a_result.json'
A2_ROUND1 = s1.C.OUT_ROOT.resolve() / 'lists/round1_c234.json'
A1_SPEC_SOURCE = s1.FINALIZE / 'local_actor/screen.json'       # the A1 delivery (seed 0) used by the A2 local actor
A1_ANCHOR = 'a1_median_seed0'                                   # the A1 Barcelona proposal used in A2 (S1 D-2 name)
ALL_METHODS = rl.RL_METHODS + baselines.METHODS
RUNTIME = None                       # rl.Runtime of this process (bound to RL agents after unpickling)
RL_PREP = None                       # the prepare outputs (QSS rows, arm) when 'rl' runs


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
            'batch1': [{'name': b['name'], 'physical': b['physical']} for b in batch1],
            **({'s4': s4_protocol(args)} if set(rl.RL_METHODS) & set(args.methods) else {})}


def variants_of(p):
    return (p.get('s4') or {}).get('rl_variants') or {}


def protocol_diff(new, ref, skip=CONFIRM_SKIP, require_variants=False):
    """Fields (dotted names) in which protocol `new` differs from `ref`, ignoring `skip` (also 's4.<field>'). 's4' is
    compared without its 'rl_variants' (the A3-fix RLConfigs), which are compared per method present in `new`;
    require_variants: such a method must also exist in `ref`. Both are compared as stored (a JSON round trip: tuples
    are lists). Absolute checkout paths are compared as '<REPO>/<rest>' (rlsetup.a2.paths.normalize): the same frozen
    protocol on another machine differs only there; a changed value or file hash is still a difference."""
    from rlsetup.a2.paths import normalize
    new, ref = normalize(json.loads(json.dumps(new))), normalize(json.loads(json.dumps(ref)))
    out = []
    for k in sorted(set(new) | set(ref)):
        if k in skip:
            continue
        if k == 's4':
            a, b = dict(new.get(k) or {}), dict(ref.get(k) or {})
            a.pop('rl_variants', None), b.pop('rl_variants', None)
            out += [f's4.{x}' for x in sorted(set(a) | set(b)) if a.get(x) != b.get(x) and f's4.{x}' not in skip]
            va, vb = variants_of(new), variants_of(ref)
            out += [f's4.rl_variants.{m}' for m in sorted(va) if (m in vb or require_variants) and va[m] != vb.get(m)]
        elif new.get(k) != ref.get(k):
            out.append(k)
    return out


def confirm_guard(p, smoke=False):
    """A3-confirm: the protocol `p` of this launch must equal the frozen A3-fix (RLConfigs, ensemble, prepare outputs,
    everything) and A3-S4b (TuRBO, driver, label rule, K*, batch 1, ...) protocols outside CONFIRM_SKIP. Returns the
    manifest hashes it was checked against (written into the protocol); SystemExit with the differing fields otherwise."""
    skip = CONFIRM_SKIP + (('budget',) if smoke else ())
    found, bad = {}, []
    for name, root in (('a3_fix', FIX_ROOT), ('a3_s4b', S4B_ROOT)):
        m = read_json(root / 'protocol.json')
        if m is None:
            raise SystemExit(f'A3-confirm: {root / "protocol.json"} missing')
        if s1.manifest_sha256(m['jobs'], m['protocol']) != m['manifest_sha256']:
            raise SystemExit(f'A3-confirm: {root / "protocol.json"} does not match its own hash')
        found[name] = m['manifest_sha256']
        bad += [f'{name}: {k}' for k in protocol_diff(p, m['protocol'], skip + (S4B_SKIP if name == 'a3_s4b' else ()),
                                                      require_variants=name == 'a3_fix')]
    if bad:
        raise SystemExit('A3-confirm: protocol differs from the frozen A3-fix / S4b protocols in ' + ', '.join(bad))
    return found


def confirm_seed_check(args):
    """A3-confirm: every fine-tune seed of this launch is at least ENV_SPAN away from every seed of a job directory of
    any other root (and not an S5 seed); SystemExit with the clashes otherwise. Returns the number of seeds checked."""
    new = [search.eval_seed(r, j) for r in args.repeats for j in range(search.B)]
    used = search.used_job_seeds(OUT, skip_prefixes=CONFIRM_OWN)
    clash = search.seed_clashes(new, set(used) | set(search.S5_SEEDS) | set(search.CONFIRM_S5_SEEDS))
    if clash:
        raise SystemExit(f'A3-confirm: fine-tune seeds clash with used ones: {clash[:6]}')
    return len(new)


def s4_protocol(args=None):
    """What the S4 manifest freezes beyond the S3 protocol (spec §6-§7): bars, rules, seeds, the prepare outputs; with
    an A3-fix method in `args.methods` also its full RLConfig under 'rl_variants'."""
    from dataclasses import asdict
    from rlsetup.provenance import sha256_file
    prep = read_json(PREP / 'prep.json')
    variants = {m: asdict(rl.variant_config(m, rl_config())) for m in rl.RL_METHODS[1:]
                if args is not None and m in args.methods}
    return {**({'rl_variants': variants} if variants else {}),
            'bar_s': curves.BAR_S, 'delta_s': curves.DELTA_S, 'claim_min_repeats': curves.CLAIM_MIN_REPEATS,
            'reach_rule': curves.__doc__, 'curve_seeds': list(curves.CURVE_SEEDS),
            'final_seeds': list(curves.FINAL_SEEDS), 'g_driven': list(curves.G_DRIVEN),
            'g_qsscma': list(curves.G_QSSCMA), 'rl_config': asdict(rl_config()), 'ensemble': asdict(ensemble.EnsembleConfig()),
            'prep': prep, 'prep_sha256': sha256_file(PREP / 'prep.json')}


def rl_config():
    from dataclasses import replace
    return replace(rl.RLConfig(), arm=read_json(PREP / 'prep.json')['s4a']['arm'])


def budget_of(args, method):
    if method == 'qsscma':
        return search.QSSCMA_B
    return (getattr(args, 'smoke_batches', 2) * search.BATCH) if args.smoke else search.B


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
        replace_file(tmp, self.dir / f'method_b{b}_{phase}.pkl')

    def load_method(self, b, phase):
        self.method = pickle.loads((self.dir / f'method_b{b}_{phase}.pkl').read_bytes())
        if hasattr(self.method, 'bind'):
            self.method.bind(RUNTIME)


def new_method(name, r, x0, sigma_seed, cma_module=None):
    if name in rl.RL_METHODS:
        return rl.RLAgent(r, sigma_seed, RL_PREP['qss_rows'], rl.variant_config(name, RL_PREP['config']),
                          RL_PREP.get('ens_cfg', ensemble.EnsembleConfig())).bind(RUNTIME)
    return baselines.make_method(name, r, x0, sigma_seed, cma_module=cma_module)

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
            run.method = new_method(st.method, r, h['p'], sigma_seed, cma_module=cma_module)
        else:
            run.load_method(b - 1, 'told')
        run.method.begin_batch(b, st.evals, h['p'])
        forced = run.method.forced() if hasattr(run.method, 'forced') else []
        acc, log = search.assemble_batch(run.method.propose, st.evaluated_p(), h['p'], env.feasible, forced=forced,
                                         dup_tol=getattr(run.method, 'dup_tol', search.DUP_TOL))
        props = [{**a, 'physical': a.get('physical') or physical_of_p(a['p']),
                  'source': 'redrive' if a.get('redrive') else st.method} for a in acc]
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
                         'source': x.get('source'), 'qss_s': (results.get(x['job_id']) or {}).get('qss_lap_s')})
    if 2 <= b <= 5 and st.method != 'qsscma':
        run.method.observe(b, props, labels)
        run.save_method(b, 'told')
    if (b == search.CONFIRM_BATCH or (st.method == 'qsscma' and b == 2)):
        keys = {setup_key(x['physical']) for x in props}
        fp = search.final_pick(st.evals, keys)
        st.info['final_pick'] = fp and {k: fp[k] for k in ('key', 'p', 'physical', 'mean_s', 'labels')}
        if st.method in rl.RL_METHODS and fp:          # production output: one actor forward pass at the end
            run.load_method(search.CONFIRM_BATCH - 1, 'told')
            prod = run.method.finish(st.evals, fp['key'])
            st.info['production'] = prod and dict(prod, physical=physical_of_p(prod['p']))
            run.save_method(b, 'told')
    if b * search.BATCH >= st.budget:
        unused = [j for v in st.batches.values() for j in v.get('unused', [])]
        search.check_budget(st.evals, st.repeat, st.budget, unused)
    st.batches[str(b)]['done'] = True
    run.save()


# --- commands -----------------------------------------------------------------------------------------------------------
def root_of(args):
    if args.root:
        return Path(args.root)
    if getattr(args, 'confirm', False):
        return CONFIRM_SMOKE_ROOT if args.smoke else CONFIRM_ROOT
    return SMOKE_ROOT if args.smoke else ROOT


def resolve_args(args):
    """Fill the defaults of --methods / --repeats; --confirm restricts them to the pre-registered ones (spec A3-confirm)."""
    confirm = getattr(args, 'confirm', False)
    if args.methods is None:
        args.methods = list(search.CONFIRM_METHODS if confirm else ALL_METHODS)
    if args.repeats is None:
        args.repeats = list(search.CONFIRM_REPEATS if confirm else range(search.N_REPEATS))
    if confirm:
        bad = [m for m in args.methods if m not in search.CONFIRM_METHODS] + \
              [r for r in args.repeats if r not in search.CONFIRM_REPEATS]
        if bad:
            raise SystemExit(f'--confirm allows methods {search.CONFIRM_METHODS} and repeats {search.CONFIRM_REPEATS} only; '
                             f'got {bad}')
    return args


def clone_jobs(root, src, specs):
    """Copy the finished job directories (same name = same group, setup, seed and job id) of root `src` that this root
    lacks. A job is bit-identical wherever it runs (A2 A4/B18), so a copy equals a re-run. Returns the number copied."""
    import shutil
    if not src:
        return 0
    n = 0
    for s in specs:
        a, b = a2_pilot.job_dir(Path(src), s), a2_pilot.job_dir(root, s)
        if not a2_pilot.done(root, s) and a2_pilot.done(Path(src), s):
            shutil.copytree(a, b, dirs_exist_ok=True)
            n += 1
    if n:
        print(f'cloned {n} finished jobs from {src}')
    return n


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


def launch_protocol(args, base, prot, batch1):
    """(protocol this launch freezes, number of fine-tune seeds checked or None). A3-confirm (--confirm): the protocol is
    guarded against the frozen a3_fix / a3_s4b protocols and the seeds against the disk (SystemExit on any difference),
    then given its stage / spec / confirm block."""
    p = protocol(args, base, prot, batch1)
    if not getattr(args, 'confirm', False):
        return p, None
    guard = confirm_guard(p, args.smoke)
    n_seeds = confirm_seed_check(args)
    p = {**p, 'stage': 'A3-confirm' + (' smoke' if args.smoke else ''),
         'spec': 'docs/specs/A3_single_track_final.md "A3-confirm"',
         'confirm': {'frozen_against_manifest_sha256': guard, 'new_repeats': list(search.CONFIRM_REPEATS),
                     'old_repeats': list(range(search.N_REPEATS)), 'env_span': search.ENV_SPAN,
                     'reserved_confirm_s5_seeds': list(search.CONFIRM_S5_SEEDS), 'skipped_fields': list(CONFIRM_SKIP)}}
    return p, n_seeds


def cmd_run(args):
    root = root_of(args)
    confirm = getattr(args, 'confirm', False)
    if args.smoke:
        args.repeats = [search.CONFIRM_REPEATS[0] if confirm else 0]
    if confirm and getattr(args, 'clone_from', None):
        raise SystemExit('--confirm: every job is a new (setup, seed) pair, nothing to clone')
    if {'cmaes', 'qsscma'} & set(args.methods):
        baselines.load_cma()                                   # fail before any job if pycma is missing / not 4.6.0
    sources, base, prot = s1.load_sources()
    env = Env(base, root / 'cache')
    batch1, _ = shared_batch1(env)
    p, n_seeds = launch_protocol(args, base, prot, batch1)
    if confirm:
        print(f'A3-confirm: protocol equals a3_fix / a3_s4b; {n_seeds} fine-tune seeds clear of every other root')
    m = s1.freeze_manifest(root / 'protocol.json', [], p, provenance_fn=a2_pilot.provenance, now=a2_pilot.now())
    sig = p['sigma_seed_s']
    runs = [Run(root, mth, r, budget_of(args, mth)) for r in args.repeats for mth in args.methods]
    uses_rl = bool(set(rl.RL_METHODS) & set(args.methods))
    qss_fn, pool = (qss_runner(base, root / 'cache', args.procs_max) if uses_rl or 'qsscma' in args.methods
                    else (None, None))
    if uses_rl:
        bind_rl(env, qss_fn)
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
            clone_jobs(root, getattr(args, 'clone_from', None), list(by_id.values()))
            results = run_jobs(root, list(by_id.values()), b, m['manifest_sha256'], args)
            for run, _ in active:
                tell_batch(run, b, results)
    finally:
        if pool is not None:
            pool.shutdown()
    cmd_status(args)


def bind_rl(env, qss_fn):
    """Load the prepare outputs and build this process's rl.Runtime."""
    global RUNTIME, RL_PREP
    prep = read_json(PREP / 'prep.json')
    if prep is None:
        raise SystemExit(f'{PREP / "prep.json"} missing: run `a3_search.py prepare` first')
    pts = read_json(PREP / 'qss_points.json')
    if qss3.batch_hash(pts['points']) != prep['qss_batch_hash']:
        raise SystemExit('A3 QSS batch does not match prep.json')
    RL_PREP = {'qss_rows': qss3.rows(pts['points'], prep['qss_ref_s']), 'config': rl_config()}
    RUNTIME = runtime_of(env, qss_fn, prep['qss_ref_s'], prep['control_s'])


def runtime_of(env, qss_fn, qss_ref_s, control_s):
    from rlsetup.a2 import critic_link
    spec = read_json(A1_SPEC_SOURCE)['actor']
    return rl.Runtime(env.feasible, qss_fn, lambda P: critic_link.query(np.atleast_2d(np.asarray(P, float)))[0],
                      rl.load_a1(spec), qss_ref_s, control_s)


def cmd_prepare(args):
    """A3 QSS batch, Z_RL, Z_QSS, S4a arm -> PREP (each written once, then verified)."""
    from rlsetup.a2 import critic_link
    from rlsetup.provenance import sha256_file
    if read_json(S4A_RESULT) is None:
        raise SystemExit(f'{S4A_RESULT} missing: run scripts/a3_s4a.py first')
    PREP.mkdir(parents=True, exist_ok=True)
    sources, base, _ = s1.load_sources()
    env = Env(base, PREP / 'cache')
    batch1, _ = shared_batch1(env)
    native_p = p_of_physical(s1_native(sources))
    qss_fn, pool = qss_runner(base, PREP / 'cache', args.procs_max)
    try:
        qref = qss_fn([native_p])[0]
        pf = PREP / 'qss_points.json'
        if not pf.exists():
            pts, rej, counts = qss3.build(env.ctx.r5_setup, env.a2.snap_rel_tol,
                                          [('native', native_p)] + [(b['name'], b['p']) for b in batch1], s1.C.A1_PROPOSALS)
            laps = qss_fn([x['p'] for x in pts])
            q1, _ = critic_link.query(np.array([x['p'] for x in pts]))
            pts = [dict(x, qss_s=lap, q1=float(q)) for x, lap, q in zip(pts, laps, q1)]
            write_json(pf, {'points': pts, 'hash': qss3.batch_hash(pts), 'counts': counts, 'n_rejected': len(rej),
                            'rules': qss3.__doc__, 'seed': qss3.SEED, 'created_utc': a2_pilot.now()})
        pts = read_json(pf)
        rows = qss3.rows(pts['points'], qref)
        print(f"A3 QSS batch: {len(pts['points'])} points, {len(rows)} QSS rows, hash {pts['hash'][:16]}", pts['counts'])
        g = read_json(S1_ANALYSIS)['d3_by_step'][str(K_STAR)]
        anchor = p_of_physical(s1.setups_by_name(sources)[A1_ANCHOR])
        rt = runtime_of(env, qss_fn, qref, g['mean_s'])
        zf = PREP / 'z_rl.json'
        if not zf.exists():
            z = rl.zero_guess(rows, anchor, rt, rl_config_default())
            write_json(zf, dict(z, physical=physical_of_p(z['p']), anchor=A1_ANCHOR, anchor_p=anchor))
        zq = PREP / 'z_qss.json'
        if not zq.exists():
            m = baselines.QSSCMA(anchor, search.optimiser_seed(0))
            m.run(qss_fn)
            best = m.top_distinct(n=1)[0]
            write_json(zq, {'p': best['p'], 'physical': physical_of_p(best['p']), 'qss_s': best['qss_s'],
                            'gen': best['gen'], 'n_qss': len(m.archive), 'anchor': A1_ANCHOR, 'anchor_p': anchor,
                            'seed': search.optimiser_seed(0), 'sigma': float(m.es.sigma)})
    finally:
        pool.shutdown()
    s4 = read_json(S4A_RESULT)
    prep = {'qss_batch_hash': pts['hash'], 'qss_points_sha256': sha256_file(PREP / 'qss_points.json'),
            'n_qss_rows': len(rows), 'qss_ref_s': qref, 'control_s': g['mean_s'],
            'z_rl': read_json(PREP / 'z_rl.json')['p'], 'z_rl_sha256': sha256_file(PREP / 'z_rl.json'),
            'z_qss': read_json(PREP / 'z_qss.json')['p'], 'z_qss_sha256': sha256_file(PREP / 'z_qss.json'),
            'a1_anchor': A1_ANCHOR, 'a1_spec': read_json(A1_SPEC_SOURCE)['actor'],
            's4a': {'arm': s4['decision']['arm'], 'sha256': sha256_file(S4A_RESULT), 'path': str(S4A_RESULT)}}
    old = read_json(PREP / 'prep.json')
    if old is not None and old != prep:
        raise SystemExit(f'{PREP / "prep.json"} exists with other content; not overwritten')
    write_json(PREP / 'prep.json', prep)
    print('Z_RL claim', read_json(PREP / 'z_rl.json')['claim_y_mean'], '% ; Z_QSS QSS',
          read_json(PREP / 'z_qss.json')['qss_s'], 's ; arm', prep['s4a']['arm'], '->', PREP / 'prep.json')


def rl_config_default():
    from dataclasses import replace
    return replace(rl.RLConfig(), arm=read_json(S4A_RESULT)['decision']['arm'])


def s1_native(sources):
    import a3_s1
    return a3_s1.native_physical(s1.pinned_driver(json.loads(s1.PROTOCOL_JSON.read_text())))


def cmd_plan(args):
    _, base, _ = s1.load_sources()
    env = Env(base, root_of(args) / 'cache')
    batch1, rejected = shared_batch1(env)
    chk = check_batch1(batch1)
    for b in batch1:
        print(f"  {b['name']} q1 {b['source']['q1']:.4f} rank {b['source']['rank_q1']} "
              f"max |x - A2| {chk[b['name']]}")
    print(f'{len(rejected)} infeasible skipped; reproduces A2 lookup01-08: {all(v == 0. for v in chk.values())}')


def job_inventory(root):
    """({job id: dir name} finished, [dir names] without a valid result.json) of <root>/jobs. A directory whose
    result.json is missing or names another job (a job killed mid-run) is unfinished: `run` drives it again from
    the start, nothing of it is counted."""
    done, partial = {}, []
    for d in sorted((root / 'jobs').glob('*')) if (root / 'jobs').is_dir() else []:
        jid = d.name.rsplit('_', 1)[-1]
        r = read_json(d / 'result.json') if (d / 'result.json').is_file() else None
        if r is not None and r.get('job') == jid:
            done[jid] = d.name
        else:
            partial.append(d.name)
    return done, partial


def cmd_check(args):
    """Read-only pre-flight of a launch or resume on THIS machine (spec "A3-confirm"; for a PC taking over a stopped
    run): environment and ocd_first_lap, the protocol this launch would freeze against the stored <root>/protocol.json,
    every run's saved state, the job ids of the batch in flight rebuilt from it, and which jobs are finished or must
    be driven again. Starts no job and writes nothing under the root (the R5 tables it needs are built in a temporary
    directory). Exit 1 if any line says FAIL."""
    import platform
    import tempfile
    import ocd_lap
    from rlsetup import provenance as prov
    root = root_of(args)
    bad = []

    def line(ok, what, detail=''):
        print(f"[{'OK  ' if ok is True else 'NOTE' if ok is None else 'FAIL'}] {what}" + (f': {detail}' if detail else ''),
              flush=True)
        if ok is False:
            bad.append(what)

    stored = read_json(root / 'protocol.json') or {}
    sprov = stored.get('provenance') or {}
    line(True, 'platform', f'{platform.platform()} {platform.machine()}, python {platform.python_version()}')
    pk, spk = prov.package_versions(), sprov.get('packages') or {}
    line(None, 'packages here / when the manifest was written',
         ', '.join(f"{k} {v}/{spk.get(k)}" for k, v in pk.items()))
    here, want = Path(ocd_lap.__file__).resolve().parents[1], Path(s1.C.OCD_F1_WORKTREE).resolve()
    line(os.path.normcase(str(here)) == os.path.normcase(str(want)), 'jobs import the ocd_lap of this process', f'{here} vs A2_OCD_F1_WORKTREE {want}')
    ocd = prov.git_state(here)
    stored_ocd = (sprov.get('ocd_first_lap') or {}).get('commit')
    line(None if not (stored_ocd and ocd['commit']) else ocd['commit'] == stored_ocd,
         'ocd_first_lap commit', f"{ocd['commit']} here, {stored_ocd} in the stored manifest")
    line(None if ocd['commit'] is None else not ocd['dirty'], 'ocd_first_lap has no uncommitted tracked changes',
         f"dirty {ocd['dirty']}")
    try:
        import ocd_native      # noqa: F401
        line(True, 'ocd_native imports', str(Path(ocd_native.__file__).name))
    except ImportError as e:
        line(False, 'ocd_native imports', str(e))
    line(Path(a2_pilot.PY).exists(), 'interpreter of the job processes', a2_pilot.PY)
    line(prov.git_state(REPO)['commit'] is not None, 'git works here (jobs record the repo state)',
         str(prov.git_state(REPO)['commit']))
    try:
        sources, base, prot = s1.load_sources()
        line(True, 'A2 sources (40 R6b jobs) and the pinned driver files', f"{len(sources)} jobs")
        tmp = tempfile.TemporaryDirectory()                  # the R5 tables are built here, not in the run's cache
        env = Env(base, tmp.name)
        from rlsetup.a2 import tables
        key = tables._key(env.ctx.track, env.ctx.ref, env.ctx.cfg.env, env.ctx.r5_setup)
        line(None, 'R5 QSS tables of this machine are in the run cache' if (root / 'cache' / f'qss_{key}.npz').exists()
             else 'R5 QSS tables of this machine are NOT in the run cache',
             f"cache key {key}, reference line {env.ctx.ref.digest}, track length {float(env.ctx.track.length)!r}; a miss with "
             'the cache of another machine means this machine\'s reference line differs in the last bits, so the '
             'tables of every setup are rebuilt here (slower, same protocol)')
        batch1, _ = shared_batch1(env)
        p, n_seeds = launch_protocol(args, base, prot, batch1)
        line(True, 'frozen-protocol guard and seed check', f'{n_seeds} fine-tune seeds clear of every other root'
             if n_seeds is not None else 'not --confirm')
        status, diff = s1.check_manifest(root / 'protocol.json', [], p)
        line({'absent': None, 'identical': True, 'equivalent': True, 'differs': False}[status],
             f'protocol.json of {root.name}', {'absent': 'not written yet (a launch would write it)',
                                               'identical': 'the same hash as stored',
                                               'equivalent': 'same protocol, differing only by checkout paths',
                                               'differs': 'DIFFERS in ' + ', '.join(diff)}[status])
    except SystemExit as e:
        line(False, 'protocol / sources', str(e))
        raise SystemExit(f'check failed: {bad}')
    sig = p['sigma_seed_s']
    runs = [Run(root, mth, r, budget_of(args, mth)) for r in args.repeats for mth in args.methods]
    if set(rl.RL_METHODS) & set(args.methods):
        bind_rl(env, None)
    done, partial = job_inventory(root)
    line(True, 'finished jobs in the root', f'{len(done)}; unfinished directories to be driven again from scratch: '
         f'{len(partial)}' + (f' ({", ".join(partial[:3])}{" ..." if len(partial) > 3 else ""})' if partial else ''))
    for run in runs:
        b = run.st.next_batch()
        if b is None:
            line(True, f'{run.st.method} r{run.st.repeat}', 'complete')
            continue
        rec = run.st.batches.get(str(b))
        if rec is None or rec.get('proposals') is None:
            line(True, f'{run.st.method} r{run.st.repeat}', f'next batch {b}: proposals not made yet')
            continue
        props = plan_batch(run, b, env, batch1, sig, None)             # stored proposals: loads the method, writes nothing
        ids = [env.spec(x['physical'], x['seed'])['job_id'] for x in props]
        ok = ids == [x['job_id'] for x in props]
        line(ok, f'{run.st.method} r{run.st.repeat}', f"batch {b} in flight: {len(props)} proposals, job ids "
             f"{'reproduced' if ok else 'DIFFER from the stored ones'}; {sum(i in done for i in set(ids))} of "
             f'{len(set(ids))} distinct jobs finished')
    for b in sorted(int(f.stem.split('_b')[-1]) for f in (root / 'lists').glob('round_b*.json')) if (root / 'lists').is_dir() else []:
        lst = read_json(root / 'lists' / f'round_b{b}.json')
        ids = [s['job_id'] for s in lst['jobs']]
        line(None, f'round list b{b}', f"{len(ids)} jobs, {sum(i in done for i in ids)} finished, "
             f"{sum(i not in done for i in ids)} to run")
    tmp.cleanup()
    if bad:
        raise SystemExit(f'check failed: {bad}')
    print('check passed: nothing was written, no job was started')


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
    ap.add_argument('cmd', choices=('plan', 'run', 'status', 'curves', 'prepare', 'check'))
    ap.add_argument('--root')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--smoke-batches', type=int, default=2)
    ap.add_argument('--clone-from')
    ap.add_argument('--confirm', action='store_true', help='A3-confirm: rlfix / rlfix_noactor / turbo on repeats 5-9')
    ap.add_argument('--methods', nargs='*', default=None, choices=ALL_METHODS)
    ap.add_argument('--repeats', nargs='*', type=int, default=None)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--procs-max', type=int, default=8)
    ap.add_argument('--final-extra')
    args = resolve_args(ap.parse_args())
    {'plan': cmd_plan, 'run': cmd_run, 'status': cmd_status, 'curves': cmd_curves,
     'prepare': cmd_prepare, 'check': cmd_check}[args.cmd](args)


if __name__ == '__main__':
    main()
