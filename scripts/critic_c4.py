#!/usr/bin/env python
"""C4 training (spec C4 3 with review A5-A7, A9): T0 and T2 (round E; T2 at the C3 sweep's round-E size) on the cleaned
builds, with the C3 job code unchanged (`critic_c3.run_job`: critic 3 twins + Barcelona head, nuisance-only, critic 1
and its ladder / shuffles / comparators on exact rows, T0's critic 2, the placebo), F_cell r0-r2, F_person r0-r2,
F_hash r0, 5 folds; no bootstrap twins (C3-T1.5 is a C3-only comparison). OLD = the C3 runs (same code path:
the sample-weight hooks are bit-identical when unset, tests/test_c4_weights.py).

Builds and session weights: CLEAN_TT unweighted; CLEAN_ALL with per-fold session weights (A5: sigma per session =
pooled pre-K2 within-group spread of the training persons' collapsed rows, w = clip((sigma_TT / sigma_s)^2, [0.1, 1]),
used in the loss, the inner validation and every nuisance ridge, A6); CLEAN_TT_BESTN (A2) and CLEAN_TT_SEED2 (A4)
are T0, F_person only, report-only.
Folds (A7): each build gets its own folds.json from the C3 data hash; the person -> fold map is asserted equal to
OLD's for every salt (stop on mismatch). The decision rule (A9) is written read-only to decision_rule.json before any
job runs. One pool of up to 8 workers runs every (build, trial) job; each worker loads a build once.

Usage: .venv/bin/python scripts/critic_c4.py train --c4-data runs/critic_c4/data/<stamp> [--workers 8] [--smoke]
           [--builds CLEAN_ALL CLEAN_TT ...] [--trials T0 T2] [--resume DIR]
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import argparse
import datetime
import hashlib
import json
import os
import stat
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import critic_c3 as C                                                                 # noqa: E402
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c3_config import C3_TRIALS                                        # noqa: E402
from rlsetup.critic.c4_config import C3_SWEEP, DECISION_RULE, OLD_RUNS                # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                           # noqa: E402

CODE_FILES = C.CODE_FILES + ['scripts/critic_c4.py', 'scripts/critic_c3_sweep.py']
WEIGHTED = {'CLEAN_ALL'}
_W = {}             # per-worker cache: data_dir -> (d, folds, k2_n, k2_ss)


def code_digest() -> str:
    h = hashlib.sha256()
    for f in sorted(set(CODE_FILES)):
        h.update(f.encode())
        h.update((REPO_ROOT / f).read_bytes())
    return h.hexdigest()


def fold_person_map(d, folds) -> dict:
    """{salt r: {person: fold}} of F_person; raises if a person sits in two folds."""
    out = {}
    for r, f in enumerate(folds['F_person']):
        m = {}
        for p, k in zip(d.person, f):
            if m.setdefault(int(p), int(k)) != int(k):
                raise AssertionError(f'person in two folds (salt {r})')
        out[r] = m
    return out


def assert_same_person_folds(maps: dict):
    """A7: for every salt, every person shared by two builds is held out in the same fold."""
    names = list(maps)
    ref = maps[names[0]]
    for nm in names[1:]:
        for r in ref:
            common = set(ref[r]) & set(maps[nm][r])
            bad = [p for p in common if ref[r][p] != maps[nm][r][p]]
            if bad:
                raise AssertionError(f'A7: {len(bad)} persons in different F_person folds ({names[0]} vs {nm}, salt {r})')
    return True


def _init(smoke: bool):
    import torch
    from rlsetup.critic.c3_train import set_barcelona
    from rlsetup.critic.c3_config import BARCELONA_TARGET
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    os.environ['OMP_NUM_THREADS'] = '1'
    set_barcelona(BARCELONA_TARGET)
    _W['smoke'] = smoke


def _load(data_dir: str, folds_path: str):
    if data_dir not in _W:
        from rlsetup.critic.c3data import load_c3data
        from rlsetup.critic.folds import load_folds
        d = load_c3data(data_dir)
        folds, _ = load_folds(folds_path, d.data_hash, d.rows_sha256, d.build_sha256)
        z = np.load(Path(data_dir) / 'dataset.npz')
        k2 = (z['c4_k2_n'], z['c4_k2_ss']) if 'c4_k2_n' in z.files else (None, None)     # OLD (C3 build): unweighted
        _W[data_dir] = (d, folds, *k2)
    return _W[data_dir]


def c4_job(job: dict) -> dict:
    """`critic_c3.run_job` on the job's build, with the fold's session weights for weighted builds."""
    from rlsetup.critic.c2_config import C2bConfig
    d, folds, k2_n, k2_ss = _load(job['data_dir'], job['folds'])
    cfg = C2bConfig()
    if _W['smoke']:
        from dataclasses import replace
        cfg = replace(cfg, pretrain=replace(cfg.pretrain, max_epochs=cfg.pretrain.smoke_epochs,
                                            patience=cfg.pretrain.smoke_patience),
                      finetune=replace(cfg.finetune, max_steps=cfg.finetune.smoke_steps))
    C._G.update(d=d, folds=folds, cfg=cfg, smoke=_W['smoke'])
    from rlsetup.critic.c4_clean import fold_weights
    winfo = None
    if job['weighted']:
        f = folds[job['fs']][job['r']]
        tr = np.flatnonzero(f != job['k'])
        w, sg, ws = fold_weights(d, tr, k2_n, k2_ss)
        d.sample_weight = w
        winfo = {'sigma': sg, 'weights': ws}
    try:
        res = C.run_job(job)
    finally:
        d.sample_weight = None
    doc = json.loads(Path(job['json']).read_text())
    doc['info']['c4'] = {'build': job['build'], 'session_weights': winfo, 'weighted': job['weighted']}
    runs.write_json(job['json'], doc)
    return dict(res, build=job['build'])


def write_rule(out: Path):
    p = out / 'decision_rule.json'
    text = runs.to_json(DECISION_RULE, indent=1)
    if p.exists():
        if json.loads(p.read_text()) != json.loads(text):
            raise RuntimeError('decision_rule.json in the run differs from the frozen C4 rule')
        return
    p.write_text(text + '\n')
    os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def plan_build(build, trial, smoke, sub: Path, data_dir: Path, fpath: Path, base: dict) -> list:
    args = SimpleNamespace(no_shuffles=False, bcn_min_rows=20, no_boot=True, r11=False, sweep=str(REPO_ROOT / C3_SWEEP),
                           ref=None)
    jobs = C.plan(trial, ['E'], smoke, args)
    if build in ('CLEAN_TT_BESTN', 'CLEAN_TT_SEED2'):
        jobs = [j for j in jobs if j['fs'] == 'F_person' and j['variant'] == 'main']
    out = []
    for j in jobs:
        j['id'] = f"{j.get('label', j['trial'])}_{j['round']}_{j['variant']}_{j['fs']}_r{j['r']}_f{j['k']}"
        j['hash'] = hashlib.sha256(json.dumps({**base, 'build': build, **{x: j[x] for x in sorted(j) if x != 'id'}},
                                              sort_keys=True, default=str).encode()).hexdigest()
        j.update(npz=str(sub / 'jobs' / f"{j['id']}.npz"), json=str(sub / 'jobs' / f"{j['id']}.json"),
                 pt=str(sub / 'jobs' / f"{j['id']}.pt"), build=build, data_dir=str(data_dir), folds=str(fpath),
                 weighted=build in WEIGHTED)
        jp = Path(j['json'])
        if jp.exists() and Path(j['npz']).exists() and json.loads(jp.read_text()).get('hash') == j['hash']:
            continue
        out.append(j)
    return out


def train(args):
    import torch
    from rlsetup.critic.c3data import load_c3data
    from rlsetup.critic.folds import load_folds, make_folds, write_folds
    from rlsetup.critic.provenance import library_versions
    from rlsetup.provenance import run_provenance
    if args.workers > 8:
        raise SystemExit('at most 8 worker processes')
    c4 = Path(args.c4_data)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.resume) if args.resume else REPO_ROOT / 'runs/critic_c4' / f"train{'_smoke' if args.smoke else ''}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    write_rule(out)
    old_cfg = json.loads((REPO_ROOT / OLD_RUNS['T0'] / 'config.json').read_text())
    d_old = load_c3data(REPO_ROOT / 'runs/critic_c3/data' / old_cfg['data_dir'])
    f_old, _ = load_folds(REPO_ROOT / OLD_RUNS['T0'] / 'folds.json', d_old.data_hash, d_old.rows_sha256, d_old.build_sha256)
    maps = {'OLD': fold_person_map(d_old, f_old)}
    code = code_digest()
    rp = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
          for k, v in run_provenance().items()}
    base = {'code': code, 'smoke': bool(args.smoke), 'torch': torch.__version__, 'numpy': np.__version__}
    todo, subs = [], {}
    for build in args.builds:
        data_dir = c4 / build
        d = load_c3data(data_dir)
        if d.data_hash != d_old.data_hash:
            raise SystemExit(f'{build}: data hash differs from OLD (A7)')
        for trial in (args.trials if build not in ('CLEAN_TT_BESTN', 'CLEAN_TT_SEED2') else ['T0']):
            sub = out / f'{build}_{trial}'
            (sub / 'jobs').mkdir(parents=True, exist_ok=True)
            C.write_bars(sub)
            write_rule(sub)
            fpath = sub / 'folds.json'
            if not fpath.exists():
                folds = make_folds(d.data_hash, np.array(d.games)[d.game], d.driver, d.track_key, d.person, d.setup_hash)
                write_folds(fpath, folds, d.data_hash, d.rows_sha256, d.build_sha256)
            folds, fsha = load_folds(fpath, d.data_hash, d.rows_sha256, d.build_sha256)
            maps[build] = fold_person_map(d, folds)
            specs = C3_TRIALS[trial] if trial in C3_TRIALS else C.trial_specs(trial, ['E'], SimpleNamespace(
                sweep=str(REPO_ROOT / C3_SWEEP), ref=None))
            cfg = {'argv': sys.argv[1:], 'trial': trial, 'spec': specs, 'rounds': ['E'], 'workers': args.workers,
                   'smoke': args.smoke, 'build': build, 'data_dir': f'{c4.name}/{build}',
                   'data_path': str(data_dir.relative_to(REPO_ROOT)) if data_dir.is_relative_to(REPO_ROOT) else str(data_dir),
                   'data_hash': d.data_hash, 'build_sha256': d.build_sha256, 'folds_sha256': fsha, 'code_sha256': code,
                   'code_files': sorted(set(CODE_FILES)), 'session_weights': 'per fold (A5)' if build in WEIGHTED else None,
                   'old_run': OLD_RUNS[trial], 'provenance': {'run_provenance': rp,
                                                              'libraries': library_versions() | {'torch': torch.__version__}}}
            if (sub / 'config.json').exists():
                c0 = json.loads((sub / 'config.json').read_text())
                c0.setdefault('resumes', []).append({'utc': runs.utc_now(), 'argv': sys.argv[1:], 'code_sha256_now': code})
                runs.write_json(sub / 'config.json', c0)
            else:
                runs.write_json(sub / 'config.json', cfg)
            subs[f'{build}_{trial}'] = sub
            todo += plan_build(build, trial, args.smoke, sub, data_dir, fpath, base)
    assert_same_person_folds(maps)
    print(f'A7: person -> F_person fold maps equal across {list(maps)} for every salt', flush=True)
    if args.smoke:
        todo = [j for j in todo if j['fs'] == 'F_person' and j['r'] == 0 and j['k'] == 0]
    order = {'CLEAN_ALL': 0, 'CLEAN_TT': 1, 'CLEAN_TT_BESTN': 2, 'CLEAN_TT_SEED2': 2}
    todo.sort(key=lambda j: (order.get(j['build'], 3), j['variant'] != 'main', j['fs'] == 'F_hash'))
    print(f'{out}: {len(todo)} jobs on {args.workers} workers ({", ".join(subs)})', flush=True)
    t0, timing = time.time(), []
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(bool(args.smoke),)) as ex:
        futs = [ex.submit(c4_job, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            timing.append(res)
            print(f"[{i}/{len(todo)}] {res['build']} {res['id']}: {res['seconds']:.1f} s (wall {time.time() - t0:.0f} s)",
                  flush=True)
    runs.write_json(out / f"timing_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')}.json",
                    {'wall_s': time.time() - t0, 'workers': args.workers, 'jobs': timing})
    print(f'done in {time.time() - t0:.0f} s', flush=True)
    return out


# ---------------------------------------------------------------------------------------------------
# guard-off placebo (A11, diagnostic)
# ---------------------------------------------------------------------------------------------------
def guardoff_job(job: dict) -> dict:
    """The C3-R17 placebo of `critic_c3.run_job` (same seeds, same permutation) with the guard off; diagnostic only."""
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_train import predict_twins, pretrain_twins
    from rlsetup.critic.c4_clean import fold_weights
    from rlsetup.critic.metrics import strata_shuffle
    d, folds, k2_n, k2_ss = _load(job['data_dir'], job['folds'])
    from rlsetup.critic.c2_config import C2bConfig
    cfg = C2bConfig()
    t0 = time.time()
    trial, k = job['label'], job['k']
    spec = job['spec']
    f = folds['F_person'][0]
    tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
    data_seed = T.seed_of('c3', trial, 'E', 'F_person', 0, k, 'data')
    init_seeds = (T.seed_of('c3', trial, 'E', 'F_person', 0, k, 'init', 0), T.seed_of('c3', trial, 'E', 'F_person', 0, k, 'init', 1))
    import critic_c3 as C3
    grp = C3.centred_groups(d, tr, cfg.eval.group_k) if spec['c3'].get('grouped', True) else None
    strata = np.array([f'{g}|{t}' for g, t in zip(d.game, d.track)], object)
    P = strata_shuffle(d.p, strata, tr, T.seed_of('placebo', trial, 'E', k))
    if job['weighted']:
        d.sample_weight = fold_weights(d, tr, k2_n, k2_ss)[0]
    try:
        fits = pretrain_twins(d, tr, spec['c3'], grp, cfg, data_seed, init_seeds, wd_grid=spec['c3'].get('wd_grid'),
                              p_train=P, guard=False)
    finally:
        d.sample_weight = None
    pr = predict_twins(fits, d, te)
    out = {}
    C3._scatter(out, 'c3_full', te, pr['full'])
    C3._scatter(out, 'c3_setup', te, pr['setup'])
    np.savez_compressed(job['npz'], **out)
    runs.write_json(job['json'], {'hash': job['hash'], 'info': {'c3': [x.info for x in fits], 'seconds': time.time() - t0},
                                  'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': time.time() - t0, 'build': job['build']}


def guardoff(args):
    """Guard-off placebo jobs (F_person r0, 5 folds) for every (build, trial) of the run and for OLD."""
    run = Path(args.run)
    subs = sorted(p for p in run.iterdir() if (p / 'config.json').exists() and p.name.split('_')[-1] in ('T0', 'T2')
                  and not p.name.startswith(('CLEAN_TT_BESTN', 'CLEAN_TT_SEED2')))
    todo = []
    code = code_digest()
    for sub in subs:
        cfg = json.loads((sub / 'config.json').read_text())
        for src, build, data_dir, fpath in ((sub, cfg['build'], REPO_ROOT / cfg['data_path'], sub / 'folds.json'),):
            todo += _guard_jobs(run, cfg['trial'], cfg['spec'], build, data_dir, fpath, build in WEIGHTED, code)
    for trial, old in OLD_RUNS.items():
        oc = json.loads((REPO_ROOT / old / 'config.json').read_text())
        todo += _guard_jobs(run, trial, oc['spec'], 'OLD', REPO_ROOT / 'runs/critic_c3/data' / oc['data_dir'],
                            REPO_ROOT / old / 'folds.json', False, code)
    todo = [j for j in todo if not (Path(j['json']).exists() and json.loads(Path(j['json']).read_text()).get('hash') == j['hash'])]
    print(f'guard-off placebo: {len(todo)} jobs on {args.workers} workers', flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(False,)) as ex:
        for i, fu in enumerate(as_completed([ex.submit(guardoff_job, j) for j in todo]), 1):
            r = fu.result()
            print(f"[{i}/{len(todo)}] {r['build']} {r['id']}: {r['seconds']:.0f} s", flush=True)


def _guard_jobs(run, trial, spec, build, data_dir, fpath, weighted, code):
    sp = spec if 'c3' in spec else spec[trial]['E'] if trial in spec else spec
    out = run / 'guardoff' / f'{build}_{trial}'
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k in range(5):
        j = dict(id=f'{trial}_E_placebo_guardoff_F_person_r0_f{k}', label=trial, k=k, spec=sp, build=build,
                 data_dir=str(data_dir), folds=str(fpath), weighted=weighted)
        j['hash'] = hashlib.sha256(json.dumps({**j, 'code': code}, sort_keys=True, default=str).encode()).hexdigest()
        j.update(npz=str(out / f"{j['id']}.npz"), json=str(out / f"{j['id']}.json"))
        jobs.append(j)
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = ap.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train')
    t.add_argument('--c4-data', required=True)
    t.add_argument('--builds', nargs='+', default=['CLEAN_ALL', 'CLEAN_TT', 'CLEAN_TT_BESTN', 'CLEAN_TT_SEED2'])
    t.add_argument('--trials', nargs='+', default=['T0', 'T2'])
    t.add_argument('--workers', type=int, default=8)
    t.add_argument('--smoke', action='store_true')
    t.add_argument('--resume', default=None)
    g = sp.add_parser('guardoff')
    g.add_argument('--run', required=True)
    g.add_argument('--workers', type=int, default=8)
    r = sp.add_parser('report')
    r.add_argument('--run', required=True)
    r.add_argument('--td3', nargs='*', default=[], help='TD3-test run dirs (within-build floor checks, A10)')
    args = ap.parse_args(argv)
    if args.cmd == 'train':
        return train(args)
    if args.cmd == 'guardoff':
        return guardoff(args)
    if args.cmd == 'report':
        import critic_c4_report as R
        return R.report(Path(args.run), [Path(x) for x in args.td3])


if __name__ == '__main__':
    main()
