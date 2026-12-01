"""A2 pilot runner (docs/specs/A2_ocd_pilot.md + A2_review.md). Needs the sf70h_f1 car:

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a2_pilot.py CMD ...

    list-c0      [--smoke]                       write <root>/lists/c0.json (13 jobs, A11 + the A4 repeat)
    list-round1                                  write <root>/lists/round1_c234.json (C2, C3, C4; frozen + hashed)
    list-c1      --proposals P                   write <root>/lists/round1_c1.json from an A1 delivery
    run          --list L [--list L2] [--procs 4] [--procs-max 8] [--only ID ...]
                                                 run pending jobs, one process each; resumable (result.json)
    job          --list L --job ID               run one job in this process (used by `run`)
    status       --list L ...                    one line per job
Options: --root (default runs/a2_pilot; --smoke -> runs/a2_pilot/smoke, short fine-tune).
Alternate driver jobs freeze the saved config and checkpoint in each job's config.driver object.
A3 S1 (scripts/a3_s1.py) runs its lists through `run`: jobs with config.scoring score every snapshot (job.run_scored);
jobs with kind 'rescore_snapshot' re-score a stored snapshot (rescore.rescore_snapshot).
While a `scripts/actor_a1.py` process is alive, at most --procs jobs run; otherwise up to --procs-max (A18).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rlsetup.a2 import config as C          # noqa: E402
from rlsetup.runs import write_json, read_json   # noqa: E402

PY = str(REPO / '.venv/bin/python') if (REPO / '.venv/bin/python').exists() else sys.executable   # Windows: this interpreter
ENV = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(C.OCD_F1_WORKTREE), str(REPO))),       # ':' on POSIX, ';' on Windows
       'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')


def root_of(args):
    return Path(args.root) if args.root else (C.OUT_ROOT / 'smoke' if args.smoke else C.OUT_ROOT)


def a2cfg_of(args):
    return C.smoke_config() if args.smoke else C.A2Config()


def provenance(ctx=None):
    from ocd_lap.track import Track
    from rlsetup.provenance import code_state, git_state, ocd_first_lap_root, package_versions, sha256_file
    from rlsetup.a2 import critic_link
    import hashlib
    import platform
    a2_src = {p.relative_to(REPO).as_posix(): sha256_file(p) for p in sorted((REPO / 'rlsetup/a2').glob('*.py'))}
    for p in sorted((REPO / 'rlsetup/a3').glob('*.py')):
        a2_src[p.relative_to(REPO).as_posix()] = sha256_file(p)
    for source in ('scripts/a2_pilot.py', 'scripts/a2_round2.py', 'scripts/a3_s1.py'):
        if (REPO / source).exists():
            a2_src[source] = sha256_file(REPO / source)
    driver = ({'r5_last_zip_sha256': sha256_file(C.R5_MODEL_DIR / 'checkpoints/last.zip')}
              if ctx is None else {'driver': ctx.a2.to_dict()['driver']})
    return {'repo': git_state(REPO), 'a2_sources_sha256': a2_src,
            'a2_code_digest': hashlib.sha256(json.dumps(a2_src, sort_keys=True).encode()).hexdigest()[:16],
            'code_state': code_state(Track('Catalunya') if ctx is None else ctx.track),
            'ocd_first_lap': git_state(ocd_first_lap_root()), 'critic': critic_link.provenance(), **driver,
            'packages': package_versions(), 'python': sys.version,
            'platform': f'{sys.platform}/{platform.machine()}', 'created_utc': now()}   # which machine drove the job (pooled runs)


def write_list(path, specs, extra=None):
    from rlsetup.a2.joblist import list_hash
    d = {'list_hash': list_hash(specs), 'n_jobs': len(specs), 'created_utc': now(), 'jobs': specs, **(extra or {}),
         'provenance': provenance()}
    if Path(path).exists():
        old = read_json(path)
        if old['list_hash'] != d['list_hash']:
            raise SystemExit(f'{path} exists with another list hash ({old["list_hash"][:12]}); not overwritten')
        print('list unchanged', path)
        return old
    write_json(path, d)
    print(f'wrote {path}: {len(specs)} jobs, hash {d["list_hash"][:16]}')
    return d


def r5_setup():
    from rlsetup.driving import setups
    from rlsetup.driving.train_config import train_config_from_dict
    cfg = train_config_from_dict(json.loads((C.R5_MODEL_DIR / 'config.json').read_text()))
    return setups.get(cfg.env.setup)


def cmd_list_c0(args):
    from rlsetup.a2.joblist import c0
    cfg = a2cfg_of(args)
    write_list(root_of(args) / 'lists/c0.json', c0(r5_setup(), cfg.to_dict()))


def cmd_list_round1(args):
    from rlsetup.a2 import joblist
    cfg = a2cfg_of(args)
    base = r5_setup()
    c2, c2_rej = joblist.c2(base, cfg.to_dict(), cfg.snap_rel_tol)
    c3, c3_rej = joblist.c3(base, cfg.to_dict(), cfg.snap_rel_tol)
    c4, c4_log = joblist.c4(base, cfg.to_dict(), cfg.snap_rel_tol)
    write_list(root_of(args) / 'lists/round1_c234.json', c2 + c3 + c4,
               {'rejected': {'C2': c2_rej, 'C3': c3_rej}, 'c4_log': c4_log,
                'rules': joblist.__doc__})


def cmd_list_c1(args):
    from rlsetup.a2 import joblist
    cfg = a2cfg_of(args)
    specs = joblist.c1(Path(args.proposals), r5_setup(), cfg.to_dict(), cfg.snap_rel_tol)
    write_list(root_of(args) / 'lists/round1_c1.json', specs, {'proposals': str(args.proposals), 'rules': joblist.__doc__})


def job_dir(root, spec):
    return root / 'jobs' / f"{spec['group']}_{spec['name']}_s{spec['seed']}_{spec['job_id']}"


def done(root, spec):
    r = read_json(job_dir(root, spec) / 'result.json')
    return r is not None and r.get('job') == spec['job_id']


def load_specs(paths):
    specs = []
    for p in paths:
        specs += read_json(p)['jobs']
    return specs


def validate_job_id(spec):
    config = spec.get('config', {})
    if spec.get('kind') == 'rescore_snapshot':          # A3 S1 D-1 (rlsetup.a2.rescore.rescore_snapshot)
        from rlsetup.a2.rescore import rescore_id
        if spec['job_id'] != rescore_id(spec['source'], config, spec.get('tag', '')):
            raise SystemExit(f'Job {spec["job_id"]} does not match its frozen source snapshot and configuration')
    elif 'driver' in config:
        from rlsetup.a2.joblist import job_id
        expected = job_id(spec['physical'], spec['seed'], spec['finetune'], config, spec.get('tag', ''))
        if spec['job_id'] != expected:
            raise SystemExit(f'Job {spec["job_id"]} does not match its frozen driver and job configuration')


def cmd_job(args):
    from rlsetup.a2.config import config_from_dict
    from rlsetup.a2.job import Context, run_job
    root = root_of(args)
    spec = next(s for s in load_specs(args.list) if s['job_id'] == args.job)
    validate_job_id(spec)
    out = job_dir(root, spec)
    out.mkdir(parents=True, exist_ok=True)
    a2cfg = config_from_dict(spec['config'])
    ctx = Context(a2cfg, root / 'cache') if a2cfg.driver is not None else None
    write_json(out / 'config.json', {'spec': spec, 'a2_config': a2cfg.to_dict(), 'lists': [str(p) for p in args.list],
                                     'argv': sys.argv})
    write_json(out / 'provenance.json', provenance(ctx))
    logf = open(out / 'job.log', 'a')

    def log(msg):
        logf.write(f'{now()} {msg}\n')
        logf.flush()
    log(f"start {spec['group']} {spec['name']} seed {spec['seed']}")
    if spec.get('kind') == 'rescore_snapshot':
        import torch as th
        from rlsetup.a2.rescore import rescore_snapshot
        th.set_num_threads(a2cfg.finetune.torch_threads)
        res = rescore_snapshot(spec, ctx, out, log=log)
    else:
        res = run_job(spec, a2cfg, out, ctx=ctx, log=log)
    log(f"done status {res['status']} J {res['J']} wall {res['wall_s']:.0f} s")


def actor_a1_alive():
    if sys.platform == 'win32':                      # no pgrep; A1 actor training never runs beside these jobs there
        return False
    r = subprocess.run(['pgrep', '-f', 'scripts/actor_a1.py'], capture_output=True, text=True)
    return bool(r.stdout.strip())


def cmd_run(args):
    if args.procs < 1 or args.procs_max < 1:
        raise SystemExit('A2 worker limits must be positive')
    root = root_of(args)
    specs = load_specs(args.list)
    if args.only:
        specs = [s for s in specs if s['job_id'] in args.only]
    by_id = {}
    for spec in specs:
        validate_job_id(spec)
        jid = spec['job_id']
        if jid in by_id and by_id[jid] != spec:
            raise SystemExit(f'Conflicting A2 job specifications for {jid}')
        by_id[jid] = spec
    pending = [s for s in by_id.values() if not done(root, s)]
    launch_log = root / 'launch_log.jsonl'
    print(f'{len(pending)} of {len(by_id)} jobs pending')
    running = {}
    failed = []
    while pending or running:
        for jid, (proc, spec, t0) in list(running.items()):
            if proc.poll() is not None:
                del running[jid]
                ok = done(root, spec)
                rec = {'t': now(), 'event': 'end', 'job': jid, 'name': f"{spec['group']}_{spec['name']}_s{spec['seed']}",
                       'rc': proc.returncode, 'ok': ok, 'wall_s': time.time() - t0}
                (launch_log.parent).mkdir(parents=True, exist_ok=True)
                with open(launch_log, 'a') as fh:
                    fh.write(json.dumps(rec) + '\n')
                print(json.dumps(rec), flush=True)
                if proc.returncode or not ok:
                    failed.append(jid)
        cap = args.procs if actor_a1_alive() else args.procs_max
        while pending and len(running) < cap:
            spec = pending.pop(0)
            out = job_dir(root, spec)
            out.mkdir(parents=True, exist_ok=True)
            cmd = [PY, str(REPO / 'scripts/a2_pilot.py'), 'job', '--job', spec['job_id'], '--root', str(root)]
            for p in args.list:
                cmd += ['--list', str(p)]
            if args.smoke:
                cmd.append('--smoke')
            with open(out / 'stdout.log', 'a') as fh:
                proc = subprocess.Popen(cmd, env=ENV, stdout=fh, stderr=subprocess.STDOUT, cwd=str(REPO))
            running[spec['job_id']] = (proc, spec, time.time())
            rec = {'t': now(), 'event': 'start', 'job': spec['job_id'],
                   'name': f"{spec['group']}_{spec['name']}_s{spec['seed']}", 'cap': cap, 'running': len(running)}
            with open(launch_log, 'a') as f2:
                f2.write(json.dumps(rec) + '\n')
            print(json.dumps(rec), flush=True)
        if running:
            time.sleep(5)
    if failed:
        raise SystemExit(f'A2 jobs failed or missing results: {", ".join(failed)}')


def cmd_status(args):
    root = root_of(args)
    for s in load_specs(args.list):
        r = read_json(job_dir(root, s) / 'result.json')
        if r is None:
            print(f"{s['group']} {s['name']:>28} s{s['seed']} {s['job_id']} pending")
        else:
            print(f"{s['group']} {s['name']:>28} s{s['seed']} {s['job_id']} {r['status']:>10} J {r['J']} "
                  f"J_by_step {r.get('J_by_step')} sto {r.get('sto_clean')}/{r.get('sto_n')} wall {r['wall_s']:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--root')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--list', action='append', type=Path, default=[])
    ap.add_argument('--job')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--procs-max', type=int, default=8)
    ap.add_argument('--proposals')
    args = ap.parse_args()
    {'list-c0': cmd_list_c0, 'list-round1': cmd_list_round1, 'list-c1': cmd_list_c1, 'run': cmd_run,
     'job': cmd_job, 'status': cmd_status}[args.cmd](args)


if __name__ == '__main__':
    main()
