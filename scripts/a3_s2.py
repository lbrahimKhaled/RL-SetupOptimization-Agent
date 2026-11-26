"""A3 S2 runner: sanity check of the best setups (docs/specs/A3_single_track_final.md §4; rlsetup/a3/s2.py). Needs
the sf70h_f1 car:

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a3_s2.py CMD ...

    list   LIST [LIST ...]                       build (first time) or verify the frozen manifests; no job runs
    run    LIST [LIST ...] [--procs 8] [--procs-max 8] [--only ID ...]
                                                 freeze / verify, then run every pending job on the A2 scheduler
                                                 (resumable, as scripts/a3_s1.py)
    status LIST [LIST ...]                       one line per job
    report                                       bound table + applied OCD diff, QSS attribution by knob group, the
                                                 driven ablation paired with the S1 10k labels; writes
                                                 <root>/analysis/s2_report.json
LIST: ablation (9 jobs: 3 pert4 ablations x seeds 12-14, K* = 10k), check (1 job: pert4 seed 12 fine-tuned for
exactly 10k steps; must reproduce the S1 10k snapshot label). Options: --root (default runs/a2_pilot/a3_s2).
"""
import argparse
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a3 import s1, s2       # noqa: E402
from rlsetup.runs import read_json, write_json   # noqa: E402
import a2_pilot                      # noqa: E402
import a3_s1                         # noqa: E402

LISTS = ('ablation', 'check')


def root_of(args):
    return Path(args.root) if args.root else s2.ROOT


def manifest_path(root, name):
    return root / 'lists' / f'{name}.json'


def named_setups(sources, protocol):
    """{name: physical} of the S2 reference setups (native from the pinned R6b config, the rest from the R6b jobs)."""
    named = {k: v for k, v in s1.setups_by_name(sources).items() if k in s2.REFERENCES}
    named['native'] = a3_s1.native_physical(s1.pinned_driver(protocol))
    missing = set(s2.REFERENCES) - set(named)
    if missing:
        raise SystemExit(f'reference setups missing from the R6b sources: {sorted(missing)}')
    return named


def freeze(root, lists):
    from rlsetup.a2.joblist import make_spec
    from rlsetup.a2.setup_map import knob_order
    sources, base, protocol = s1.load_sources()
    named, order = named_setups(sources, protocol), list(knob_order())
    paths = []
    for name in lists:
        specs = (s2.ablation_specs(named, order, base, make_spec) if name == 'ablation'
                 else s2.check_specs(named, base, make_spec))
        m = s1.freeze_manifest(manifest_path(root, name), specs, {**s2.protocol_of(base, protocol, named, order),
                                                                  'list': name},
                               provenance_fn=a2_pilot.provenance, now=a2_pilot.now())
        print(f"{name}: {manifest_path(root, name)} {m['n_jobs']} jobs, list {m['list_hash'][:16]}, "
              f"manifest {m['manifest_sha256'][:16]}")
        paths.append(manifest_path(root, name))
    return paths


def cmd_list(args):
    freeze(root_of(args), args.lists)


def cmd_run(args):
    root = root_of(args)
    lists = freeze(root, args.lists)
    a2_pilot.cmd_run(argparse.Namespace(root=str(root), list=lists, only=args.only, procs=args.procs,
                                        procs_max=args.procs_max, smoke=False))


def cmd_status(args):
    root = root_of(args)
    for name in args.lists:
        for s in read_json(manifest_path(root, name))['jobs']:
            r = read_json(a2_pilot.job_dir(root, s) / 'result.json')
            head = f"{name} {s['name']:>28} s{s['seed']:<2} {s['job_id']}"
            print(head, 'pending' if r is None or r.get('job') != s['job_id'] else
                  (r['status'], {k: a3_s1.fmt(v) for k, v in r.get('label_by_step', {}).items()}))


def results(root, name):
    m = read_json(manifest_path(root, name))
    out = []
    for s in (m['jobs'] if m else []):
        r = read_json(a2_pilot.job_dir(root, s) / 'result.json')
        if r is not None and r.get('job') == s['job_id']:
            out.append(r)
    return out, (m['n_jobs'] if m else 0)


def qss_fn_of(base):
    """physical -> QSS lap [s] (tables.compute_qss on the R6b native setup with the 15 knobs replaced)."""
    from rlsetup.a2 import setup_map, tables
    from rlsetup.a2.job import Context
    a = s1.C.config_from_dict(base)
    ctx = Context(a, s2.ROOT / 'cache')
    memo = {}

    def f(x):
        k = tuple(float(v) for v in x)
        if k not in memo:
            st = setup_map.setup_from_physical(np.asarray(x, float), ctx.r5_setup, a.snap_rel_tol)
            memo[k] = float(tables.compute_qss(ctx.track, st, ctx.cfg.env).lap_time_s)
        return memo[k]
    return f, ctx, a


def cmd_report(args):
    from rlsetup.a2 import setup_map
    from rlsetup.a2.critic_link import knobs
    root = root_of(args)
    sources, base, protocol = s1.load_sources()
    named, order = named_setups(sources, protocol), list(setup_map.knob_order())
    lo, hi = (np.asarray(v, float) for v in knobs().knob_bounds())
    qss, ctx, a = qss_fn_of(base)
    env = ctx.cfg.env
    abl = s2.ablation_setups(named, order)
    out = {'created_utc': a2_pilot.now(), 'bounds': {}, 'applied_diff_vs_native': {}, 'feasibility': {}, 'qss_s': {}}
    print('setup                      QSS [s]  at bound')
    for n, x in {**named, **abl}.items():
        st = setup_map.setup_from_physical(np.asarray(x, float), ctx.r5_setup, a.snap_rel_tol)
        out['bounds'][n] = s2.bound_table(x, lo, hi, order)
        diff, _ = setup_map.applied_diff(st, ctx.r5_setup, car=env.car, max_brake_torque_Nm=env.max_brake_torque_Nm)
        out['applied_diff_vs_native'][n] = {k: list(v) for k, v in diff.items()}
        f = setup_map.feasibility(setup_map.p_of(st), st, car=env.car, max_brake_torque_Nm=env.max_brake_torque_Nm)
        out['feasibility'][n] = f
        out['qss_s'][n] = qss(x)
        at = [r['knob'] + ('-' if r['nearer_bound'] == 'low' else '+') for r in out['bounds'][n] if r['at_bound']]
        print(f"  {n:<26} {out['qss_s'][n]:.3f}  {at}  feasible {f['feasible']}")
    out['attribution'] = {f'{a_}->{b_}': s2.attribution(named[a_], named[b_], qss, order)
                          for a_ in ('native', 'lookup02') for b_ in ('pert4', 'direction_1p40', 'residual_actor')}
    for k, v in out['attribution'].items():
        print(f"QSS {k}: {v['qss_from_s']:.3f} -> {v['qss_to_s']:.3f} ({v['total_s']:+.3f} s)  " +
              ' '.join(f"{g} [{r['range_s'][0]:+.2f}, {r['range_s'][1]:+.2f}]" for g, r in v['groups'].items()))
    # driven ablation vs the S1 10k labels
    resc, _, _ = a3_s1.results_of(s1.ROOT, 'd1', kind='rescore_snapshot')
    d3, _, _ = a3_s1.results_of(s1.ROOT, 'd3')
    ref_rows = s1.source_rows(sources, {r['source']['job_id']: r for r in resc}) + s1.scored_rows(d3, 'd3')
    res, n_abl = results(root, 'ablation')
    rows = s1.scored_rows(res, 's2')
    out['completion'] = {'ablation': [len(res), n_abl]}
    out['ablation'] = s2.ablation_table(rows, ref_rows)
    t = out['ablation']
    print('\ndriven at K* = 10k, seeds', s2.SEEDS, '(completion', out['completion'], ')')
    for n, v in t['references'].items():
        print(f"  {n:<26} mean {a3_s1.fmt(v['mean_s'])}  {[a3_s1.fmt(x) for x in v['labels_s'].values()]}")
    for n, v in t['ablations'].items():
        p4, l2 = v['minus_pert4'], v['minus_lookup02']
        print(f"  {n:<26} mean {a3_s1.fmt(v['mean_s'])}  clean {v['clean']}  - pert4 {a3_s1.fmt(p4['mean_s'])} "
              f"[{a3_s1.fmt(p4['ci95_s'][0])}, {a3_s1.fmt(p4['ci95_s'][1])}]  - lookup02 {a3_s1.fmt(l2['mean_s'])}")
    chk, n_chk = results(root, 'check')
    if chk:
        ref = s2.labels_by_seed(ref_rows, 'pert4').get(s2.SEEDS[0], math.nan)
        now = s1.scored_rows(chk, 'check')[0]['mean7_s']
        out['check'] = {'k_star_job_s': now, 's1_10k_snapshot_s': ref, 'identical': now == ref}
        print(f"check: K*-length pert4 seed {s2.SEEDS[0]} {now!r} vs S1 10k snapshot {ref!r} -> "
              f"{'IDENTICAL' if now == ref else 'DIFFERENT'}")
    path = root / 'analysis/s2_report.json'
    write_json(path, out)
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('list', 'run', 'status', 'report'))
    ap.add_argument('lists', nargs='*', choices=LISTS)
    ap.add_argument('--root')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--procs-max', type=int, default=8)
    args = ap.parse_args()
    if args.cmd != 'report' and not args.lists:
        ap.error('give at least one list (ablation, check)')
    {'list': cmd_list, 'run': cmd_run, 'status': cmd_status, 'report': cmd_report}[args.cmd](args)


if __name__ == '__main__':
    main()
