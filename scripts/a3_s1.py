"""A3 S1 runner: the R6b measurement protocol (docs/specs/A3_single_track_final.md §3; rlsetup/a3/s1.py). Needs the
sf70h_f1 car:

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a3_s1.py CMD ...

    list   DIAG [DIAG ...]                       build (first time) or verify the frozen manifests; no job runs
    run    DIAG [DIAG ...] [--procs 4] [--procs-max 8] [--only ID ...]
                                                 freeze / verify the manifests, then run every pending job of them on
                                                 one A2 scheduler (scripts/a2_pilot.py run); resumable: a job with a
                                                 matching result.json is never re-run
    status DIAG [DIAG ...]                       one line per job
    analyse                                      D-1 (a)-(d), D-2 trend, D-3 control, the K* rule and the S1 gate;
                                                 writes <root>/analysis/s1_analysis.json
    compare --a DIR --b DIR                      bit-identity of two job folders (S0): result.json without wall-clock
                                                 fields, policy_*.pt bytes, report_trace*.npz arrays
DIAG: d1 (re-score the not-kept snapshot of the 40 R6b jobs + frozen labels), d2 (30k trend, 10 jobs), d3 (native
control, 6 jobs). Manifests: <root>/lists/<diag>.json, jobs: <root>/jobs/, setup-table cache: <root>/cache/.
Options: --root (default runs/a2_pilot/a3_s1).
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a3 import s1, kstar     # noqa: E402
from rlsetup.runs import read_json, write_json   # noqa: E402
import a2_pilot                      # noqa: E402


def root_of(args):
    return Path(args.root) if args.root else s1.ROOT


def manifest_path(root, diag):
    return root / 'lists' / f'{diag}.json'


def native_physical(driver):
    """The 15 critic knobs of the R6b driver's own (native) setup, from its pinned saved config."""
    from rlsetup.a2 import setup_map
    from rlsetup.a2.config import DriverSource
    from rlsetup.driving import setups
    from rlsetup.driving.train_config import train_config_from_dict
    cfg, _ = DriverSource(**driver).load_inputs()
    return setup_map.physical_of(setups.get(train_config_from_dict(cfg).env.setup)).tolist()


def build(diag, sources, base, protocol):
    from rlsetup.a2.joblist import make_spec
    nat = native_physical(s1.pinned_driver(protocol))
    if diag == 'd1':
        return s1.d1_specs(sources, base, nat, make_spec)
    if diag == 'd2':
        return s1.d2_specs(sources, base, nat, make_spec)
    if diag == 'd3':
        return s1.d3_specs(base, nat, make_spec)
    raise SystemExit(f'unknown diagnostic {diag}')


def freeze(root, diags):
    sources, base, protocol = s1.load_sources()
    paths = []
    for d in diags:
        specs = build(d, sources, base, protocol)
        m = s1.freeze_manifest(manifest_path(root, d), specs, s1.protocol_of(d, sources, base, protocol),
                               provenance_fn=a2_pilot.provenance, now=a2_pilot.now())
        print(f"{d}: {manifest_path(root, d)} {m['n_jobs']} jobs, list {m['list_hash'][:16]}, "
              f"manifest {m['manifest_sha256'][:16]}, created {m['created_utc']}")
        paths.append(manifest_path(root, d))
    return paths


def cmd_list(args):
    root = root_of(args)
    for p in freeze(root, args.diag):
        specs = read_json(p)['jobs']
        kinds = {}
        for s in specs:
            kinds.setdefault(s['group'], []).append(s['job_id'])
        print('   ', {g: len(v) for g, v in kinds.items()}, 'first id per group:', {g: v[0] for g, v in kinds.items()})


def cmd_run(args):
    root = root_of(args)
    lists = freeze(root, args.diag)
    a2_pilot.cmd_run(argparse.Namespace(root=str(root), list=lists, only=args.only, procs=args.procs,
                                        procs_max=args.procs_max, smoke=False))


def cmd_status(args):
    root = root_of(args)
    for d in args.diag:
        for s in read_json(manifest_path(root, d))['jobs']:
            r = read_json(a2_pilot.job_dir(root, s) / 'result.json')
            head = f"{d} {s['group']} {s['name']:>48} s{s['seed']:<2} {s['job_id']}"
            if r is None or r.get('job') != s['job_id']:
                print(head, 'pending')
            elif s.get('kind') == 'rescore_snapshot':
                lab = r['label']
                print(head, f"step {r['step']} {lab['n_clean']}/{lab['attempts']} mean7 {lab['mean7_s']}")
            else:
                print(head, r['status'], {k: f"{v:.3f}" if v == v else 'nan' for k, v in r.get('label_by_step', {}).items()})


# --- analysis ---------------------------------------------------------------------------------------------------------
def results_of(root, diag, kind=None, group=None):
    m = read_json(manifest_path(root, diag))
    if m is None:
        return [], [], 0
    specs = [s for s in m['jobs'] if (kind is None or s.get('kind') == kind) and (group is None or s['group'] == group)]
    out, pending = [], []
    for s in specs:
        r = read_json(a2_pilot.job_dir(root, s) / 'result.json')
        (out if r is not None and r.get('job') == s['job_id'] else pending).append(r if r else s)
    return out, pending, len(specs)


def fmt(x, d=3):
    return 'nan' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.{d}f}'


def cmd_analyse(args):
    root = root_of(args)
    sources, _, protocol = s1.load_sources()           # re-checks the 40 source jobs against their lists
    out, w = {'created_utc': a2_pilot.now()}, s1.C.SnapshotScoring().window_m
    resc, p1, n1 = results_of(root, 'd1', kind='rescore_snapshot')
    froz, p1f, n1f = results_of(root, 'd1', group=s1.GROUPS['d1f'])
    d2, p2, n2 = results_of(root, 'd2')
    d3, p3, n3 = results_of(root, 'd3')
    out['completion'] = {'d1_rescore': [len(resc), n1], 'd1_frozen': [len(froz), n1f], 'd2': [len(d2), n2],
                         'd3': [len(d3), n3]}
    print('completion (done / jobs):', out['completion'])
    bad = [r['job'] for r in resc if not r['repro_check']['identical']]
    if bad:
        print('WARNING: reproduction check failed in', bad)
    frozen_rows = s1.scored_rows(froz, 'd1f')
    d2_rows, d3_rows = s1.scored_rows(d2, 'd2'), s1.scored_rows(d3, 'd3')
    digests = {r['drift_states_sha256'] for r in frozen_rows + d2_rows + d3_rows}
    out['drift_state_sets'] = sorted(digests)
    if len(digests) > 1:
        print('WARNING: the drift state set differs between jobs', sorted(digests))
    frozen = {r['setup']: r for r in frozen_rows}
    nat = frozen.get(s1.NATIVE)

    # D-1 (+ the D-3 native control, scored the same way)
    rows = s1.source_rows(sources, {r['source']['job_id']: r for r in resc}) + d3_rows
    out['d1'] = {'a_paired_20k_minus_10k': s1.paired_20k_10k(rows), 'b_spearman': s1.spearman_table(rows),
                 'c_gain_vs_distance': s1.gain_vs_distance(rows, frozen, nat['p']) if nat else None,
                 'd_failures': s1.failure_positions(rows, w),
                 'frozen_labels': {k: {'mean7_s': v['mean7_s'], 'clean': f"{v['n_clean']}/{v['attempts']}",
                                       'det_flying': v['det_n_flying']} for k, v in sorted(frozen.items())}}
    a = out['d1']['a_paired_20k_minus_10k']
    print(f"\nD-1 (a) L_20k - L_10k paired: mean {fmt(a['mean_s'])} s, sd {fmt(a['sd_s'])}, n {a['n']}, "
          f"95 % [{fmt(a['ci95_s'][0])}, {fmt(a['ci95_s'][1])}]")
    b = out['d1']['b_spearman']
    print(f"D-1 (b) Spearman over {b['n_setups']} setups:", {k: fmt(v) for k, v in b['spearman'].items()})
    if out['d1']['c_gain_vs_distance']:
        for k, v in out['d1']['c_gain_vs_distance'].items():
            print(f"D-1 (c) {k}: Spearman(distance to native, L_K - L_0) {fmt(v['spearman_distance_gain'])} over "
                  f"{len(v['points'])} setups")
    for k, v in out['d1']['d_failures'].items():
        print(f"D-1 (d) {k}: stochastic {v['sto_failures']} failures in {v['sto_episodes']} episodes, "
              f"{v['sto_in_window']} in [{w[0]:.0f}, {w[1]:.0f}] m; det {v['det_failures']} failures, "
              f"{v['det_in_window']} in the window")
    old = {}
    for f in sorted((s1.FINALIZE / 'r6b_frozen_setups').glob('*.json')):
        d = read_json(f)
        if 'label' in d and d.get('setup_name') in frozen:
            old[d['setup_name']] = d['label']['mean7_s']
    probe = read_json(s1.FINALIZE / 'r6b_native_probe/r6b_best_aided.json')
    if probe and nat:
        old[s1.NATIVE] = probe['label']['mean7_s']
    out['d1']['frozen_vs_stored'] = {k: {'stored_s': v, 'now_s': frozen[k]['mean7_s'],
                                         'diff_s': frozen[k]['mean7_s'] - v} for k, v in old.items()}
    if old:
        print('D-1 frozen label now - stored (A2 frozen probes):',
              {k: fmt(v['diff_s'], 4) for k, v in out['d1']['frozen_vs_stored'].items()})

    # D-2
    out['d2'] = {'gap_lookup02_minus_pert4': s1.gap_by_step(d2_rows), 'trend': s1.trend_table(d2_rows)}
    print('\nD-2 lookup02 - pert4 by K (paired by seed):',
          {f'{k // 1000}k': fmt(v['paired_mean_s']) for k, v in out['d2']['gap_lookup02_minus_pert4'].items()})
    for s, by in out['d2']['trend'].items():
        print(f'  {s:>16}', ' '.join(f"{k // 1000}k:" + '/'.join(fmt(x['mean7_s'], 2) for x in v) for k, v in by.items()))

    # K* rule (D-2) and the gate (D-3)
    if n2 and len(d2) == n2:
        fr = s1.frozen_clean_rates(frozen_rows)
        if n1f and len(froz) < n1f:
            print('WARNING: D-1 frozen jobs incomplete; rule (ii) fails for setups without a frozen clean rate')
        dec = kstar.decide(d2_rows, fr)
        out['kstar'] = dec
        print(f"\nK* rule ({kstar.RULE})")
        print('  plateau ref (25k, 30k):', {s: fmt(v) for s, v in dec['reference'].items()},
              '| frozen clean rates:', {s: fmt(v) for s, v in dec['frozen_clean_rates'].items()})
        for k, c in dec['criteria'].items():
            print(f"  {k // 1000}k: (i) a1 - ref {fmt(c['a1_minus_ref_s'])} s -> {c['i_a1_within_tol']}; "
                  f"(ii) min clean margin vs frozen - 0.10 {fmt(c['clean_margin_min'])} -> {c['ii_clean_rate']}; "
                  f"(iii) Spearman vs ref {fmt(c['spearman_vs_ref'])} (n {c['spearman_n']}) -> {c['iii_spearman']}; "
                  f"passes {c['passes']}")
        dg = dec['diagnostics']
        print(f"  diagnostics (decide nothing): a1 argmin K {dg['a1_argmin_k']}; a1 per seed K - ref:",
              {f'{k // 1000}k': {s: fmt(v) for s, v in d.items()} for k, d in dg['a1_seed_minus_ref_s'].items()})
        p = out['d1']['a1_paired_20k_minus_10k'] = s1.paired_20k_10k(
            [r for r in rows if r['setup'] == kstar.A1 and r['diag'] == 'd1'])
        print(f"  D-1 a1_median L_20k - L_10k (seeds 12-17): mean {fmt(p['mean_s'])} s, n {p['n']}, "
              f"95 % [{fmt(p['ci95_s'][0])}, {fmt(p['ci95_s'][1])}]")
        print('  DECISION:', dec['decision'])
        if dec['k_star'] is not None and n3 and len(d3) == n3:
            g = kstar.gate(d3_rows, dec['k_star'])
            out['gate'] = g
            print(f"  S1 gate at {dec['k_star'] // 1000}k (D-3 native, {g['n_reliable']}/{g['n_seeds']} seeds): "
                  f"sigma_seed {fmt(g['sigma_seed_s'])} s (<= {g['max_sigma_s']}), clean rate {fmt(g['clean_rate'])} "
                  f"(>= {g['min_clean_rate']}) -> {'PASS' if g['passes'] else 'FAIL'}")
        elif dec['k_star'] is not None:
            print('  S1 gate: D-3 incomplete')
    else:
        print('\nK* rule: D-2 incomplete, no decision')
    for k in (10_000, 20_000):
        if n3 and len(d3) == n3:
            out.setdefault('d3_by_step', {})[k] = kstar.gate(d3_rows, k)
    path = root / 'analysis/s1_analysis.json'
    write_json(path, out)
    print('\nwrote', path)


def compare_dirs(a, b):
    """(identical, differences) of two job folders: every result.json field except wall-clock ones (any key with
    'wall', recursively), the policy snapshot files byte for byte and every array of the trace files."""
    import numpy as np
    from rlsetup.a2.rescore import _strip_wall
    from rlsetup.provenance import sha256_file
    a, b = Path(a), Path(b)
    ra, rb = _strip_wall(read_json(a / 'result.json')), _strip_wall(read_json(b / 'result.json'))
    diff = [k for k in sorted(set(ra) | set(rb)) if json.dumps(ra.get(k), sort_keys=True) != json.dumps(rb.get(k), sort_keys=True)]
    names = sorted({f.name for d in (a, b) for f in d.glob('policy_*.pt')} | {f.name for d in (a, b) for f in d.glob('*.npz')})
    for n in names:
        if not ((a / n).exists() and (b / n).exists()):
            diff.append(f'{n}: missing')
        elif n.endswith('.pt'):
            if sha256_file(a / n) != sha256_file(b / n):
                diff.append(n)
        else:
            za, zb = np.load(a / n), np.load(b / n)
            if sorted(za.files) != sorted(zb.files) or any(not np.array_equal(za[k], zb[k]) for k in za.files):
                diff.append(n)
    return not diff, diff, len(ra), names


def cmd_compare(args):
    same, diff, n_fields, files = compare_dirs(args.a, args.b)
    print(f'{n_fields} result fields, files {files}')
    print('BIT-IDENTICAL' if same else f'DIFFERENT: {diff}')
    if not same:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('list', 'run', 'status', 'analyse', 'compare'))
    ap.add_argument('diag', nargs='*', choices=s1.DIAGNOSTICS)
    ap.add_argument('--root')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--procs-max', type=int, default=8)
    ap.add_argument('--a')
    ap.add_argument('--b')
    args = ap.parse_args()
    if args.cmd not in ('analyse', 'compare') and not args.diag:
        ap.error('give at least one diagnostic (d1, d2, d3)')
    {'list': cmd_list, 'run': cmd_run, 'status': cmd_status, 'analyse': cmd_analyse,
     'compare': cmd_compare}[args.cmd](args)


if __name__ == '__main__':
    main()
