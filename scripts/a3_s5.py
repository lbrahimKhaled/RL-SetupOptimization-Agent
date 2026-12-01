"""A3 S5 runner: the pre-registered final evaluation (docs/specs/A3_single_track_final.md §7; rlsetup/a3/s5.py).
Needs the sf70h_f1 car:

    PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python scripts/a3_s5.py CMD [--root R] [--smoke] ...

    plan     build the S5-final list (seeds 900-909) and the S5-curve list (seeds 900-903) mechanically from the S4
             run states (rl, cmaes, turbo from runs/a2_pilot/a3_s4b; qsscma from runs/a2_pilot/a3_s4), de-duplicated
             within DUP_TOL; write lists/s5_final.json, lists/s5_curve.json and manifest.json (each hashed, written
             once, verified afterwards). No job runs.
    run [--procs 8] [--procs-max 8]
             re-build the plan, verify it against the stored manifest, then drive every pending job on the A2
             scheduler (final list first). Resumable: a job is done when its result.json exists (job cache by
             (setup, seed): one job id per S5 setup and seed). A failed job is retried once; after 2 failed attempts
             (launch_log.jsonl) it is never launched again and counts as unlabelled.
    status   jobs done / pending / failed per list, hours left at the S4 throughput
    analyse  §7.3 gaps vs lookup02 and native (paired by seed), §7.4 N_bar per run and per method, the RL claim
             rule, §7.5 gates (RL vs CMA-ES non-inferiority with delta, the bar) and the reported contrasts
             -> <root>/analysis.json + <root>/analysis.txt. Works on partial results (marked incomplete).
    --smoke  root runs/a2_pilot/a3_s5_smoke: the same plan, but only native and lookup02 on seeds 800-802 and the
             first curve setup on seeds 800-801 (8 jobs; seeds outside 900-909 so no S5 label is seen early).
    --fix    the A3-fix re-test (spec "A3-fix"): the final pick of every rlfix / rlfix_noactor repeat of
             runs/a2_pilot/a3_fix (10 setups) on seeds 900-909, same group / tag / job config / label rule / K* as the
             stored a3_s5 manifest (checked against it; the job id of a setup and seed is the one a3_s5 would give),
             root runs/a2_pilot/a3_s5fix (smoke: a3_s5fix_smoke = rlfix r0 on seeds 800-801). One list (s5_final), no
             curve list, no references (their stored a3_s5 labels are the pairing partners). `analyse --fix` writes
             the per-pick rows and gaps; the comparison with the S4b picks is scripts/a3_s5_compare.py.
    --qsscma-missing-pick {none,qss-rank1}
             what fills a QSS-CMA repeat whose final pick is None (no batch-2 setup with both labels reliable). none =
             the §5 rule (no pick: the repeat is not reached at n = 16 and has no S5-final setup); qss-rank1 = the
             QSS search's rank-1 point of that repeat. Not settled by §7: Ibrahim's call. Part of the manifest hash.
    --confirm  the A3-confirm re-test (spec "A3-confirm"): the final pick of every rlfix / rlfix_noactor / turbo run of
             runs/a2_pilot/a3_confirm (repeats 5-9, 15 setups) plus the references lookup02 and native, all on the FRESH
             seeds 920-929 (search.CONFIRM_S5_SEEDS; smoke: 800-801), root runs/a2_pilot/a3_s5confirm (smoke:
             a3_s5confirm_smoke), same group / tag / job config / label rule / K* as a3_s5. One list (s5_final). The
             seeds are checked against every other job directory on disk (env-seed gap, search.seed_clashes) and
             against the search states. `analyse --confirm` pairs each pick with lookup02 / native of THIS root; the
             pre-registered table is scripts/a3_confirm_compare.py.
Bars and rules come from the hashed S4 manifest (a3_s4b/protocol.json, section s4); plan stops if the code's
constants or the reach-rule text differ from it, or if the two S4 roots disagree on them.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
from rlsetup.a3 import s1, s5, search, curves           # noqa: E402
from rlsetup.runs import read_json, write_json, read_jsonl   # noqa: E402
import a2_pilot                                           # noqa: E402
import a3_search                                          # noqa: E402

K_STAR = a3_search.K_STAR
OUT = s1.C.OUT_ROOT.resolve()
S4B, S4OLD, PREP = OUT / 'a3_s4b', OUT / 'a3_s4', a3_search.PREP
ROOT, SMOKE_ROOT = OUT / 'a3_s5', OUT / 'a3_s5_smoke'
FIX_SRC, FIX_ROOT, FIX_SMOKE_ROOT = OUT / 'a3_fix', OUT / 'a3_s5fix', OUT / 'a3_s5fix_smoke'
FIX_METHODS = ('rlfix', 'rlfix_noactor')                      # A3-fix arms (spec "A3-fix"); 5 repeats each
SMOKE_FIX_PICKS, SMOKE_FIX_SEEDS = ('pick_rlfix_r0',), (800, 801)
CONFIRM_SRC, CONFIRM_ROOT, CONFIRM_SMOKE_ROOT = OUT / 'a3_confirm', OUT / 'a3_s5confirm', OUT / 'a3_s5confirm_smoke'
CONFIRM_REFS = ('lookup02', 'native')                          # references re-labelled on the fresh seeds
SMOKE_CONFIRM_SETUPS, SMOKE_CONFIRM_SEEDS = ('lookup02', 'pick_rlfix_r5'), (800, 801)
SOURCE_ROOT = {**{m: S4B for m in s5.DRIVEN}, s5.QSSCMA: S4OLD}
SMOKE_FINAL_SEEDS, SMOKE_CURVE_SEEDS = (800, 801, 802), (800, 801)
SMOKE_FINAL_SETUPS = ('native', 'lookup02')
MAX_ATTEMPTS = 2                     # first run + one retry (spec §6 'retry once, then unreliable')
S4_JOBS_PER_H = 110                  # measured in S4 at 8 processes (~240 s per job); for the estimate only
LISTS = ('s5_final', 's5_curve')


def confirm_of(args):
    return bool(getattr(args, 'confirm', False))


def root_of(args):
    if args.root:
        return Path(args.root)
    if confirm_of(args):
        return CONFIRM_SMOKE_ROOT if args.smoke else CONFIRM_ROOT
    if args.fix:
        return FIX_SMOKE_ROOT if args.smoke else FIX_ROOT
    return SMOKE_ROOT if args.smoke else ROOT


def lists_of(args):
    """The job lists of the root: the A3-fix and A3-confirm re-tests have the S5-final list only."""
    return LISTS[:1] if (args.fix or confirm_of(args)) else LISTS


def list_path(root, name):
    return root / 'lists' / f'{name}.json'


# --- sources ---------------------------------------------------------------------------------------------------------
def load_protocol(path):
    m = read_json(path)
    if m is None:
        raise SystemExit(f'{path} missing')
    if s1.manifest_sha256(m['jobs'], m['protocol']) != m['manifest_sha256']:
        raise SystemExit(f'{path}: stored manifest does not match its own hash')
    return m


def frozen_rules(pb, pold):
    """The §7 bars and rules of the hashed S4 manifest; stop if the code or the old root differ from it."""
    s4 = pb['protocol']['s4']
    same = ('bar_s', 'delta_s', 'claim_min_repeats', 'reach_rule', 'curve_seeds', 'final_seeds', 'g_driven',
            'g_qsscma')
    for k in same:
        if pold['protocol']['s4'][k] != s4[k]:
            raise SystemExit(f'a3_s4 and a3_s4b disagree on s4.{k}')
    for k in ('batch1', 'base_config_sha256', 'k_star', 'driver', 'seed_rule', 'dup_tol', 'budget_qsscma'):
        if pold['protocol'][k] != pb['protocol'][k]:
            raise SystemExit(f'a3_s4 and a3_s4b disagree on {k}')
    code = {'bar_s': curves.BAR_S, 'delta_s': curves.DELTA_S, 'claim_min_repeats': curves.CLAIM_MIN_REPEATS,
            'reach_rule': curves.__doc__, 'curve_seeds': list(curves.CURVE_SEEDS),
            'final_seeds': list(curves.FINAL_SEEDS), 'g_driven': list(curves.G_DRIVEN),
            'g_qsscma': list(curves.G_QSSCMA)}
    for k, v in code.items():
        if s4[k] != v:
            raise SystemExit(f'code constant {k} differs from the hashed S4 manifest')
    if pb['protocol']['k_star'] != K_STAR or pb['protocol']['dup_tol'] != search.DUP_TOL:
        raise SystemExit('K* or DUP_TOL differ from the S4 manifest')
    return {k: s4[k] for k in same if k != 'reach_rule'} | {'reach_rule_sha256': s1.sha256_json(s4['reach_rule'])}


def load_states(methods=s5.METHODS, source=SOURCE_ROOT, repeats=range(search.N_REPEATS)):
    from rlsetup.provenance import sha256_file
    states, shas = {}, {}
    for m in methods:
        for r in repeats:
            path = source[m] / 'state' / f'{m}_r{r}' / 'run.json'
            st = search.RunState.load(path)
            if st.next_batch() is not None:
                raise SystemExit(f'{path}: run not complete (next batch {st.next_batch()})')
            states[(m, r)] = st
            shas[f'{m}_r{r}'] = {'path': str(path), 'sha256': sha256_file(path)}
    return states, shas


def missing_picks(states, rule):
    """{(qsscma, r): pick} for the repeats without a final pick, by the --qsscma-missing-pick rule."""
    from rlsetup.a2.labels import setup_key
    out = {}
    if rule == 'none':
        return out
    for (m, r), st in states.items():
        if m != s5.QSSCMA or st.info.get('final_pick'):
            continue
        e = next(e for e in sorted(st.evals, key=lambda e: e['j']) if e['source'] == 'qss rank 1')
        out[(m, r)] = {'key': setup_key(e['physical']), 'p': e['p'], 'physical': e['physical'],
                       'rule': 'qss-rank1'}
    return out


def references(prot, sources):
    """{name: {'p', 'physical', 'source'}} of REFERENCES and ZERO (prep outputs checked against prep.json)."""
    from rlsetup.provenance import sha256_file
    import a3_s1
    named = s1.setups_by_name(sources)
    b1 = {b['name']: b['physical'] for b in prot['protocol']['batch1']}
    if b1['lookup02'] != named['lookup02']:
        raise SystemExit('lookup02 of batch 1 differs from the R6b source lists')
    prep = prot['protocol']['s4']['prep']
    for f, k in (('z_rl.json', 'z_rl_sha256'), ('z_qss.json', 'z_qss_sha256')):
        if sha256_file(PREP / f) != prep[k]:
            raise SystemExit(f'{PREP / f} differs from the hashed prep')
    phys = {'native': (a3_s1.native_physical(s1.pinned_driver(json.loads(s1.PROTOCOL_JSON.read_text()))),
                       'R6b native setup (pinned driver config)'),
            'lookup01': (b1['lookup01'], 'shared batch 1'), 'lookup02': (b1['lookup02'], 'shared batch 1'),
            'pert4': (named['pert4'], 'R6b source lists'), 'residual_actor': (named['residual_actor'], 'R6b source lists'),
            'z_rl': (read_json(PREP / 'z_rl.json')['physical'], str(PREP / 'z_rl.json')),
            'z_qss': (read_json(PREP / 'z_qss.json')['physical'], str(PREP / 'z_qss.json')),
            'a1_median': (named[a3_search.A1_ANCHOR], f'R6b source lists ({a3_search.A1_ANCHOR})')}
    return {n: {'p': a3_search.p_of_physical(x), 'physical': list(map(float, x)), 'source': src}
            for n, (x, src) in phys.items()}


# --- plan ------------------------------------------------------------------------------------------------------------
def build(args):
    """(final specs, curve specs, protocol of the manifest). Deterministic given the S4 states and the code."""
    from rlsetup.a2.joblist import make_spec
    from rlsetup.a2.labels import setup_key
    pb, pold = load_protocol(S4B / 'protocol.json'), load_protocol(S4OLD / 'protocol.json')
    rules = frozen_rules(pb, pold)
    sources, base, _ = s1.load_sources()
    if s1.sha256_json(base) != pb['protocol']['base_config_sha256']:
        raise SystemExit('base A2 config differs from the S4 manifest')
    cfg = s1.scored_config(base, K_STAR, (K_STAR,))
    states, shas = load_states()
    refs = references(pb, sources)
    mp = missing_picks(states, args.qsscma_missing_pick)
    pl = s5.plan(refs, refs, states, search.DUP_TOL, mp)
    final_seeds = SMOKE_FINAL_SEEDS if args.smoke else tuple(rules['final_seeds'])
    curve_seeds = SMOKE_CURVE_SEEDS if args.smoke else tuple(rules['curve_seeds'])
    for c in pl['curve_setups']:
        c['name'] = f"x{setup_key(c['physical'])}"
    fsel = [s for s in pl['final_setups'] if not args.smoke or s['name'] in SMOKE_FINAL_SETUPS]
    csel = pl['curve_setups'][:1] if args.smoke else pl['curve_setups']
    fspecs = [make_spec(s5.FINAL_GROUP, s['name'], s['physical'], seed, True, cfg,
                        {'rule': 'A3 S5-final: pre-registered setup on the final seeds', 'entries': s['entries']},
                        s5.FINAL_TAG) for s in fsel for seed in final_seeds]
    cspecs = curves.retest_specs(csel, cfg, make_spec, curve_seeds)
    ids = [x['job_id'] for x in fspecs + cspecs]
    if len(set(ids)) != len(ids):
        raise SystemExit('two S5 jobs share a job id')
    protocol = {
        'stage': 'A3 S5' + (' smoke' if args.smoke else ''), 'spec': 'docs/specs/A3_single_track_final.md §7',
        'k_star': K_STAR, 'label_rule': s1.LABEL_RULE, 'base_config_sha256': s1.sha256_json(base),
        'job_config_sha256': s1.sha256_json(cfg), 'driver': pb['protocol']['driver'], 'rules': rules,
        'dup_tol': search.DUP_TOL, 'final_seeds': list(final_seeds), 'curve_seeds': list(curve_seeds),
        'methods': {m: str(SOURCE_ROOT[m]) for m in s5.METHODS},
        's4_manifests': {'a3_s4b': pb['manifest_sha256'], 'a3_s4': pold['manifest_sha256']},
        's4_states': shas, 'prep_sha256': pb['protocol']['s4']['prep_sha256'],
        'qsscma_missing_pick': args.qsscma_missing_pick, 'substituted_picks': {s5.map_key(k): v for k, v in mp.items()},
        'references': refs, 'entries': [{k: v for k, v in e.items() if k not in ('p', 'physical')}
                                        for e in pl['entries']],
        'final_setups': pl['final_setups'], 'alias': pl['alias'], 'curve_setups': pl['curve_setups'],
        'curve_map': {s5.map_key(k): list(v) for k, v in sorted(pl['curve_map'].items())},
        'handover': {f'{m}|{r}': [{k: x[k] for k in ('n', 'key', 'in_search_mean_s')} for x in v]
                     for (m, r), v in sorted(pl['handover'].items())},
        'smoke_subset': ({'final_setups': list(SMOKE_FINAL_SETUPS), 'curve_setups': [c['name'] for c in csel]}
                         if args.smoke else None),
        'counts': {'final_entries': len(pl['entries']), 'final_setups': len(pl['final_setups']),
                   'curve_setups': len(pl['curve_setups']),
                   'final_jobs_full': len(pl['final_setups']) * len(rules['final_seeds']),
                   'curve_jobs_full': len(pl['curve_setups']) * len(rules['curve_seeds']),
                   'final_jobs': len(fspecs), 'curve_jobs': len(cspecs)}}
    return fspecs, cspecs, protocol


def build_fix(args):
    """(final specs, [], protocol) of the A3-fix S5: the final pick of every rlfix / rlfix_noactor repeat, driven as
    a3_s5 drives its picks (same group, tag, job config, label rule, driver, seeds). Everything that makes the job id
    or the label is read from the stored a3_s5 manifest and the A3-fix protocol and must agree with the code; nothing
    here changes what `build` does. Picks within DUP_TOL of each other are one setup; the nearest a3_s5 setup is
    reported (a pick is driven even when it equals one: the job id then is the old one)."""
    from rlsetup.a2.joblist import make_spec
    ref, pf = load_protocol(ROOT / 'manifest.json'), load_protocol(FIX_SRC / 'protocol.json')
    rp, fp = ref['protocol'], pf['protocol']
    sources, base, _ = s1.load_sources()
    cfg = s1.scored_config(base, K_STAR, (K_STAR,))
    code = {'k_star': K_STAR, 'label_rule': s1.LABEL_RULE, 'base_config_sha256': s1.sha256_json(base),
            'job_config_sha256': s1.sha256_json(cfg), 'dup_tol': search.DUP_TOL}
    for k, v in code.items():
        if rp[k] != v:
            raise SystemExit(f'a3_s5 manifest and the code disagree on {k}')
    for k in ('k_star', 'label_rule', 'base_config_sha256', 'driver', 'dup_tol'):
        if fp[k] != rp[k]:
            raise SystemExit(f'a3_fix protocol and the a3_s5 manifest disagree on {k}')
    if fp['s4']['final_seeds'] != rp['final_seeds'] or tuple(rp['final_seeds']) != tuple(curves.FINAL_SEEDS):
        raise SystemExit('final seeds differ between the a3_fix protocol, the a3_s5 manifest and the code')
    if list(fp['methods']) != list(FIX_METHODS):
        raise SystemExit(f'a3_fix methods {fp["methods"]} != {list(FIX_METHODS)}')
    states, shas = load_states(FIX_METHODS, {m: FIX_SRC for m in FIX_METHODS})
    entries, nopick = [], []
    for m in FIX_METHODS:
        for r in range(search.N_REPEATS):
            x = states[(m, r)].info.get('final_pick')
            if x is None:
                nopick.append(s5.pick_name(m, r))
            else:
                entries.append({'name': s5.pick_name(m, r), 'role': 'pick', 'method': m, 'repeat': r,
                                'key': x['key'], 'in_search_mean_s': x['mean_s'], 'p': list(x['p']),
                                'physical': list(x['physical'])})
    setups, alias = s5.dedupe(entries, search.DUP_TOL)
    final_seeds = SMOKE_FIX_SEEDS if args.smoke else tuple(rp['final_seeds'])
    fsel = [s for s in setups if not args.smoke or s['name'] in SMOKE_FIX_PICKS]
    fspecs = [make_spec(s5.FINAL_GROUP, s['name'], s['physical'], seed, True, cfg,
                        {'rule': 'A3-fix S5: final pick of an A3-fix run on the final seeds', 'entries': s['entries']},
                        s5.FINAL_TAG) for s in fsel for seed in final_seeds]
    ids = [x['job_id'] for x in fspecs]
    if len(set(ids)) != len(ids):
        raise SystemExit('two A3-fix S5 jobs share a job id')
    old = rp['final_setups']
    near = {}
    for s in setups:
        d = [(float(np.linalg.norm(np.asarray(s['p']) - np.asarray(o['p']))), o['name']) for o in old]
        near[s['name']] = {'old_setup': min(d)[1], 'distance_p': min(d)[0]}
    protocol = {
        'stage': 'A3-fix S5' + (' smoke' if args.smoke else ''),
        'spec': 'docs/specs/A3_single_track_final.md "A3-fix" (S5 for the 10 picks) and §7.1',
        'k_star': K_STAR, 'label_rule': s1.LABEL_RULE, 'base_config_sha256': code['base_config_sha256'],
        'job_config_sha256': code['job_config_sha256'], 'driver': rp['driver'], 'rules': rp['rules'],
        'dup_tol': search.DUP_TOL, 'final_seeds': list(final_seeds),
        'reference_s5': {'root': str(ROOT), 'manifest_sha256': ref['manifest_sha256']},
        'methods': {m: str(FIX_SRC) for m in FIX_METHODS}, 'a3_fix_manifest': pf['manifest_sha256'],
        'a3_fix_states': shas, 'entries': [{k: v for k, v in e.items() if k not in ('p', 'physical')}
                                           for e in entries],
        'no_pick': nopick, 'final_setups': setups, 'alias': alias, 'nearest_a3_s5_setup': near,
        'smoke_subset': {'final_setups': list(SMOKE_FIX_PICKS)} if args.smoke else None,
        'counts': {'final_entries': len(entries), 'final_setups': len(setups),
                   'final_jobs_full': len(setups) * len(rp['final_seeds']), 'final_jobs': len(fspecs)}}
    return fspecs, [], protocol


def build_confirm(args):
    """(final specs, [], protocol) of the A3-confirm S5: lookup02 and native plus the final pick of every rlfix /
    rlfix_noactor / turbo repeat 5-9 of runs/a2_pilot/a3_confirm, on the fresh seeds 920-929, driven as a3_s5 drives its
    picks (same group, tag, job config, label rule, driver). Everything that makes the job id or the label is read from
    the stored a3_s5 manifest and the a3_confirm protocol and must agree with the code. Stops if a seed is not clear of
    the S5 seeds, of every search seed and (outside smoke) of every job directory of another root."""
    from rlsetup.a2.joblist import make_spec
    ref, pc = load_protocol(ROOT / 'manifest.json'), load_protocol(CONFIRM_SRC / 'protocol.json')
    pb = load_protocol(S4B / 'protocol.json')
    rp, cp = ref['protocol'], pc['protocol']
    sources, base, _ = s1.load_sources()
    cfg = s1.scored_config(base, K_STAR, (K_STAR,))
    code = {'k_star': K_STAR, 'label_rule': s1.LABEL_RULE, 'base_config_sha256': s1.sha256_json(base),
            'job_config_sha256': s1.sha256_json(cfg), 'dup_tol': search.DUP_TOL}
    for k, v in code.items():
        if rp[k] != v:
            raise SystemExit(f'a3_s5 manifest and the code disagree on {k}')
    for k in ('k_star', 'label_rule', 'base_config_sha256', 'driver', 'dup_tol'):
        if cp[k] != rp[k]:
            raise SystemExit(f'a3_confirm protocol and the a3_s5 manifest disagree on {k}')
    if cp['methods'] != list(search.CONFIRM_METHODS) or cp['repeats'] != list(search.CONFIRM_REPEATS):
        raise SystemExit(f'a3_confirm methods / repeats {cp["methods"]} / {cp["repeats"]} are not the pre-registered ones')
    if cp['confirm']['reserved_confirm_s5_seeds'] != list(search.CONFIRM_S5_SEEDS):
        raise SystemExit('a3_confirm protocol reserves other S5 seeds than the code')
    states, shas = load_states(search.CONFIRM_METHODS, {m: CONFIRM_SRC for m in search.CONFIRM_METHODS},
                               search.CONFIRM_REPEATS)
    final_seeds = SMOKE_CONFIRM_SEEDS if args.smoke else tuple(search.CONFIRM_S5_SEEDS)
    search_seeds = {e['seed'] for st in states.values() for e in st.evals}
    clash = search.seed_clashes(final_seeds, search_seeds | set(search.S5_SEEDS)) if not args.smoke else []
    if not args.smoke:
        clash += search.seed_clashes(final_seeds, search.used_job_seeds(OUT, skip_prefixes=('a3_s5confirm',)))
    if clash:
        raise SystemExit(f'A3-confirm S5 seeds are not fresh: {sorted(set(clash))[:6]}')
    refs = references(pb, sources)
    entries = [{'name': n, 'role': 'reference', 'p': refs[n]['p'], 'physical': refs[n]['physical']}
               for n in CONFIRM_REFS]
    nopick = []
    for m in search.CONFIRM_METHODS:
        for r in search.CONFIRM_REPEATS:
            x = states[(m, r)].info.get('final_pick')
            if x is None:
                nopick.append(s5.pick_name(m, r))
            else:
                entries.append({'name': s5.pick_name(m, r), 'role': 'pick', 'method': m, 'repeat': r, 'key': x['key'],
                                'in_search_mean_s': x['mean_s'], 'p': list(x['p']), 'physical': list(x['physical'])})
    setups, alias = s5.dedupe(entries, search.DUP_TOL)
    fsel = [s for s in setups if not args.smoke or s['name'] in SMOKE_CONFIRM_SETUPS]
    fspecs = [make_spec(s5.FINAL_GROUP, s['name'], s['physical'], seed, True, cfg,
                        {'rule': 'A3-confirm S5: reference or final pick of an A3-confirm run on the fresh seeds',
                         'entries': s['entries']}, s5.FINAL_TAG) for s in fsel for seed in final_seeds]
    ids = [x['job_id'] for x in fspecs]
    if len(set(ids)) != len(ids):
        raise SystemExit('two A3-confirm S5 jobs share a job id')
    protocol = {
        'stage': 'A3-confirm S5' + (' smoke' if args.smoke else ''),
        'spec': 'docs/specs/A3_single_track_final.md "A3-confirm"',
        'k_star': K_STAR, 'label_rule': s1.LABEL_RULE, 'base_config_sha256': code['base_config_sha256'],
        'job_config_sha256': code['job_config_sha256'], 'driver': rp['driver'], 'rules': rp['rules'],
        'dup_tol': search.DUP_TOL, 'final_seeds': list(final_seeds),
        'seed_rule': {'fresh_seeds': list(search.CONFIRM_S5_SEEDS), 'a3_s5_seeds': list(search.S5_SEEDS),
                      'env_span': search.ENV_SPAN, 'search_seed_range': [min(search_seeds), max(search_seeds)]},
        'reference_s5': {'root': str(ROOT), 'manifest_sha256': ref['manifest_sha256']},
        'methods': {m: str(CONFIRM_SRC) for m in search.CONFIRM_METHODS}, 'repeats': list(search.CONFIRM_REPEATS),
        'a3_confirm_manifest': pc['manifest_sha256'], 'a3_confirm_states': shas,
        'entries': [{k: v for k, v in e.items() if k not in ('p', 'physical')} for e in entries],
        'no_pick': nopick, 'final_setups': setups, 'alias': alias,
        'smoke_subset': {'final_setups': list(SMOKE_CONFIRM_SETUPS)} if args.smoke else None,
        'counts': {'final_entries': len(entries), 'final_setups': len(setups),
                   'final_jobs_full': len(setups) * len(search.CONFIRM_S5_SEEDS), 'final_jobs': len(fspecs)}}
    return fspecs, [], protocol


def provenance():
    from rlsetup.provenance import sha256_file
    return {**a2_pilot.provenance(), 'a3_s5_py_sha256': sha256_file(Path(__file__))}


def freeze(root, args):
    fspecs, cspecs, protocol = (build_confirm if confirm_of(args) else build_fix if args.fix else build)(args)
    now = a2_pilot.now()
    lf = s1.freeze_manifest(list_path(root, 's5_final'), fspecs, {'stage': protocol['stage'], 'list': 's5_final'},
                            provenance_fn=provenance, now=now)
    protocol['lists'] = {'s5_final': lf['manifest_sha256']}
    if 's5_curve' in lists_of(args):
        lc = s1.freeze_manifest(list_path(root, 's5_curve'), cspecs, {'stage': protocol['stage'], 'list': 's5_curve'},
                                provenance_fn=provenance, now=now)
        protocol['lists']['s5_curve'] = lc['manifest_sha256']
    m = s1.freeze_manifest(root / 'manifest.json', [], protocol, provenance_fn=provenance, now=now)
    return m, fspecs + cspecs


def cmd_plan_fix(args, m, specs):
    c = m['protocol']['counts']
    print(f"A3-fix S5-final: {c['final_entries']} picks -> {c['final_setups']} setups x "
          f"{len(m['protocol']['final_seeds'])} seeds; full = {c['final_jobs_full']} jobs "
          f"(~{c['final_jobs_full'] / S4_JOBS_PER_H:.1f} h at {S4_JOBS_PER_H} jobs/h). This root: {len(specs)} jobs. "
          f"manifest {m['manifest_sha256'][:16]} -> {root_of(args) / 'manifest.json'}")
    for s in m['protocol']['final_setups']:
        n = m['protocol']['nearest_a3_s5_setup'][s['name']]
        extra = [e for e in s['entries'] if e != s['name']]
        print(f"  final {s['name']:<22} nearest a3_s5 setup {n['old_setup']} ({n['distance_p']:.3f})"
              f"{' = ' + ', '.join(extra) if extra else ''}")
    print(f"  runs without a final pick: {m['protocol']['no_pick'] or 'none'}")


def cmd_plan_confirm(args, m, specs):
    c = m['protocol']['counts']
    print(f"A3-confirm S5-final: {c['final_entries']} entries -> {c['final_setups']} setups x "
          f"{len(m['protocol']['final_seeds'])} seeds {m['protocol']['final_seeds'][0]}-{m['protocol']['final_seeds'][-1]}; "
          f"full = {c['final_jobs_full']} jobs (~{c['final_jobs_full'] / S4_JOBS_PER_H:.1f} h at {S4_JOBS_PER_H} jobs/h). "
          f"This root: {len(specs)} jobs. manifest {m['manifest_sha256'][:16]} -> {root_of(args) / 'manifest.json'}")
    for s in m['protocol']['final_setups']:
        extra = [e for e in s['entries'] if e != s['name']]
        print(f"  final {s['name']:<22}{' = ' + ', '.join(extra) if extra else ''}")
    print(f"  runs without a final pick: {m['protocol']['no_pick'] or 'none'}")


def cmd_plan(args):
    root = root_of(args)
    m, specs = freeze(root, args)
    if confirm_of(args):
        return cmd_plan_confirm(args, m, specs)
    if args.fix:
        return cmd_plan_fix(args, m, specs)
    c = m['protocol']['counts']
    print(f"S5-final: {c['final_entries']} entries -> {c['final_setups']} setups; S5-curve: {c['curve_setups']} "
          f"setups. Full S5 = {c['final_jobs_full']} + {c['curve_jobs_full']} = "
          f"{c['final_jobs_full'] + c['curve_jobs_full']} jobs (~{(c['final_jobs_full'] + c['curve_jobs_full']) / S4_JOBS_PER_H:.1f} h "
          f"at {S4_JOBS_PER_H} jobs/h). This root: {len(specs)} jobs. manifest {m['manifest_sha256'][:16]} -> "
          f"{root / 'manifest.json'}")
    for s in m['protocol']['final_setups']:
        extra = [e for e in s['entries'] if e != s['name']]
        print(f"  final {s['name']:<16} {'= ' + ', '.join(extra) if extra else ''}")
    sub = m['protocol']['substituted_picks']
    nopick = [k for k, v in m['protocol']['handover'].items() if v[-1]['key'] is None]
    print(f'  runs without a final pick: {nopick or "none"}; substituted: {sub or "none"}')


# --- run -------------------------------------------------------------------------------------------------------------
def failures(root):
    """{job id: failed attempts} from the A2 scheduler's launch log (end events with ok false)."""
    out = {}
    for e in read_jsonl(root / 'launch_log.jsonl'):
        if e.get('event') == 'end' and not e.get('ok'):
            out[e['job']] = out.get(e['job'], 0) + 1
    return out


def job_state(root, specs):
    fl = failures(root)
    st = {}
    for s in specs:
        if a2_pilot.done(root, s):
            st[s['job_id']] = 'done'
        elif fl.get(s['job_id'], 0) >= MAX_ATTEMPTS:
            st[s['job_id']] = 'failed'
        else:
            st[s['job_id']] = 'pending'
    return st


def cmd_run(args):
    root = root_of(args)
    if not (root / 'manifest.json').exists():
        raise SystemExit(f'{root / "manifest.json"} missing: run `plan` first')
    m, specs = freeze(root, args)                         # re-built from the S4 states and verified, never rewritten
    lists = [list_path(root, n) for n in lists_of(args)]
    for attempt in range(1, MAX_ATTEMPTS + 2):
        st = job_state(root, specs)
        todo = [s['job_id'] for s in specs if st[s['job_id']] == 'pending']
        if not todo:
            break
        print(f'attempt {attempt}: {len(todo)} jobs to run (manifest {m["manifest_sha256"][:12]})')
        try:
            a2_pilot.cmd_run(argparse.Namespace(root=str(root), list=lists, only=todo, procs=args.procs,
                                                procs_max=args.procs_max, smoke=False))
        except SystemExit as e:
            print(f'attempt {attempt}: {e}')
    cmd_status(args)


def cmd_status(args):
    root = root_of(args)
    for n in lists_of(args):
        lst = read_json(list_path(root, n))
        if lst is None:
            print(f'{n}: no list (run plan)')
            continue
        st = job_state(root, lst['jobs'])
        c = {k: sum(v == k for v in st.values()) for k in ('done', 'pending', 'failed')}
        print(f"{n}: {lst['n_jobs']} jobs, {c['done']} done, {c['pending']} pending, {c['failed']} failed "
              f"(~{c['pending'] / S4_JOBS_PER_H:.1f} h left at {S4_JOBS_PER_H} jobs/h)")


# --- analyse ---------------------------------------------------------------------------------------------------------
def collect(root, manifest):
    """labels {setup: {seed: label}}, meta {setup: {seed: {...}}}, job status counts, pending {setup: {seeds}}."""
    labels, meta, counts, pending = {}, {}, {'done': 0, 'pending': 0, 'failed': 0}, {}
    for n in manifest['protocol']['lists']:                # s5_final, s5_curve (A3-fix root: s5_final only)
        lst = read_json(list_path(root, n))
        st = job_state(root, lst['jobs'])
        for s in lst['jobs']:
            counts[st[s['job_id']]] += 1
            if st[s['job_id']] == 'pending':
                pending.setdefault(s['name'], set()).add(s['seed'])
                continue
            r = read_json(a2_pilot.job_dir(root, s) / 'result.json')
            r = r if r is not None and r.get('job') == s['job_id'] else None
            lab, clean = search.label_of(r, K_STAR)
            labels.setdefault(s['name'], {})[s['seed']] = lab
            snap = next((x for x in (r or {}).get('snapshots', []) if int(x['step']) == K_STAR), None)
            if snap is not None:
                rep = snap['report']
                meta.setdefault(s['name'], {})[s['seed']] = {
                    'n_clean': snap['label']['n_clean'], 'attempts': snap['label']['attempts'],
                    'det_full': rep['n_flying'] >= rep['n_flying_expected'], 'det_mean_s': rep['mean_flying_s']}
    return labels, meta, counts, pending


def fmt(x, d=3):
    return '-' if x is None else (f'{x:.{d}f}' if isinstance(x, float) else str(x))


def text_table(res, counts):
    L = [f"A3 S5 analysis  (jobs: {counts['done']} done, {counts['pending']} pending, {counts['failed']} failed"
         f"{'' if counts['pending'] == 0 else '; INCOMPLETE'})",
         f"bar {res['rules']['bar_s']} s vs lookup02, delta {res['rules']['delta_s']} s; g > 0 = faster than lookup02"]
    L.append('\nper run: g vs lookup02 [s] at n (fresh seeds; * = reached), N_bar')
    for k, v in res['runs'].items():
        cells = ' '.join(f"{p['n']}:{fmt(p['g_ref'] and p['g_ref']['mean_s'], 2)}{'*' if p['reach']['reached'] else ''}"
                         for p in v['points'])
        L.append(f'  {k:<9} {cells}  N_bar {fmt(v["n_bar"])}')
    L.append('\nN_bar per method: values / median / ERT')
    for m, s in res['n_bar_summary'].items():
        L.append(f"  {m:<7} {s['n_bar']}  median {s['median']}  ERT {fmt(s['ert'], 1)}")
    L.append('\nclaim "RL (N*) needs fewer driven setups than X" (>= %d of 5):' % res['rules']['claim_min_repeats'])
    for x, c in res['claims'].items():
        L.append(f"  vs {x:<7} lower {c['rl_lower']} higher {c['rl_higher']} tie {c['ties']} undetermined "
                 f"{c['undetermined']} -> {'CLAIM' if c['claim'] else 'no claim'} (sign p {fmt(c['sign_test_p'])})")
    L.append('\ncontrasts d = label(X pick) - label(RL pick) [s] per repeat; mean, 95 % CI, one-sided 95 % LB (df 4)')
    for x, c in res['contrasts'].items():
        per = ' '.join(fmt(p['d'] and p['d']['mean_s'], 2) for p in c['per_repeat'])
        L.append(f"  {x:<13} [{per}] mean {fmt(c['mean_s'])} CI {[round(v, 3) if v is not None else None for v in c['ci95_s']]} "
                 f"LB {fmt(c['lower95_one_sided_s'])}{'' if c['all_reliable'] else ' (unreliable/missing pick)'}")
    ga, gb = res['gates']['a_vs_cmaes'], res['gates']['b_bar']
    L.append(f"\n(a) vs CMA-ES: LB {fmt(ga['lower95_one_sided_s'])} > -{ga['delta_s']}: matches {ga['matches']}, "
             f"beats {ga['beats']}")
    L.append(f"(b) bar: g_r {[fmt(p['g'] and p['g']['mean_s'], 2) for p in gb['per_repeat']]} mean {fmt(gb['mean_g_s'])} "
             f"CI {gb['ci95_s']} at bar {gb['n_repeats_at_bar']}/5 -> {gb['passes']}")
    L.append(f"SUCCESS (a matches and b): {res['gates']['success']}")
    L.append(f"\nzero-driven ({len(res['final_seeds'])} seeds): g vs lookup02 / vs native [s], reached")
    for z, v in res['zero_driven'].items():
        L.append(f"  {z:<10} {fmt(v['g_ref']['mean_s'])} / {fmt(v['g_native']['mean_s'])}  {v['reach']['reached']}")
    L.append('\nS5-final setups: mean [s], labelled seeds, clean rate, det full laps')
    for n, r in res['final_setups'].items():
        L.append(f"  {n:<16} {fmt(r['mean_s'])} {r['n_labelled']}/{len(res['final_seeds'])} "
                 f"{fmt(r['clean_rate'], 2)} det {r['det_full']}/{r['n_results']}{' UNRELIABLE' if r['unreliable'] else ''}{f" ({r['n_pending']} pending)" if r['n_pending'] else ''}")
    return '\n'.join(L) + '\n'


def analyse_fix(args, m, labels, meta, counts, pending):
    """Per A3-fix pick (S5-final setup): mean label, labelled seeds, clean rate, det full laps (s5.setup_row, as in the
    a3_s5 analysis) and the paired gap g = label(ref) - label(pick) [s] against lookup02 and native from the STORED
    a3_s5 labels (same seeds; > 0 = pick faster). A3-confirm (--confirm): lookup02 and native are setups of this root
    on the same fresh seeds (named through the alias map). Fastest-lap metric and the S4b comparison:
    a3_s5_compare.py / a3_confirm_compare.py."""
    P, seeds = m['protocol'], tuple(m['protocol']['final_seeds'])
    if confirm_of(args):
        old_labels = {n: labels.get(P['alias'][n], {}) for n in CONFIRM_REFS}
    else:
        old_labels = collect(ROOT, load_protocol(ROOT / 'manifest.json'))[0]
    only = (P.get('smoke_subset') or {}).get('final_setups')
    rows = {}
    for s in P['final_setups']:
        n = s['name']
        if only and n not in only:
            continue
        row = s5.setup_row(labels.get(n, {}), meta.get(n, {}), seeds, pending.get(n, ()))
        row['entries'] = s['entries']
        row['g_lookup02'] = s5.paired(old_labels.get(s5.BAR_REF, {}), labels.get(n, {}), seeds)
        row['g_native'] = s5.paired(old_labels.get(s5.NATIVE, {}), labels.get(n, {}), seeds)
        rows[n] = row
    return {'rules': P['rules'], 'final_seeds': list(seeds), 'final_setups': rows, 'alias': P['alias'],
            'ref_source': 'this root' if confirm_of(args) else 'stored a3_s5'}


def text_table_fix(res, counts):
    L = [f"{'A3-confirm' if res.get('ref_source') == 'this root' else 'A3-fix'} S5 analysis  (jobs: {counts['done']} done, {counts['pending']} pending, {counts['failed']} failed"
         f"{'' if counts['pending'] == 0 else '; INCOMPLETE'})",
         f"pre-registered label (mean of 7 clean stochastic laps, K*); g = {res.get('ref_source', 'stored a3_s5')} "
         'label(ref) - label(pick), > 0 = faster than ref']
    L.append('pick: mean [s], labelled/seeds, clean rate, det full | g vs lookup02 [s] (pairs) | g vs native [s]')
    for n, r in res['final_setups'].items():
        g, gn = r['g_lookup02'], r['g_native']
        pend = f" ({r['n_pending']} pending)" if r['n_pending'] else ''
        L.append(f"  {n:<22} {fmt(r['mean_s'])} {r['n_labelled']}/{len(res['final_seeds'])} {fmt(r['clean_rate'], 2)} "
                 f"det {r['det_full']}/{r['n_results']} | {fmt(g['mean_s'], 2)} ({g['n_pairs']}) | "
                 f"{fmt(gn['mean_s'], 2)}{' UNRELIABLE' if r['unreliable'] else ''}{pend}")
    return '\n'.join(L) + '\n'


def cmd_analyse(args):
    root = root_of(args)
    m = load_protocol(root / 'manifest.json')
    labels, meta, counts, pending = collect(root, m)
    if args.fix or confirm_of(args):
        res = analyse_fix(args, m, labels, meta, counts, pending)
        res.update(manifest_sha256=m['manifest_sha256'], jobs=counts, complete=counts['pending'] == 0,
                   created_utc=a2_pilot.now(), provenance=provenance())
        write_json(root / 'analysis.json', res)
        txt = text_table_fix(res, counts)
        (root / 'analysis.txt').write_text(txt)
        print(txt + f'-> {root / "analysis.json"}')
        return
    res = s5.analyse(m['protocol'], labels, meta, search.N_REPEATS, pending)
    res.update(manifest_sha256=m['manifest_sha256'], jobs=counts, complete=counts['pending'] == 0,
               created_utc=a2_pilot.now(), provenance=provenance())
    write_json(root / 'analysis.json', res)
    txt = text_table(res, counts)
    (root / 'analysis.txt').write_text(txt)
    print(txt + f'-> {root / "analysis.json"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('plan', 'run', 'status', 'analyse'))
    ap.add_argument('--root')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--fix', action='store_true', help='A3-fix re-test: the 10 rlfix / rlfix_noactor picks')
    ap.add_argument('--confirm', action='store_true', help='A3-confirm re-test: 15 picks + lookup02, native on 920-929')
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--procs-max', type=int, default=8)
    ap.add_argument('--qsscma-missing-pick', choices=('none', 'qss-rank1'), default='none')
    args = ap.parse_args()
    if args.fix and args.confirm:
        ap.error('--fix and --confirm are exclusive')
    {'plan': cmd_plan, 'run': cmd_run, 'status': cmd_status, 'analyse': cmd_analyse}[args.cmd](args)


if __name__ == '__main__':
    main()
