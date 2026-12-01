"""A3 S5 (rlsetup/a3/s5.py, scripts/a3_s5.py): S5-final / S5-curve list building from S4 run states, de-duplication
within DUP_TOL, curve-final cache sharing, seed pairing, reach rule / N_bar per run, the claim rule and the §7.5
gates. Synthetic states and labels only; nothing is driven."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import pytest

from rlsetup.a3 import s1, s5, search, curves

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

D = 15
FS, CS = curves.FINAL_SEEDS, curves.CURVE_SEEDS
NREP = 2


def pt(i, scale=.5):
    p = np.zeros(D)
    p[i % D] = scale * (1 if i < D else -1)
    return p.tolist()


REFS = {n: {'p': pt(i), 'physical': pt(i)} for i, n in enumerate(s5.REFERENCES + s5.ZERO)}
LOOKUPS = [REFS['lookup01']['p'], REFS['lookup02']['p']] + [pt(i, .3) for i in range(2, 8)]


def ev(j, p, label):
    from rlsetup.a2.labels import setup_key
    return {'j': j, 'key': setup_key(p), 'p': list(p), 'physical': list(p), 'label_s': label, 'seed': 1000 + j,
            'batch': j // 8 + 1}


def batch1(r):
    """lookup02 is the best of batch 1 in every repeat -> H(8) = lookup02 (an S5-final reference)."""
    return [ev(j, LOOKUPS[j], 86.6 if j == 1 else 86.9 + .01 * j + .01 * r) for j in range(8)]


def driven_state(m, r, path):
    """path: [(p, label)] for j = 8..47 (one label each); final pick = the last setup of the path."""
    evals = batch1(r) + [ev(8 + i, p, lab) for i, (p, lab) in enumerate(path)]
    st = search.RunState(m, r, search.B, evals, {str(b): {'done': True} for b in range(1, 7)})
    fs = search.setup_stats(evals)[evals[-1]['key']]
    st.info['final_pick'] = {k: fs[k] for k in ('key', 'p', 'physical', 'mean_s', 'labels')}
    if m == 'rl':
        st.info['production'] = {'p': fs['p'], 'physical': fs['physical']}         # = the pick -> aliased
    return st


def qss_state(r, pick=True):
    a, b = pt(3, .9), pt(4, .9)
    evals = batch1(r) + [ev(8, a, 88.6), ev(9, a, 88.7 if pick else None), ev(10, b, None), ev(11, b, 88.8)]
    st = search.RunState('qsscma', r, search.QSSCMA_B, evals, {'1': {'done': True}, '2': {'done': True}})
    if pick:
        fs = search.setup_stats(evals)[evals[8]['key']]
        st.info['final_pick'] = {k: fs[k] for k in ('key', 'p', 'physical', 'mean_s', 'labels')}
    else:
        st.info['final_pick'] = None
    return st


def states():
    x = pt(5, .7)                                      # the shared fast setup: H(16) of rl r0 and r1
    y = (np.asarray(REFS['pert4']['p']) + .005).tolist()   # within DUP_TOL of pert4
    out = {}
    for r in range(NREP):
        out[('rl', r)] = driven_state('rl', r, [(x, 86.0)] + [(pt(6 + j % 3, .2 + .01 * j), 87.5) for j in range(38)]
                                      + [(x, 86.1)])
        out[('cmaes', r)] = driven_state('cmaes', r, [(pt(9, .6), 87.5)] * 39 + [(y, 86.2)])
        out[('turbo', r)] = driven_state('turbo', r, [(pt(10, .6 + .05 * r), 86.2)] + [(pt(12, .6), 87.5)] * 38
                                         + [(pt(11, .6), 86.3)])
        out[('qsscma', r)] = qss_state(r, pick=(r == 0))
    return out


def manifest_protocol(pl):
    from rlsetup.a2.labels import setup_key
    for c in pl['curve_setups']:
        c['name'] = f"x{setup_key(c['physical'])}"
    return {'rules': {'bar_s': curves.BAR_S, 'delta_s': curves.DELTA_S, 'claim_min_repeats': curves.CLAIM_MIN_REPEATS},
            'final_seeds': list(FS), 'curve_seeds': list(CS), 'alias': pl['alias'],
            'final_setups': pl['final_setups'], 'curve_setups': pl['curve_setups'],
            'curve_map': {s5.map_key(k): list(v) for k, v in pl['curve_map'].items()},
            'handover': {f'{m}|{r}': [{k: x[k] for k in ('n', 'key', 'in_search_mean_s')} for x in v]
                         for (m, r), v in pl['handover'].items()}}


def lab(mean, seeds, sd=.05, seed=0):
    rng = np.random.default_rng(seed)
    return {s: float(mean + sd * rng.standard_normal()) for s in seeds}


# --- list building -------------------------------------------------------------------------------------------------
def test_dedupe_keeps_first_and_maps_nearest():
    e = [{'name': 'a', 'p': [0.] * D, 'physical': [0.] * D},
         {'name': 'b', 'p': [.03] + [0.] * (D - 1), 'physical': [1.] * D},
         {'name': 'c', 'p': [.01] + [0.] * (D - 1), 'physical': [2.] * D},
         {'name': 'd', 'p': [.025] + [0.] * (D - 1), 'physical': [3.] * D}]
    setups, alias = s5.dedupe(e, tol=.02)
    assert [s['name'] for s in setups] == ['a', 'b']
    assert alias == {'a': 'a', 'b': 'b', 'c': 'a', 'd': 'b'}              # d: nearest (0.005 to b, 0.025 to a)
    assert setups[0]['physical'] == [0.] * D and setups[0]['entries'] == ['a', 'c']


def test_final_entries_order_and_count():
    pl = s5.plan(REFS, REFS, states())
    names = [e['name'] for e in pl['entries']]
    assert names[:8] == list(s5.REFERENCES + s5.ZERO)
    picks = [n for n in names if n.startswith('pick_')]
    assert picks == [f'pick_{m}_r{r}' for m in s5.METHODS for r in range(NREP) if not (m == 'qsscma' and r == 1)]
    assert [n for n in names if n.startswith('prod_')] == ['prod_rl_r0', 'prod_rl_r1']
    # production = pick -> one setup; cmaes pick within DUP_TOL of pert4 -> pert4; rl r0/r1 picks are the same x
    assert pl['alias']['prod_rl_r0'] == pl['alias']['pick_rl_r0'] == 'pick_rl_r0'
    assert pl['alias']['pick_rl_r1'] == 'pick_rl_r0'
    assert pl['alias']['pick_cmaes_r0'] == pl['alias']['pick_cmaes_r1'] == 'pert4'
    finals = [s['name'] for s in pl['final_setups']]
    assert len(finals) == len(set(finals)) and 'pick_cmaes_r0' not in finals


def test_curve_map_shares_jobs_with_finals():
    pl = s5.plan(REFS, REFS, states())
    cm = pl['curve_map']
    for m in s5.METHODS:
        for r in range(NREP):
            assert cm[(m, r, 8)] == ('final', 'lookup02')                    # H(8) = lookup02 for every run
    assert cm[('rl', 0, 16)] == ('final', 'pick_rl_r0')                      # H(16) = x = the rl pick
    assert cm[('rl', 0, 48)] == ('final', 'pick_rl_r0')
    assert cm[('cmaes', 1, 48)] == ('final', 'pert4')
    assert cm[('qsscma', 0, 16)] == ('final', 'pick_qsscma_r0')
    assert ('qsscma', 1, 16) not in cm                                       # no pick by the §5 rule
    # turbo H(16) differs per repeat (0.6 / 0.65 on knob 10): two curve setups, each used at n = 16..40
    kinds = {cm[('turbo', r, n)] for r in range(NREP) for n in (16, 24, 32, 40)}
    assert all(k[0] == 'curve' for k in kinds) and len(kinds) == 2
    uses = {i: s['uses'] for i, s in enumerate(pl['curve_setups'])}
    assert sorted(len(u) for i, u in uses.items() if ('curve', i) in kinds) == [4, 4]


def test_missing_pick_substitution():
    st = states()
    e = st[('qsscma', 1)].evals[10]
    sub = {('qsscma', 1): {'key': e['key'], 'p': e['p'], 'physical': e['physical']}}
    pl = s5.plan(REFS, REFS, st, missing_pick=sub)
    assert 'pick_qsscma_r1' in pl['alias']
    assert pl['curve_map'][('qsscma', 1, 16)] == ('final', pl['alias']['pick_qsscma_r1'])


# --- pairing and the reach rule ----------------------------------------------------------------------------------------
def test_paired_uses_common_labelled_seeds_only():
    ref = {900: 86.6, 901: 86.7, 902: None, 903: 86.5}
    h = {900: 86.1, 901: 86.3, 902: 86.0, 904: 85.0}
    g = s5.paired(ref, h, (900, 901, 902, 903, 904))
    assert g['n_pairs'] == 2 and g['mean_s'] == pytest.approx(.45)
    assert g['pct'] == pytest.approx(100 * .45 / 86.65)
    assert g['ci95_s'][0] < g['mean_s'] < g['ci95_s'][1]


def test_run_points_seed_sets_and_winners_curse():
    pl = s5.plan(REFS, REFS, states())
    P = manifest_protocol(pl)
    cmap = {s5.unmap_key(k): tuple(v) for k, v in P['curve_map'].items()}
    labels = {'lookup02': lab(86.6, FS), 'native': lab(87.0, FS, seed=1), 'pick_rl_r0': lab(86.1, FS, seed=2)}
    labels['pick_rl_r0'][905] = None                                         # 1 of 10 unlabelled: still reliable
    pts = s5.run_points('rl', 0, cmap, [c['name'] for c in P['curve_setups']], labels, P['handover']['rl|0'],
                        FS, CS, curves.BAR_S)
    by = {p['n']: p for p in pts}
    assert by[16]['setup'] == 'pick_rl_r0' and by[16]['n_seeds'] == 10
    assert by[16]['reach']['reached'] and by[16]['g_ref']['n_pairs'] == 9
    assert by[8]['setup'] == 'lookup02' and not by[8]['reach']['reached']   # g = 0 vs itself
    assert by[16]['winners_curse_s'] == pytest.approx(86.0 - np.mean([v for v in labels['pick_rl_r0'].values()
                                                                       if v is not None]))
    # a curve setup reads the 4 curve seeds only
    cname = next(c['name'] for i, c in enumerate(P['curve_setups']) if cmap[('turbo', 0, 16)] == ('curve', i))
    labels[cname] = lab(86.0, CS, seed=3)
    tp = {p['n']: p for p in s5.run_points('turbo', 0, cmap, [c['name'] for c in P['curve_setups']], labels,
                                           P['handover']['turbo|0'], FS, CS, curves.BAR_S)}
    assert tp[16]['n_seeds'] == 4 and tp[16]['g_ref']['n_pairs'] == 4 and tp[16]['reach']['reached']


def test_analyse_n_bar_claim_and_gates():
    pl = s5.plan(REFS, REFS, states())
    P = manifest_protocol(pl)
    cmap = {s5.unmap_key(k): tuple(v) for k, v in P['curve_map'].items()}
    labels = {n: lab(86.9, FS, seed=i) for i, n in enumerate(s['name'] for s in P['final_setups'])}
    labels.update({'lookup02': lab(86.6, FS, seed=50), 'native': lab(87.0, FS, seed=51),
                   'pick_rl_r0': lab(86.0, FS, seed=52), 'pert4': lab(86.3, FS, seed=53)})
    for i, c in enumerate(P['curve_setups']):
        labels[c['name']] = lab(86.0, CS, seed=60 + i)                       # turbo H(16..40): fast
    labels['pick_turbo_r0'] = lab(86.0, FS, seed=70)
    labels['pick_turbo_r1'] = lab(86.0, FS, seed=71)
    res = s5.analyse(P, labels, {}, NREP)
    assert res['runs']['rl|0']['n_bar'] == 16 and res['runs']['rl|1']['n_bar'] == 16
    assert res['runs']['cmaes|0']['n_bar'] is None                           # pert4 86.3: g 0.3 < 0.40
    assert res['runs']['turbo|0']['n_bar'] == 16
    assert res['runs']['qsscma|1']['n_bar'] is None and res['runs']['qsscma|0']['n_bar'] is None
    assert res['n_star_rl'] == [16, 16]                                      # z_rl at 86.9 does not pass
    c = res['claims']['cmaes']
    assert c['per_repeat'] == ['lower', 'lower'] and c['claim'] is False     # 2 < CLAIM_MIN_REPEATS = 3
    assert res['claims']['turbo']['per_repeat'] == ['tie', 'tie']
    assert res['claims']['qsscma']['per_repeat'] == ['lower', 'lower']        # 16 vs '> 16'
    d = res['contrasts']['cmaes']
    assert [p['d']['mean_s'] for p in d['per_repeat']] == pytest.approx([.3, .3], abs=.1)
    assert res['gates']['a_vs_cmaes']['beats'] and res['gates']['b_bar']['n_repeats_at_bar'] == 2
    assert res['gates']['b_bar']['passes'] is False                          # 2 of 2 < B_MIN_REPEATS = 3
    labels['z_rl'] = lab(86.0, FS, seed=80)
    res = s5.analyse(P, labels, {}, NREP)
    assert res['zero_driven']['z_rl']['reach']['reached'] and res['n_star_rl'] == [0, 0]
    assert res['claims']['turbo']['per_repeat'] == ['lower', 'lower']
    json.dumps(res)


# --- small rules --------------------------------------------------------------------------------------------------------
def test_compare_n_with_censoring():
    assert s5.compare_n(16, 24, 48, 48) == 'lower'
    assert s5.compare_n(None, None, 48, 48) == 'tie'                         # two 'not reached' are a tie
    assert s5.compare_n(40, None, 48, 48) == 'lower'
    assert s5.compare_n(None, 40, 48, 48) == 'higher'
    assert s5.compare_n(24, None, 48, 16) == 'undetermined'                  # 24 vs '> 16'
    assert s5.compare_n(8, None, 48, 16) == 'lower'
    assert s5.compare_n(None, None, 48, 16) == 'undetermined'
    assert s5.sign_test_p(5, 0) == pytest.approx(1 / 32)


def test_claim_three_of_five():
    c = s5.claim([8, 16, 48, None, 24], [16, 24, 24, None, 16], 'cmaes', 3)
    assert (c['rl_lower'], c['rl_higher'], c['ties']) == (2, 2, 1) and not c['claim']
    c = s5.claim([8, 16, 16, None, 24], [16, 24, 24, None, 16], 'cmaes', 3)
    assert c['rl_lower'] == 3 and c['claim']                                 # losses elsewhere are allowed


def test_method_summary_median_and_ert():
    s = s5.method_summary('rl', {0: 16, 1: None, 2: 24, 3: None, 4: 48}, 5)
    assert s['median'] == 48 and s['n_reached'] == 3
    assert s['ert'] == pytest.approx((16 + 48 + 24 + 48 + 48) / 3)
    assert s['share_reached_by_n'][24] == pytest.approx(.4)
    s = s5.method_summary('qsscma', {0: 8, 1: None, 2: None, 3: None, 4: 16}, 5)
    assert s['median'] == '> 16' and s['ert'] == pytest.approx((8 + 16 * 3 + 16) / 2)


def test_setup_row_and_unreliable_pick_fails_its_repeat():
    labels = lab(86.0, FS)
    labels[900] = labels[901] = None
    row = s5.setup_row(labels, {}, FS)
    assert row['unreliable'] and row['n_unlabelled'] == 2 and row['n_labelled'] == 8
    assert not s5.setup_row({**labels, 900: 86.0}, {}, FS)['unreliable']
    L = {'lookup02': lab(86.6, FS), 'a': labels, 'b': lab(86.0, FS, seed=5), 'c': lab(86.0, FS, seed=6)}
    unrel = {'a': True, 'b': False, 'c': False, 'lookup02': False}
    g = s5.bar_gate(lambda r: 'abc'[r], L, FS, unrel, 3, .40, min_repeats=3)
    assert [p['passes_repeat'] for p in g['per_repeat']] == [False, True, True] and not g['passes']
    assert s5.bar_gate(lambda r: 'bc'[r], L, FS, unrel, 2, .40, min_repeats=2)['passes']


def test_retry_ledger(tmp_path):
    import a3_s5
    import a2_pilot
    specs = [{'job_id': j, 'group': 'g', 'name': 'n', 'seed': 900} for j in ('aaa', 'bbb', 'ccc')]
    (tmp_path / 'launch_log.jsonl').write_text('\n'.join(json.dumps(x) for x in (
        {'event': 'end', 'job': 'aaa', 'ok': False}, {'event': 'end', 'job': 'aaa', 'ok': False},
        {'event': 'end', 'job': 'bbb', 'ok': False}, {'event': 'start', 'job': 'ccc'})) + '\n')
    d = a2_pilot.job_dir(tmp_path, specs[2])
    d.mkdir(parents=True)
    (d / 'result.json').write_text(json.dumps({'job': 'ccc'}))
    assert a3_s5.job_state(tmp_path, specs) == {'aaa': 'failed', 'bbb': 'pending', 'ccc': 'done'}


# --- A3-fix re-test (scripts/a3_s5.py --fix) -------------------------------------------------------------------------
def _args(fix, smoke=False, root=None):
    import argparse
    return argparse.Namespace(root=root, smoke=smoke, fix=fix, qsscma_missing_pick='none')


def test_fix_roots_and_lists_leave_the_old_ones_alone():
    import a3_s5
    assert a3_s5.root_of(_args(False)) == a3_s5.ROOT and a3_s5.root_of(_args(False, True)) == a3_s5.SMOKE_ROOT
    assert a3_s5.root_of(_args(True)).name == 'a3_s5fix' and a3_s5.root_of(_args(True, True)).name == 'a3_s5fix_smoke'
    assert a3_s5.root_of(_args(True, root='/x')) == Path('/x')
    assert a3_s5.lists_of(_args(False)) == ('s5_final', 's5_curve') and a3_s5.lists_of(_args(True)) == ('s5_final',)


def _fake_root(root, setups, seeds, label_of, group='a3s5f'):
    """A manifest with an s5_final list and one result per (setup, seed): label_of(setup, seed) or None (unreliable)."""
    import a2_pilot
    from rlsetup.a3 import s1
    specs = [{'job_id': f'{n}{s}', 'group': group, 'name': n, 'seed': s} for n in setups for s in seeds]
    (root / 'lists').mkdir(parents=True)
    (root / 'lists' / 's5_final.json').write_text(json.dumps({'jobs': specs, 'n_jobs': len(specs)}))
    P = {'lists': {'s5_final': 'x'}, 'final_seeds': list(seeds), 'rules': {'bar_s': .4},
         'final_setups': [{'name': n, 'entries': [n]} for n in setups], 'alias': {n: n for n in setups}}
    (root / 'manifest.json').write_text(json.dumps({'jobs': [], 'protocol': P, 'manifest_sha256':
                                                    s1.manifest_sha256([], P)}))
    for sp in specs:
        lab = label_of(sp['name'], sp['seed'])
        d = a2_pilot.job_dir(root, sp)
        d.mkdir(parents=True)
        snap = {'step': 10000, 'label': {'reliable': lab is not None, 'mean7_s': lab, 'n_clean': 7 if lab else 3,
                                         'attempts': 7 if lab else 30},
                'report': {'n_flying': 5, 'n_flying_expected': 5, 'mean_flying_s': 84.0}}
        (d / 'result.json').write_text(json.dumps({'job': sp['job_id'], 'status': 'scored', 'snapshots': [snap]}))
    return json.loads((root / 'manifest.json').read_text())


def test_collect_and_analyse_fix_read_one_list_and_pair_with_the_stored_labels(tmp_path, monkeypatch):
    import a3_s5
    seeds = tuple(FS)
    old = tmp_path / 'old'
    _fake_root(old, ('lookup02', 'native'), seeds, lambda n, s: 86.6 if n == 'lookup02' else 86.9)
    fix = tmp_path / 'fix'
    m = _fake_root(fix, ('pick_rlfix_r0', 'pick_rlfix_r1'), seeds,
                   lambda n, s: (86.3 + .001 * (s - 900)) if n.endswith('r0') else (None if s < 903 else 86.0))
    monkeypatch.setattr(a3_s5, 'ROOT', old)
    labels, meta, counts, pending = a3_s5.collect(fix, m)
    assert counts == {'done': 20, 'pending': 0, 'failed': 0} and not pending
    assert labels['pick_rlfix_r1'][900] is None and labels['pick_rlfix_r1'][909] == 86.0
    res = a3_s5.analyse_fix(_args(True), m, labels, meta, counts, pending)
    r0, r1 = res['final_setups']['pick_rlfix_r0'], res['final_setups']['pick_rlfix_r1']
    assert not r0['unreliable'] and r0['n_labelled'] == 10 and r0['g_lookup02']['n_pairs'] == 10
    assert r0['g_lookup02']['mean_s'] == pytest.approx(86.6 - 86.3045, abs=1e-9)
    assert r0['g_native']['mean_s'] == pytest.approx(86.9 - 86.3045, abs=1e-9)
    assert r1['unreliable'] and r1['n_unlabelled'] == 3 and r1['g_lookup02']['n_pairs'] == 7
    assert 'UNRELIABLE' in a3_s5.text_table_fix(res, counts)


def _can_build():
    """The stored roots exist and the sf70h_f1 car is importable (PYTHONPATH=<ocd_first_lap-f1>:. ), as in S5."""
    root = Path(__file__).resolve().parents[1] / 'runs/a2_pilot'
    try:
        from ocd_lap import cars
        return (root / 'a3_fix/protocol.json').exists() and (root / 'a3_s5/manifest.json').exists() \
            and 'sf70h_f1' in cars.CARS
    except Exception:
        return False


needs_runs = pytest.mark.skipif(not _can_build(), reason='needs the stored a3_s5 / a3_fix roots and the sf70h_f1 car '
                                                         '(run with PYTHONPATH=<ocd_first_lap-f1>:.)')


@needs_runs
def test_build_fix_is_the_s5_final_protocol_on_the_ten_picks():
    """Same group, tag, job config and seeds as the stored a3_s5 S5-final jobs; 10 picks x 10 seeds; picks within
    DUP_TOL would be one setup (aliased)."""
    import a3_s5
    fspecs, cspecs, P = a3_s5.build_fix(_args(True))
    old = json.loads((a3_s5.ROOT / 'lists/s5_final.json').read_text())['jobs']
    assert cspecs == [] and len(fspecs) == 100 and len({x['job_id'] for x in fspecs}) == 100
    assert {x['group'] for x in fspecs} == {x['group'] for x in old} == {s5.FINAL_GROUP}
    assert {x['tag'] for x in fspecs} == {x['tag'] for x in old} == {s5.FINAL_TAG}
    assert all(json.loads(json.dumps(x['config'])) == old[0]['config'] and x['finetune'] for x in fspecs)
    assert sorted({x['seed'] for x in fspecs}) == list(range(900, 910))
    assert {x['name'] for x in fspecs} == {f'pick_{m}_r{r}' for m in a3_s5.FIX_METHODS for r in range(5)}
    assert P['no_pick'] == [] and P['counts']['final_jobs'] == 100
    sm, _, Ps = a3_s5.build_fix(_args(True, smoke=True))
    assert [x['name'] for x in sm] == ['pick_rlfix_r0'] * 2 and [x['seed'] for x in sm] == [800, 801]


@needs_runs
def test_old_s5_plan_still_reproduces_the_stored_manifest(tmp_path):
    """The --fix extension must not change what the old plan builds (same manifest hash as the stored a3_s5)."""
    import a3_s5
    stored = json.loads((a3_s5.ROOT / 'manifest.json').read_text())
    m, _ = a3_s5.freeze(tmp_path, _args(False))
    assert s1.same_manifest(stored, m) and m['protocol']['lists'] == stored['protocol']['lists']      # same hash, or only paths differ
