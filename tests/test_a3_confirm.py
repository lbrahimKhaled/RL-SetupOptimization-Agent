"""A3-confirm (spec "A3-confirm"): the new repeats 5-9, the fresh S5 seeds 920-929, the frozen-protocol guard, the
--confirm options of scripts/a3_search.py and scripts/a3_s5.py, and scripts/a3_confirm_compare.py. Synthetic runs and
roots; the three tests that read the stored a3_s5 / a3_fix / a3_s4b roots skip when those or the sf70h_f1 car are absent."""
import argparse
import json
import sys
from pathlib import Path
import pytest

from rlsetup.a3 import ensemble, search, s1
from rlsetup.runs import write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import a3_search  # noqa: E402
import a3_s5      # noqa: E402
import a3_confirm_compare as cc   # noqa: E402
import a3_s5_compare as cmp       # noqa: E402
from test_a3_search import simulate, FakeES  # noqa: E402
from test_a3_s5_compare import make_root as make_old_root, lab_fn  # noqa: E402

NEW_SEEDS = list(search.CONFIRM_S5_SEEDS)


# --- seeds -------------------------------------------------------------------------------------------------------------
def test_new_repeats_use_disjoint_seeds_of_every_kind():
    old_r, new_r = range(search.N_REPEATS), search.CONFIRM_REPEATS
    assert new_r == (5, 6, 7, 8, 9) and search.CONFIRM_METHODS == ('rlfix', 'rlfix_noactor', 'turbo')
    ev_old = {search.eval_seed(r, j) for r in old_r for j in range(search.B)}
    ev_new = {search.eval_seed(r, j) for r in new_r for j in range(search.B)}
    assert (min(ev_old), max(ev_old), min(ev_new), max(ev_new)) == (1000, 1447, 1500, 1947) and not ev_old & ev_new
    assert not ev_new & (set(search.S5_SEEDS) | set(search.CONFIRM_S5_SEEDS))
    assert [search.optimiser_seed(r) for r in new_r] == [6, 7, 8, 9, 10]
    mem_old = {s for r in old_r for s in ensemble.member_seeds(r)}
    mem_new = {s for r in new_r for s in ensemble.member_seeds(r)}
    assert not mem_old & mem_new and (max(mem_old), min(mem_new)) == (44, 50)
    # the fresh S5 seeds: not 900-909, and (env seeds seed .. seed + 3) not touching them or any search seed
    assert not set(NEW_SEEDS) & set(search.S5_SEEDS)
    assert search.seed_clashes(NEW_SEEDS, set(search.S5_SEEDS) | ev_old | ev_new) == []
    assert search.seed_clashes(range(910, 920), search.S5_SEEDS)                 # 910-919 would share env seeds with 909
    assert search.ENV_SPAN == 4
    with pytest.raises(ValueError):
        search.eval_seed(0, 100)


def test_old_seed_rule_is_unchanged():
    assert [search.eval_seed(r, j) for r, j in ((0, 0), (4, 47), (1, 8))] == [1000, 1447, 1108]
    assert search.S5_SEEDS == tuple(range(900, 910)) and search.N_REPEATS == 5


def test_used_job_seeds_and_clashes(tmp_path):
    def job(root, seed, *sub):
        (tmp_path / root / Path(*sub) / 'jobs' / f'a3s3_x00ab_s{seed}_0123456789ab').mkdir(parents=True)
    job('a3_fix', 1000)
    job('a3_fix', 1001)
    job('a2_finalize', 14, 'r5')                                     # one level deeper
    job('a3_confirm', 1500)                                          # the launch's own root
    job('a3_s5', 909)
    (tmp_path / 'a3_s5' / 'jobs' / 'not_a_job').mkdir()
    (tmp_path / 'a3_s5' / 'cache').mkdir()
    used = search.used_job_seeds(tmp_path)
    assert used == {1000: ['a3_fix'], 1001: ['a3_fix'], 14: ['a2_finalize'], 1500: ['a3_confirm'], 909: ['a3_s5']}
    assert 1500 not in search.used_job_seeds(tmp_path, skip_prefixes=('a3_confirm',))


def test_seed_clashes_exact():
    assert search.seed_clashes([1000], [1000]) == [(1000, 1000)]            # equal seeds clash
    assert search.seed_clashes([1003], [1000]) == [(1003, 1000)]            # env seeds 1003 vs 1000 .. 1003 overlap
    assert search.seed_clashes([1004], [1000]) == [] and search.seed_clashes([996], [1000]) == []
    assert search.seed_clashes([997], [1000]) == [(997, 1000)]
    assert search.seed_clashes([910, 911, 912, 913], [909]) == [(910, 909), (911, 909), (912, 909)]


# --- runner options ------------------------------------------------------------------------------------------------------
def args_of(**kw):
    d = dict(confirm=True, smoke=False, root=None, methods=None, repeats=None, clone_from=None)
    return argparse.Namespace(**{**d, **kw})


def test_resolve_args_defaults_and_refusals():
    a = a3_search.resolve_args(args_of())
    assert a.methods == ['rlfix', 'rlfix_noactor', 'turbo'] and a.repeats == [5, 6, 7, 8, 9]
    a = a3_search.resolve_args(args_of(confirm=False))
    assert a.methods == list(a3_search.ALL_METHODS) and a.repeats == [0, 1, 2, 3, 4]       # old defaults
    for kw in ({'repeats': [4]}, {'repeats': [5, 10]}, {'methods': ['cmaes']}, {'methods': ['rl']}):
        with pytest.raises(SystemExit):
            a3_search.resolve_args(args_of(**kw))
    assert a3_search.resolve_args(args_of(methods=['turbo'], repeats=[7])).repeats == [7]
    assert a3_search.resolve_args(args_of(confirm=False, methods=['cmaes'], repeats=[4])).repeats == [4]


def test_roots_of_confirm_and_old():
    assert a3_search.root_of(args_of()).name == 'a3_confirm' and a3_search.root_of(args_of(smoke=True)).name == 'a3_confirm_smoke'
    assert a3_search.root_of(args_of(confirm=False)) == a3_search.ROOT
    assert a3_search.root_of(args_of(confirm=False, smoke=True)) == a3_search.SMOKE_ROOT
    assert a3_search.root_of(args_of(root='/x')) == Path('/x')
    # an args object without the attribute (an old caller) is an old run
    assert a3_search.root_of(argparse.Namespace(root=None, smoke=False)) == a3_search.ROOT


def test_protocol_diff_fields_and_variants():
    base = {'stage': 'a', 'spec': 's', 'methods': ['x'], 'repeats': [0], 'k_star': 1, 'turbo': {'n': 1}, 'budget': 48,
            's4': {'rl_config': {'a': 1}, 'bar_s': .4, 'rl_variants': {'rlfix': {'r0': .5}, 'rlfix_noactor': {'r0': .5}}}}
    new = json.loads(json.dumps(base))
    new.update(stage='b', methods=['y'], repeats=[5], confirm={'z': 1})
    assert a3_search.protocol_diff(new, base) == []
    new['turbo']['n'] = 2
    new['s4']['bar_s'] = .5
    new['s4']['rl_variants']['rlfix']['r0'] = .6
    assert a3_search.protocol_diff(new, base) == ['s4.bar_s', 's4.rl_variants.rlfix', 'turbo']
    # a reference without variants (S4b) is not compared on them unless required
    ref = json.loads(json.dumps(base))
    ref['s4'].pop('rl_variants')
    assert a3_search.protocol_diff(json.loads(json.dumps(base)), ref) == []
    assert a3_search.protocol_diff(json.loads(json.dumps(base)), ref, require_variants=True) == \
        ['s4.rl_variants.rlfix', 's4.rl_variants.rlfix_noactor']
    assert a3_search.protocol_diff(new, base, skip=a3_search.CONFIRM_SKIP + ('turbo',)) == ['s4.bar_s', 's4.rl_variants.rlfix']


def write_protocol(root, P):
    write_json(Path(root) / 'protocol.json', {'jobs': [], 'protocol': P, 'manifest_sha256': s1.manifest_sha256([], P)})


def test_confirm_guard_equal_and_differing(tmp_path, monkeypatch):
    fixP = {'stage': 'A3 S3', 'spec': 'x', 'methods': ['rlfix', 'rlfix_noactor'], 'repeats': [0, 1, 2, 3, 4], 'budget': 48,
            'k_star': 10000, 'turbo': {'a': 1}, 'batch1': [{'name': 'lookup01'}],
            's4': {'rl_config': {'arm': 'lcb_1'}, 'rl_variants': {'rlfix': {'r0': .5}, 'rlfix_noactor': {'r0': .5, 'f': 1}},
                   'prep_sha256': 'p'}}
    s4bP = json.loads(json.dumps(fixP))
    s4bP['methods'] = ['rl', 'cmaes', 'turbo']
    s4bP['s4'].pop('rl_variants')
    write_protocol(tmp_path / 'fix', fixP)
    write_protocol(tmp_path / 's4b', s4bP)
    monkeypatch.setattr(a3_search, 'FIX_ROOT', tmp_path / 'fix')
    monkeypatch.setattr(a3_search, 'S4B_ROOT', tmp_path / 's4b')
    new = json.loads(json.dumps(fixP))
    new.update(stage='x', methods=['rlfix', 'rlfix_noactor', 'turbo'], repeats=[5, 6, 7, 8, 9])
    found = a3_search.confirm_guard(new)
    assert set(found) == {'a3_fix', 'a3_s4b'} and all(len(v) == 64 for v in found.values())
    for mutate, field in ((lambda p: p['turbo'].update(a=2), 'turbo'), (lambda p: p.update(k_star=5000), 'k_star'),
                          (lambda p: p['s4']['rl_variants']['rlfix'].update(r0=.6), 's4.rl_variants.rlfix'),
                          (lambda p: p['s4'].update(prep_sha256='q'), 's4.prep_sha256'), (lambda p: p.update(batch1=[]), 'batch1')):
        bad = json.loads(json.dumps(new))
        mutate(bad)
        with pytest.raises(SystemExit, match=field):
            a3_search.confirm_guard(bad)
    smoke = json.loads(json.dumps(new))
    smoke['budget'] = 24
    with pytest.raises(SystemExit, match='budget'):
        a3_search.confirm_guard(smoke)
    assert a3_search.confirm_guard(smoke, smoke=True)
    with pytest.raises(SystemExit, match='missing'):
        monkeypatch.setattr(a3_search, 'FIX_ROOT', tmp_path / 'nowhere')
        a3_search.confirm_guard(new)


def test_confirm_seed_check_reads_the_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(a3_search, 'OUT', tmp_path)
    (tmp_path / 'a3_fix' / 'jobs' / 'g_x_s1447_0123456789ab').mkdir(parents=True)
    (tmp_path / 'a3_confirm' / 'jobs' / 'g_x_s1500_0123456789ab').mkdir(parents=True)        # own root: not counted
    assert a3_search.confirm_seed_check(args_of(repeats=[5, 6])) == 96
    (tmp_path / 'a3_s4' / 'jobs' / 'g_x_s1502_0123456789ab').mkdir(parents=True)
    with pytest.raises(SystemExit, match='clash'):
        a3_search.confirm_seed_check(args_of(repeats=[5]))
    with pytest.raises(SystemExit, match='clash'):
        a3_search.confirm_seed_check(args_of(repeats=[4]))                                     # 1447 itself, via a3_fix


def test_clone_from_is_refused_for_confirm(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match='nothing to clone'):
        a3_search.cmd_run(args_of(clone_from='x', root=str(tmp_path), methods=['turbo'], repeats=[5]))


# --- synthetic searches on the new repeats -------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def runs5(tmp_path_factory):
    """Repeat 5 of rlfix and turbo through the runner's plan / tell with synthetic labels; the actor seeds are recorded."""
    from test_a3_rl import runtime, qss_rows, RLFAST, FAST
    from rlsetup.a3 import rl
    seen = []
    orig = rl.actor_outputs

    def spy(critic, a1, anchors, r, cfg, seed):
        seen.append(int(seed))
        return orig(critic, a1, anchors, r, cfg, seed=seed)
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(a3_search, 'RUNTIME', runtime())
        mp.setattr(a3_search, 'RL_PREP', {'qss_rows': qss_rows(), 'config': RLFAST, 'ens_cfg': FAST})
        mp.setattr(rl, 'actor_outputs', spy)
        mp.setitem(a3_search.baselines.TURBO, 'n_cand', 512)
        mp.setitem(a3_search.baselines.TURBO, 'gp_restarts', 2)
        for m in ('rlfix', 'turbo'):
            out[m] = simulate(tmp_path_factory.mktemp(m), m, 5)
    out['actor_seeds'] = seen
    return out


@pytest.mark.parametrize('m', ['rlfix', 'turbo'])
def test_repeat_5_follows_the_new_seed_rule(runs5, m):
    run = runs5[m]
    ev = run.st.evals
    search.check_budget(ev, 5, search.B, [j for v in run.st.batches.values() for j in v['unused']])
    assert all(e['seed'] == search.eval_seed(5, e['j']) for e in ev) and {e['seed'] for e in ev} <= set(range(1500, 1548))
    assert run.st.repeat == 5 and run.st.info['final_pick']['key'] in {e['key'] for e in ev if e['batch'] == 6}


def test_actor_seeds_of_repeat_5_are_above_the_old_ones(runs5):
    assert runs5['actor_seeds'] and all(5000 <= s < 6000 for s in runs5['actor_seeds'])      # 0-4 used 0-4099


@pytest.fixture
def small_turbo(monkeypatch):
    monkeypatch.setitem(a3_search.baselines.TURBO, 'n_cand', 512)
    monkeypatch.setitem(a3_search.baselines.TURBO, 'gp_restarts', 2)
    FakeES.instances.clear()


def test_repeat_5_differs_from_repeat_1_in_seeds_and_in_the_search(runs5, tmp_path, small_turbo):
    a = simulate(tmp_path / 'r1', 'turbo', 1)
    b = runs5['turbo']
    assert {e['seed'] for e in a.st.evals} & {e['seed'] for e in b.st.evals} == set()
    assert [e['key'] for e in a.st.evals[8:]] != [e['key'] for e in b.st.evals[8:]]            # another optimiser seed
    c = simulate(tmp_path / 'r5b', 'turbo', 5)
    assert json.dumps(c.st.evals, sort_keys=True) == json.dumps(b.st.evals, sort_keys=True)  # repeat 5 is reproducible


def test_methods_of_one_repeat_share_only_batch1_jobs(runs5):
    ids = {m: {e['job_id'] for e in runs5[m].st.evals} for m in ('rlfix', 'turbo')}
    b1 = {m: {e['job_id'] for e in runs5[m].st.evals if e['batch'] == 1} for m in ids}
    assert b1['rlfix'] == b1['turbo'] and len(b1['turbo']) == 8
    assert ids['rlfix'] & ids['turbo'] == b1['turbo']                                           # nothing else coincides


# --- S5 re-test (scripts/a3_s5.py --confirm) ------------------------------------------------------------------------------
def s5_args(confirm=True, fix=False, smoke=False, root=None):
    return argparse.Namespace(root=root, smoke=smoke, fix=fix, confirm=confirm, qsscma_missing_pick='none')


def test_s5_roots_and_lists_for_confirm_and_old():
    assert a3_s5.root_of(s5_args()).name == 'a3_s5confirm' and a3_s5.root_of(s5_args(smoke=True)).name == 'a3_s5confirm_smoke'
    assert a3_s5.root_of(s5_args(confirm=False)) == a3_s5.ROOT and a3_s5.root_of(s5_args(confirm=False, fix=True)) == a3_s5.FIX_ROOT
    assert a3_s5.lists_of(s5_args()) == ('s5_final',) and a3_s5.lists_of(s5_args(confirm=False)) == ('s5_final', 's5_curve')
    old_style = argparse.Namespace(root=None, smoke=False, fix=False, qsscma_missing_pick='none')    # no `confirm` attribute
    assert a3_s5.root_of(old_style) == a3_s5.ROOT and a3_s5.lists_of(old_style) == ('s5_final', 's5_curve')
    assert a3_s5.CONFIRM_REFS == ('lookup02', 'native') and a3_s5.CONFIRM_SRC.name == 'a3_confirm'


def _fake_confirm_root(root, setups, seeds, label_of, alias=None):
    import a2_pilot
    specs = [{'job_id': f'{n}{s}', 'group': 'a3s5f', 'name': n, 'seed': s} for n in setups for s in seeds]
    (root / 'lists').mkdir(parents=True)
    (root / 'lists' / 's5_final.json').write_text(json.dumps({'jobs': specs, 'n_jobs': len(specs)}))
    P = {'lists': {'s5_final': 'x'}, 'final_seeds': list(seeds), 'rules': {'bar_s': .4},
         'final_setups': [{'name': n, 'entries': [n]} for n in setups], 'alias': alias or {n: n for n in setups}}
    (root / 'manifest.json').write_text(json.dumps({'jobs': [], 'protocol': P, 'manifest_sha256': s1.manifest_sha256([], P)}))
    for sp in specs:
        lab, laps, fly = label_of(sp['name'], sp['seed'])
        d = a2_pilot.job_dir(root, sp)
        d.mkdir(parents=True)
        snap = {'step': 10000, 'label': {'reliable': lab is not None, 'mean7_s': lab, 'laps_s': laps,
                                         'n_clean': 7 if lab else 3, 'attempts': 7 if lab else 30},
                'report': {'flying_s': fly, 'n_flying': len(fly), 'n_flying_expected': 5, 'mean_flying_s': 84.0}}
        (d / 'result.json').write_text(json.dumps({'job': sp['job_id'], 'status': 'scored', 'snapshots': [snap]}))
    return json.loads((root / 'manifest.json').read_text())


def new_label(means, fast=None):
    fast = fast or {}

    def f(n, s):
        m = means[n] + .01 * (s - 920)
        d0, s0 = fast.get(n, (84.0, 86.0))
        laps = [m + .2 * i / 7 for i in range(7)]
        fly = [d0 + .3 * i for i in range(5)]
        if s == 923:
            laps[0], fly[1] = s0, d0 - .2
        return m, laps, fly
    return f


def test_analyse_confirm_pairs_with_the_references_of_its_own_root(tmp_path):
    names = ['lookup02', 'native'] + [f'pick_{m}_r{r}' for m in search.CONFIRM_METHODS for r in search.CONFIRM_REPEATS]
    means = {n: 86.5 for n in names} | {'lookup02': 86.8, 'native': 87.1, 'pick_rlfix_r5': 86.2}
    m = _fake_confirm_root(tmp_path, names, NEW_SEEDS, new_label(means))
    labels, meta, counts, pending = a3_s5.collect(tmp_path, m)
    assert counts == {'done': 170, 'pending': 0, 'failed': 0}
    res = a3_s5.analyse_fix(s5_args(), m, labels, meta, counts, pending)
    assert res['ref_source'] == 'this root'
    row = res['final_setups']['pick_rlfix_r5']
    assert row['g_lookup02']['mean_s'] == pytest.approx(.6) and row['g_native']['mean_s'] == pytest.approx(.9)
    assert row['g_lookup02']['n_pairs'] == 10 and res['final_setups']['lookup02']['g_lookup02']['mean_s'] == pytest.approx(0)
    assert 'A3-confirm S5 analysis' in a3_s5.text_table_fix(res, counts)


def test_load_states_takes_repeats(tmp_path):
    for m in ('rlfix', 'turbo'):
        for r in (5, 6):
            st = search.RunState(m, r)
            st.batches = {str(b): {'done': True} for b in range(1, 7)}
            st.save(tmp_path / 'state' / f'{m}_r{r}' / 'run.json')
    states, shas = a3_s5.load_states(('rlfix', 'turbo'), {'rlfix': tmp_path, 'turbo': tmp_path}, (5, 6))
    assert sorted(states) == [('rlfix', 5), ('rlfix', 6), ('turbo', 5), ('turbo', 6)] and len(shas) == 4
    with pytest.raises(FileNotFoundError):
        a3_s5.load_states(('rlfix',), {'rlfix': tmp_path})                                      # old default: repeats 0-4


def _can_build():
    root = Path(__file__).resolve().parents[1] / 'runs/a2_pilot'
    try:
        from ocd_lap import cars
        return all((root / x).exists() for x in ('a3_fix/protocol.json', 'a3_s4b/protocol.json', 'a3_s5/manifest.json')) \
            and 'sf70h_f1' in cars.CARS
    except Exception:
        return False


needs_runs = pytest.mark.skipif(not _can_build(), reason='needs the stored a3_s5 / a3_fix / a3_s4b roots and the sf70h_f1 car '
                                                         '(run with PYTHONPATH=<ocd_first_lap-f1>:.)')


@needs_runs
def test_real_protocol_equals_the_frozen_a3_fix_and_s4b_protocols(tmp_path):
    """The protocol a real `run --confirm` would freeze equals a3_fix's and a3_s4b's outside stage / spec / methods /
    repeats; a changed config is caught (guard on the stored roots)."""
    _, base, prot = s1.load_sources()
    batch1, _ = a3_search.shared_batch1(a3_search.Env(base, tmp_path / 'cache'))
    a = a3_search.resolve_args(args_of())
    a.smoke = False
    p = a3_search.protocol(a, base, prot, batch1)
    found = a3_search.confirm_guard(p)
    assert set(found) == {'a3_fix', 'a3_s4b'}
    assert p['methods'] == ['rlfix', 'rlfix_noactor', 'turbo'] and p['repeats'] == [5, 6, 7, 8, 9]
    assert set(p['s4']['rl_variants']) == {'rlfix', 'rlfix_noactor'} and p['seed_rule'] == '1000 + 100 r + j; optimiser seed r + 1'
    bad = json.loads(json.dumps(p))
    bad['s4']['rl_variants']['rlfix']['knob_scale'][0] += .01
    with pytest.raises(SystemExit, match='knob_scale|rl_variants'):
        a3_search.confirm_guard(bad)
    bad = json.loads(json.dumps(p))
    bad['turbo']['n_cand'] = 1
    with pytest.raises(SystemExit, match='turbo'):
        a3_search.confirm_guard(bad)


@needs_runs
def test_build_confirm_on_stored_picks_is_170_jobs_on_fresh_seeds(tmp_path, monkeypatch):
    """15 stored picks (a3_fix rlfix / rlfix_noactor, a3_s4b turbo, relabelled as repeats 5-9 of a fake a3_confirm) +
    lookup02 and native = 17 setups x 10 seeds; seeds 920-929; freezing twice is idempotent; a clashing seed is refused."""
    from rlsetup.a3.s5 import FINAL_GROUP, FINAL_TAG
    fix = json.loads((a3_s5.FIX_SRC / 'protocol.json').read_text())
    src = tmp_path / 'a3_confirm'
    P = {k: fix['protocol'][k] for k in ('k_star', 'label_rule', 'base_config_sha256', 'driver', 'dup_tol')}
    P.update(methods=list(search.CONFIRM_METHODS), repeats=list(search.CONFIRM_REPEATS),
             confirm={'reserved_confirm_s5_seeds': list(search.CONFIRM_S5_SEEDS)})
    write_protocol(src, P)
    for m, root in (('rlfix', a3_s5.FIX_SRC), ('rlfix_noactor', a3_s5.FIX_SRC), ('turbo', a3_s5.S4B)):
        for r in range(5):
            st = search.RunState.load(root / 'state' / f'{m}_r{r}' / 'run.json')
            st2 = search.RunState(m, r + 5)
            st2.batches = {str(b): {'done': True} for b in range(1, 7)}
            st2.evals = [dict(e, seed=search.eval_seed(r + 5, e['j'])) for e in st.evals]
            st2.info = {'final_pick': st.info['final_pick']}
            st2.save(src / 'state' / f'{m}_r{r + 5}' / 'run.json')
    monkeypatch.setattr(a3_s5, 'CONFIRM_SRC', src)
    fspecs, cspecs, P5 = a3_s5.build_confirm(s5_args())
    assert cspecs == [] and len(fspecs) == 170 and P5['counts']['final_setups'] == 17 and P5['no_pick'] == []
    assert {x['name'] for x in fspecs} >= {'lookup02', 'native', 'pick_rlfix_r5', 'pick_turbo_r9'}
    assert sorted({x['seed'] for x in fspecs}) == list(range(920, 930)) and P5['final_seeds'] == list(range(920, 930))
    assert {x['group'] for x in fspecs} == {FINAL_GROUP} and {x['tag'] for x in fspecs} == {FINAL_TAG}
    old = json.loads((a3_s5.ROOT / 'lists/s5_final.json').read_text())['jobs']
    assert all(json.loads(json.dumps(x['config'])) == old[0]['config'] and x['finetune'] for x in fspecs)
    assert not {x['job_id'] for x in fspecs} & {x['job_id'] for x in old}                   # new seeds: new job ids
    assert P5['rules']['bar_s'] == .4 and set(P5['alias']) >= {f'pick_turbo_r{r}' for r in range(5, 10)}
    root = tmp_path / 's5c'
    m1, _ = a3_s5.freeze(root, s5_args())
    m2, _ = a3_s5.freeze(root, s5_args())
    assert m1['manifest_sha256'] == m2['manifest_sha256'] and m1['protocol']['lists'].keys() == {'s5_final'}
    assert not (root / 'lists' / 's5_curve.json').exists()
    # a seed clash with a job directory of another root is refused (here: a fake root holding seed 922)
    monkeypatch.setattr(a3_s5, 'OUT', tmp_path)
    (tmp_path / 'other' / 'jobs' / 'g_x_s922_0123456789ab').mkdir(parents=True)
    with pytest.raises(SystemExit, match='not fresh'):
        a3_s5.build_confirm(s5_args())
    # the smoke subset: lookup02 and one pick on seeds 800-801 (smoke seeds are exempt from the disk check)
    sm, _, Psm = a3_s5.build_confirm(s5_args(smoke=True))
    assert sorted({x['name'] for x in sm}) == ['lookup02', 'pick_rlfix_r5'] and sorted({x['seed'] for x in sm}) == [800, 801]


@needs_runs
def test_old_plans_still_reproduce_their_stored_manifests(tmp_path):
    """The --confirm extension must not change a3_s5 / a3_s5fix: same manifest hashes as the stored roots."""
    stored = json.loads((a3_s5.ROOT / 'manifest.json').read_text())
    m, _ = a3_s5.freeze(tmp_path / 'a', s5_args(confirm=False))
    assert s1.same_manifest(stored, m)          # equal hash, or only this checkout's paths differ (another machine)
    stored_fix = json.loads((a3_s5.FIX_ROOT / 'manifest.json').read_text())
    mf, _ = a3_s5.freeze(tmp_path / 'b', s5_args(confirm=False, fix=True))
    assert s1.same_manifest(stored_fix, mf)


# --- comparison script -----------------------------------------------------------------------------------------------------
def make_roots(tmp_path, means_new, fast_new=None, drop=()):
    """(new root, a3_s5 root, a3_s5fix root): synthetic. means_new: {name: label mean} on 920-929; the old repeats 0-4:
    rlfix 86.2, rlfix_noactor 86.3, turbo 86.4 vs lookup02 87.0 (gains .8 / .7 / .6)."""
    ref_names = ('lookup02', 'native', 'lookup01', 'pert4', 'residual_actor')
    old_alias = {n: n for n in ref_names} | {f'pick_{m}_r{r}': f'pick_{m}_r{r}' for m in cmp.METHODS_S5 for r in range(5)}
    old_names = sorted(set(old_alias.values()))
    old_means = {n: 87.0 for n in old_names} | {f'pick_turbo_r{r}': 86.4 for r in range(5)}
    old_fast = {n: (86.0, 84.0) for n in old_names} | {f'pick_turbo_r{r}': (85.7, 83.6) for r in range(5)}   # (stoch, det)
    make_old_root(tmp_path / 's5', old_names, old_alias, lab_fn(old_means, old_fast))
    fix_alias = {f'pick_{m}_r{r}': f'pick_{m}_r{r}' for m in cmp.METHODS_FIX for r in range(5)}
    fm = {n: (86.2 if 'noactor' not in n else 86.3) for n in fix_alias}
    make_old_root(tmp_path / 'fix', sorted(fix_alias), fix_alias,
                  lab_fn(fm, {n: (85.6, 83.5) for n in fix_alias}))
    names = ['lookup02', 'native'] + [f'pick_{m}_r{r}' for m in search.CONFIRM_METHODS for r in search.CONFIRM_REPEATS
                                      if (m, r) not in drop]
    alias = {n: n for n in names}
    _fake_confirm_root(tmp_path / 'new', names, NEW_SEEDS, new_label(means_new, fast_new), alias)
    return tmp_path / 'new', tmp_path / 's5', tmp_path / 'fix'


def gains_means(rlfix, turbo, noactor=86.5, ref=87.0):
    return {'lookup02': ref, 'native': ref + .4} | {f'pick_rlfix_r{r}': rlfix for r in range(5, 10)} | \
        {f'pick_turbo_r{r}': turbo for r in range(5, 10)} | {f'pick_rlfix_noactor_r{r}': noactor for r in range(5, 10)}


@pytest.mark.parametrize('rlfix, turbo, ok', [(86.5, 86.7, True),       # G(rlfix) .5 >= .4 and >= G(turbo) .3
                                              (86.5, 86.4, False),      # turbo better (G .6)
                                              (86.7, 86.9, False),      # rlfix .3 < .4 although it beats turbo
                                              (86.55, 86.55, True)])    # a tie with turbo above the bar
def test_primary_rule(tmp_path, rlfix, turbo, ok):
    new, s5r, fix = make_roots(tmp_path, gains_means(rlfix, turbo))
    res = cc.compare_confirm(new, s5r, fix)
    assert res['complete'] and res['rule']['success'] is ok
    assert res['rule']['G']['rlfix'] == pytest.approx(87.0 - rlfix) and res['rule']['G']['turbo'] == pytest.approx(87.0 - turbo)
    t = cc.text(res)
    assert ('SUCCESS' if ok else 'NOT MET') in t and 'INCOMPLETE' not in t


def test_secondary_tables_and_pooling(tmp_path):
    fast = {f'pick_rlfix_r{r}': (83.0 - .1 * r, 85.0 - .1 * r) for r in range(5, 10)}
    new, s5r, fix = make_roots(tmp_path, gains_means(86.5, 86.7), fast_new=fast)
    res = cc.compare_confirm(new, s5r, fix)
    n = res['new']['rlfix']
    assert n['g'] == [pytest.approx(.5)] * 5 and n['n_at_bar'] == 5 and n['unreliable'] == [False] * 5
    # lookup02's fastest laps on the new seeds: det 84.0 - .2 (seed 923), stochastic 86.0 (seed 923 lap 0)
    assert res['references']['lookup02']['fast_det_s'] == pytest.approx(83.8)
    assert n['det_gain'] == [pytest.approx(83.8 - (83.0 - .1 * r - .2)) for r in range(5, 10)]
    assert n['sto_gain'] == [pytest.approx(86.0 - (85.0 - .1 * r)) for r in range(5, 10)]
    # contrasts of the new repeats: rlfix .5 vs turbo .3 -> +.2 with zero spread (Welch degenerate, df nan)
    d, ci, df = res['contrasts_new']['rlfix - turbo']['g']
    assert d == pytest.approx(.2) and ci == [pytest.approx(.2)] * 2
    # pooled: repeats 0-4 from the old roots (rlfix .8, turbo .6), repeats 5-9 .5 / .3 -> pooled means .65 / .45
    pooled = res['pooled']
    assert pooled['rlfix']['g']['mean_t_ci'][0] == pytest.approx(.65) and pooled['turbo']['g']['mean_t_ci'][0] == pytest.approx(.45)
    assert len(pooled['rlfix']['g']['values']) == 10 and res['contrasts_pooled']['rlfix - turbo']['g'][0] == pytest.approx(.2)
    assert res['rlfix_new_vs_old']['g'][0] == pytest.approx(.5 - .8)
    assert res['contrasts_pooled']['rlfix - rlfix_noactor']['g'][0] == pytest.approx(.65 - (.7 + .5) / 2)      # noactor .7 / .5
    t = cc.text(res)
    assert 'pooled repeats 0-9' in t and 'fastest lap' in t and 'rlfix repeats 5-9 minus repeats 0-4' in t


def test_incomplete_and_missing_old_roots_are_marked_not_errors(tmp_path):
    new, s5r, fix = make_roots(tmp_path, gains_means(86.5, 86.7), drop=(('turbo', 9),))
    res = cc.compare_confirm(new, s5r, fix)
    assert not res['complete'] and res['new']['turbo']['n_picks'] == 4 and res['new']['turbo']['g'][4] is None
    t = cc.text(res)
    assert 'INCOMPLETE' in t and 'NOT EVALUATED' in t
    res2 = cc.compare_confirm(new, tmp_path / 'nowhere', tmp_path / 'nowhere2')
    assert res2['old'] is None and 'omitted' in cc.text(res2)
    with pytest.raises(SystemExit, match='plan'):
        cc.compare_confirm(tmp_path / 'empty', s5r, fix)


def test_unreliable_pick_is_flagged_and_keeps_its_labelled_pairs(tmp_path):
    new, s5r, fix = make_roots(tmp_path, gains_means(86.5, 86.7))
    import a2_pilot
    lst = json.loads((new / 'lists' / 's5_final.json').read_text())['jobs']
    for sp in [x for x in lst if x['name'] == 'pick_turbo_r6' and x['seed'] in (920, 921)]:     # two unlabelled seeds
        path = a2_pilot.job_dir(new, sp) / 'result.json'
        r = json.loads(path.read_text())
        r['snapshots'][0]['label'].update(reliable=False, mean7_s=None)
        path.write_text(json.dumps(r))
    res = cc.compare_confirm(new, s5r, fix)
    assert res['new']['turbo']['unreliable'] == [False, True, False, False, False]
    assert res['new']['turbo']['g'][1] == pytest.approx(.3) and res['complete']


@needs_runs
def test_cmd_run_confirm_freezes_the_checked_protocol_before_any_job(tmp_path, monkeypatch):
    """The real `run --confirm` path up to the first batch (stopped by a sentinel before plan_batch): the stored
    protocol.json is the guarded protocol plus the confirm block; no job ran, no state was written."""
    monkeypatch.setattr(a3_search, 'RUNTIME', None)
    monkeypatch.setattr(a3_search, 'RL_PREP', None)

    def stop(*a, **k):
        raise RuntimeError('stop before any job')
    monkeypatch.setattr(a3_search, 'plan_batch', stop)
    args = a3_search.resolve_args(args_of(root=str(tmp_path), procs=8, procs_max=8))
    with pytest.raises(RuntimeError, match='stop before any job'):
        a3_search.cmd_run(args)
    m = json.loads((tmp_path / 'protocol.json').read_text())
    P = m['protocol']
    assert P['stage'] == 'A3-confirm' and P['methods'] == ['rlfix', 'rlfix_noactor', 'turbo'] and P['repeats'] == [5, 6, 7, 8, 9]
    assert set(P['confirm']['frozen_against_manifest_sha256']) == {'a3_fix', 'a3_s4b'} and P['confirm']['env_span'] == 4
    assert P['confirm']['reserved_confirm_s5_seeds'] == list(range(920, 930)) and P['budget'] == 48
    assert not (tmp_path / 'jobs').exists() and not list((tmp_path / 'state').glob('*/run.json'))
