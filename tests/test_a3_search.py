"""A3 S3 search plumbing (rlsetup/a3/search.py, gp.py, baselines.py, curves.py, scripts/a3_search.py): budget
accounting, common seeds, shared batch 1, determinism given the seed, resume, hand-over rule H(n), reach rule.
No OCD job runs: the runner's plan/tell steps get a stub environment and synthetic labels; pycma is replaced by a
stand-in with the same ask/tell surface (the real pycma 4.6.0 is checked only by the S3 smoke)."""
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pytest

from rlsetup.a3 import search, baselines, curves
from rlsetup.a3.gp import MaternGP

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import a3_search  # noqa: E402

DIM = 15


# --- stand-ins ---------------------------------------------------------------------------------------------------------
class FakeES:
    """Minimal pycma surface: ask() / ask(1), tell, sigma, mean, result.xfavorite; picklable; seeded."""
    instances = []

    def __init__(self, x0, sigma0, opts):
        self.mean, self.sigma, self.opts = np.asarray(x0, float), float(sigma0), opts
        self.rng = np.random.default_rng(opts['seed'])
        self.told = []
        FakeES.instances.append(self)

    def ask(self, number=None):
        n = self.opts['popsize'] if number is None else number
        return [np.clip(self.mean + self.sigma * self.rng.standard_normal(len(self.mean)), -1, 1) for _ in range(n)]

    def tell(self, X, f):
        assert len(X) == self.opts['popsize'] and all(np.isfinite(f))
        self.told.append((np.array(X), list(f)))
        i = np.argsort(f, kind='stable')[:len(X) // 2]
        self.mean = np.mean(np.asarray(X)[i], axis=0)

    @property
    def result(self):
        class R:
            xfavorite = self.mean
        return R


class FakeCMA:
    __version__ = baselines.CMA_VERSION
    CMAEvolutionStrategy = FakeES


def true_lap(p):
    """Synthetic landscape [s]: a bowl with its optimum at p* (inside the box)."""
    p_star = np.linspace(-0.4, 0.4, DIM)
    return 86.0 + 2.0 * float(np.sum((np.asarray(p) - p_star) ** 2)) / DIM


def label_for(physical_p, seed):
    """Deterministic synthetic label: true lap + seed noise (sd 0.1); unreliable when the noise draw is extreme."""
    h = int(hashlib.sha256(json.dumps([round(float(x), 12) for x in physical_p] + [seed]).encode()).hexdigest()[:8], 16)
    z = np.random.default_rng(h).standard_normal()
    return None if z > 1.8 else true_lap(physical_p) + 0.1 * z


class StubEnv:
    """feasible: p in the box and not in a corner region (to exercise repairs); spec: job id = hash(physical, seed)."""

    def feasible(self, p):
        p = np.asarray(p, float)
        return bool(np.all(np.abs(p) <= 1 + 1e-9) and not (p[0] > 0.9 and p[1] > 0.9))

    def spec(self, physical, seed):
        d = json.dumps([repr(float(x)) for x in physical] + [int(seed)])
        return {'job_id': hashlib.sha256(d.encode()).hexdigest()[:12], 'physical': list(physical), 'seed': int(seed)}


def fake_result(job_id, physical, seed):
    p = a3_search.p_of_physical(physical)
    lab = label_for(p, seed)
    return {'job': job_id, 'status': 'scored', 'qss_lap_s': true_lap(p) - 3.0, 'snapshots': [{'step': a3_search.K_STAR, 'label': {
        'reliable': lab is not None, 'mean7_s': lab if lab is not None else float('nan'),
        'n_clean': 7 if lab is not None else 3, 'attempts': 9 if lab is not None else 30}}]}


def batch1_stub():
    rng = np.random.default_rng(7)
    out = []
    for i in range(search.BATCH):
        p = np.clip(rng.uniform(-0.8, 0.8, DIM), -1, 1)
        out.append({'name': f'lookup{i + 1:02d}', 'p': a3_search.p_of_physical(a3_search.physical_of_p(p)),
                    'physical': a3_search.physical_of_p(p)})
    return out


def qss_fn(X):
    return [None if (x[0] > 0.9 and x[1] > 0.9) else true_lap(x) - 3.0 for x in X]


def simulate(root, method, r, budget=search.B, stop_after=None, batch1=None):
    """Drive one run through the runner's plan_batch / tell_batch with synthetic results. stop_after = (b, 'plan')
    stops right after the proposals of batch b (a crash before the jobs)."""
    env, batch1 = StubEnv(), batch1 or batch1_stub()
    run = a3_search.Run(Path(root), method, r, budget)
    while (b := run.st.next_batch()) is not None:
        props = a3_search.plan_batch(run, b, env, batch1, 0.15, qss_fn, cma_module=FakeCMA)
        if stop_after == (b, 'plan'):
            return run
        res = {x['job_id']: fake_result(x['job_id'], x['physical'], x['seed']) for x in props}
        a3_search.tell_batch(run, b, res)
    return run


@pytest.fixture(autouse=True)
def small_turbo(monkeypatch):
    monkeypatch.setitem(baselines.TURBO, 'n_cand', 512)
    monkeypatch.setitem(baselines.TURBO, 'gp_restarts', 2)
    FakeES.instances.clear()


# --- seeds and budget ------------------------------------------------------------------------------------------------
def test_common_seeds():
    seeds = [search.eval_seed(r, j) for r in range(search.N_REPEATS) for j in range(search.B)]
    assert seeds[0] == 1000 and seeds[-1] == 1447 and len(set(seeds)) == len(seeds)
    assert not set(seeds) & set(search.S5_SEEDS)
    assert [search.optimiser_seed(r) for r in range(5)] == [1, 2, 3, 4, 5]
    assert [search.batch_of(j) for j in (0, 7, 8, 47)] == [1, 1, 2, 6]
    with pytest.raises(ValueError):
        search.eval_seed(0, 100)


@pytest.mark.parametrize('method', ['local', 'turbo', 'cmaes'])
def test_full_run_budget_and_shared_batch1(tmp_path, method):
    run = simulate(tmp_path, method, 1)
    ev = run.st.evals
    search.check_budget(ev, 1, search.B, [j for v in run.st.batches.values() for j in v['unused']])
    assert len(ev) + sum(len(v['unused']) for v in run.st.batches.values()) == 48
    b1 = batch1_stub()
    assert [e['physical'] for e in ev if e['batch'] == 1] == [x['physical'] for x in b1]
    assert [e['seed'] for e in ev] == [search.eval_seed(1, e['j']) for e in ev]
    # batches 2-5: 32 distinct new setups, none within DUP_TOL of an earlier point
    for i, e in enumerate(ev):
        if 2 <= e['batch'] <= 5:
            assert not search.is_duplicate(e['p'], [x['p'] for x in ev[:i]])
    # batch 6: 4 setups x 2 seeds; the final pick is one of them and has every label reliable
    b6 = [e for e in ev if e['batch'] == 6]
    assert len({e['key'] for e in b6}) == len(b6) // 2
    fp = run.st.info['final_pick']
    assert fp['key'] in {e['key'] for e in b6} and None not in fp['labels']
    if method == 'cmaes':
        es = pickle.loads((run.dir / 'method_b5_told.pkl').read_bytes()).es     # the state after the 4th tell
        assert len(es.told) == 4 and all(len(X) == 8 for X, _ in es.told)
        o = es.opts
        assert (o['popsize'], o['seed'], o['maxfevals'], o['BoundaryHandler'], o['CMA_elitist']) == \
            (8, 2, 32, 'BoundTransform', False)
        assert o['verb_log'] == 0 and o['tolflatfitness'] >= 1000
        assert np.allclose(es.sigma, search.STEP_SIGMA)
        h8 = search.hand_over(ev, 8)
        assert np.allclose(es.told[0][0].mean(0), h8['p'], atol=0.2)
        assert 'xfavorite' in run.st.batches['6']['extra']


def test_methods_share_batch1_jobs(tmp_path):
    a = simulate(tmp_path / 'a', 'local', 0)
    b = simulate(tmp_path / 'b', 'turbo', 0)
    ja = [e['job_id'] for e in a.st.evals if e['batch'] == 1]
    assert ja == [e['job_id'] for e in b.st.evals if e['batch'] == 1]    # driven once by the (setup, seed) cache
    assert search.hand_over(a.st.evals, 8)['key'] == search.hand_over(b.st.evals, 8)['key']


@pytest.mark.parametrize('method', ['local', 'turbo', 'cmaes'])
def test_determinism_given_seed(tmp_path, method):
    a = simulate(tmp_path / 'a', method, 2)
    b = simulate(tmp_path / 'b', method, 2)
    assert json.dumps(a.st.evals, sort_keys=True) == json.dumps(b.st.evals, sort_keys=True)
    c = simulate(tmp_path / 'c', method, 3)
    assert [e['p'] for e in c.st.evals if e['batch'] == 2] != [e['p'] for e in a.st.evals if e['batch'] == 2]


@pytest.mark.parametrize('method', ['local', 'turbo', 'cmaes'])
def test_resume_mid_batch_is_identical(tmp_path, method):
    full = simulate(tmp_path / 'full', method, 0)
    simulate(tmp_path / 'cut', method, 0, stop_after=(3, 'plan'))           # crash after batch-3 proposals
    resumed = simulate(tmp_path / 'cut', method, 0)                          # new process: reload state + pickle
    assert json.dumps(resumed.st.evals, sort_keys=True) == json.dumps(full.st.evals, sort_keys=True)


def test_smoke_budget_16(tmp_path):
    run = simulate(tmp_path, 'local', 0, budget=16)
    assert [e['j'] for e in run.st.evals] == list(range(16)) and run.st.next_batch() is None


def test_qsscma_run(tmp_path, monkeypatch):
    make = baselines.make_method
    monkeypatch.setattr(baselines, 'make_method', lambda name, *a, **kw: make(name, *a, **kw, n_gen=6))
    run = simulate(tmp_path, 'qsscma', 0, budget=search.QSSCMA_B)
    ev = run.st.evals
    assert [e['j'] for e in ev] == list(range(16))
    b2 = [e for e in ev if e['batch'] == 2]
    keys = [e['key'] for e in b2]
    assert all(keys[2 * i] == keys[2 * i + 1] for i in range(4)) and len(set(keys)) == 4
    ps = [b2[2 * i]['p'] for i in range(4)]
    assert all(np.linalg.norm(np.subtract(ps[i], ps[k])) >= baselines.QSSCMA_DEDUPE for i in range(4) for k in range(i))
    es = pickle.loads((run.dir / 'method_b2_told.pkl').read_bytes()).es
    assert es.opts['popsize'] == 16 and es.opts['seed'] == 1 and len(es.told) == 6
    assert run.st.info['final_pick']['key'] in set(keys)
    assert baselines.qsscma_indices(3) == [14, 15]


# --- rules -----------------------------------------------------------------------------------------------------------
def ev(j, key, label, p=None):
    p = p if p is not None else [0.01 * j] * DIM
    return {'j': j, 'batch': search.batch_of(j), 'seed': search.eval_seed(0, j), 'key': key, 'p': p, 'physical': p,
            'label_s': label}


def test_hand_over_rule():
    e = [ev(0, 'a', 86.5), ev(1, 'b', None), ev(2, 'c', 86.4), ev(3, 'd', 86.4), ev(4, 'c', None)]
    assert search.hand_over(e, 1)['key'] == 'a'
    assert search.hand_over(e, 2)['key'] == 'a'          # unreliable b never qualifies
    assert search.hand_over(e, 4)['key'] == 'c'          # tie c / d: c was driven first
    assert search.hand_over(e, 5)['key'] == 'd'          # c now has an unreliable label: not "reliable"
    assert search.hand_over([ev(0, 'a', None)], 1) is None


def test_repair_and_duplicates():
    feas = StubEnv().feasible
    x0 = np.zeros(DIM)
    p = np.zeros(DIM)
    p[:2] = 1.0
    q, info = search.repair(p, x0, feas)
    assert info['repaired'] and feas(q) and 0.85 < info['t'] <= 0.9 and np.allclose(q, info['t'] * p)
    q2, info2 = search.repair(x0 + 0.1, x0, feas)
    assert not info2['repaired'] and np.allclose(q2, x0 + 0.1)
    seq = iter([np.zeros(DIM), np.full(DIM, 0.001), np.full(DIM, 0.5), np.full(DIM, 0.5), np.full(DIM, -0.5)])
    acc, log = search.assemble_batch(lambda k: [(i, next(seq)) for i in range(1)], [np.zeros(DIM)], x0, feas, n=2)
    assert [a['p'][0] for a in acc] == [0.5, -0.5] and log == {'proposed': 5, 'repaired': 0, 'duplicates': 3}


def test_confirmation_and_final_pick():
    e = [ev(j, f's{j}', 86.0 + 0.1 * j) for j in range(40)]
    e[0]['label_s'] = None
    conf = search.confirmation_setups(e)
    assert [c['key'] for c in conf] == ['s1', 's2', 's3', 's4']
    far = [0.9] * DIM
    conf = search.confirmation_setups(e, extra_p=far)
    assert [c['key'] for c in conf] == ['s1', 's2', 's3', None] and conf[3]['source'] == 'xfavorite'
    conf = search.confirmation_setups(e, extra_p=e[7]['p'])        # xfavorite duplicates a driven point
    assert [c['key'] for c in conf] == ['s1', 's2', 's3', 's4']
    e += [ev(40, 's3', 85.0, e[3]['p']), ev(41, 's3', 85.0, e[3]['p']), ev(42, 's1', None, e[1]['p'])]
    assert search.final_pick(e, {'s1', 's2', 's3', 's4'})['key'] == 's3'


def test_cma_placeholder():
    v, ph = search.cma_values([86.1, None, 86.3], worst_seen=87.0)
    assert v == [86.1, 88.0, 86.3] and ph == 88.0
    v, _ = search.cma_values([None, None])
    assert v[0] == v[1] and np.isfinite(v[0])


def test_turbo_trust_region_updates():
    t = baselines.TuRBO1(1, 0.15)
    t.log.append({})
    t.centre_mu = 86.0
    for _ in range(2):
        t.observe(2, [], [86.5])
    assert t.L == pytest.approx(0.16)
    for _ in range(3):
        t.log.append({})
        t.observe(3, [], [85.5])
    assert t.L == pytest.approx(0.32)
    t.log.append({})
    t.observe(4, [], [85.9])               # beats the centre by < sigma_seed: a failure
    assert t.n_fail == 1 and t.n_succ == 0


def test_gp_matern():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (25, 3))
    y = 86 + np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2
    gp = MaternGP(restarts=3, seed=0).fit(X, y, noise_var_s2=1e-4)
    mu, var = gp.predict(X)
    assert np.max(np.abs(mu - y)) < 0.05 and np.all(var < 0.01)
    _, var_far = gp.predict(np.full((1, 3), 5.0))
    assert var_far[0] > 10 * var.max()
    S = gp.sample(X[:5], 400, np.random.default_rng(1))
    assert S.shape == (400, 5) and np.allclose(S.mean(0), mu[:5], atol=0.05)
    assert np.all(gp.lengthscales >= 0.01 - 1e-12) and np.all(gp.lengthscales <= 4 + 1e-9)


# --- S5-curve hooks and the reach rule -------------------------------------------------------------------------------
def test_reach_rule():
    ref = {900: 86.8, 901: 86.9, 902: 86.7, 903: 86.8}
    good = {s: v - 0.5 + 0.02 * i for i, (s, v) in enumerate(ref.items())}
    assert curves.reach(good, ref)['reached']
    small = {s: v - 0.3 for s, v in ref.items()}
    assert not curves.reach(small, ref)['reached']                 # mean below the 0.40 s bar
    noisy = {900: 85.6, 901: 87.3, 902: 86.0, 903: 86.6}
    r = curves.reach(noisy, ref)
    assert r['mean_g_s'] >= 0.40 and r['ci95_s'][0] <= 0 and not r['reached']   # lower bound not > 0
    miss = {**good, 903: None}
    assert not curves.reach(miss, ref)['reliable']                 # 4-seed setup: all 4 labelled
    ref10 = {900 + i: 86.8 for i in range(10)}
    h10 = {900 + i: 86.3 + 0.01 * i for i in range(10)}
    h10[909] = None
    assert curves.reach(h10, ref10)['reached']                     # 10-seed setup: <= 1 unlabelled
    h10[908] = None
    assert not curves.reach(h10, ref10)['reached']


def test_n_bar_reached_and_stays():
    g = curves.G_DRIVEN
    assert curves.n_bar({8: False, 16: True, 24: True, 32: True, 40: True, 48: True}, g) == 16
    assert curves.n_bar({8: True, 16: False, 24: True, 32: True, 40: True, 48: True}, g) == 24
    assert curves.n_bar({8: True, 16: True, 24: True, 32: True, 40: True, 48: False}, g) is None
    assert curves.n_bar({8: True, 16: True}, curves.G_QSSCMA) == 8


def test_curve_retest_list(tmp_path):
    a = simulate(tmp_path / 'a', 'local', 0)
    t = simulate(tmp_path / 't', 'turbo', 0)
    cv = {('local', 0): curves.handover_curve(a.st.evals, a.st.info['final_pick']['key'], 'local'),
          ('turbo', 0): curves.handover_curve(t.st.evals, t.st.info['final_pick']['key'], 'turbo')}
    assert [p['n'] for p in cv[('local', 0)]] == [8, 16, 24, 32, 40, 48]
    finals = [a.st.info['final_pick']['p'], t.st.info['final_pick']['p']]
    setups, mapping = curves.retest_setups(cv, finals)
    assert mapping[('local', 0, 8)] == mapping[('turbo', 0, 8)]   # shared batch 1: H(8) is one setup
    assert len(mapping) == 10
    for i, s in enumerate(setups):
        assert all(np.linalg.norm(np.subtract(s['p'], f)) >= search.DUP_TOL for f in finals)
        assert all(np.linalg.norm(np.subtract(s['p'], o['p'])) >= search.DUP_TOL for o in setups[:i])
    specs = curves.retest_specs(setups, {'c': 1}, lambda g, n, x, s, ft, c, src, tag: {'seed': s, 'name': n})
    assert len(specs) == 4 * len(setups) and {s['seed'] for s in specs} == set(curves.CURVE_SEEDS)


def test_shared_batch1_reproduces_a2_lookups(tmp_path):
    """Batch 1 = the A2 C2 rule on the R6b native base; it must be A2's lookup01-08 exactly (spec §5)."""
    from rlsetup.a3 import s1
    if not (a3_search.A2_ROUND1.exists() and s1.PROTOCOL_JSON.exists()):
        pytest.skip('A2 round-1 list / a2_finalize not available')
    _, base, _ = s1.load_sources()
    b1, rejected = a3_search.shared_batch1(a3_search.Env(base, tmp_path / 'cache'))
    assert [b['name'] for b in b1] == [f'lookup{i:02d}' for i in range(1, 9)] and not rejected
    assert all(v == 0. for v in a3_search.check_batch1(b1).values())
