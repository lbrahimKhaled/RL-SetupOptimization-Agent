"""A3 S4 (rlsetup/a3/ensemble.py, s4a.py, rl.py, qss3.py and the 'rl' method in scripts/a3_search.py): the ensemble
critic's TD3 interface, the selection arms, the S4a rule, the trust ball, and full RL runs on synthetic labels
(budget, shared batch 1, batch composition, determinism, resume, production output, Z_RL). No OCD job, no A1 or C3
file: the encoder and the game q1 feature are small stand-ins."""
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn

from rlsetup.a3 import ensemble, rl, s4a, search, qss3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import a3_search  # noqa: E402
from test_a3_search import simulate, true_lap, StubEnv, batch1_stub, qss_fn, DIM  # noqa: E402

QREF = 83.0


def game_q1(P):
    return -(P ** 2).sum(1)


def q1_np(P):
    return -(np.atleast_2d(np.asarray(P, float)) ** 2).sum(1)


def qss_rows(n=80, seed=3):
    rng = np.random.default_rng(seed)
    P = rng.uniform(-0.9, 0.9, (n, DIM))
    pts = [{'p': p.tolist(), 'qss_s': true_lap(p) - 3.0, 'q1': float(q), 'setup_key': f'q{i}'}
           for i, (p, q) in enumerate(zip(P, q1_np(P)))]
    return qss3.rows(pts, QREF)


def stub_a1():
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(6, 8), nn.Tanh())
    return enc, 8, torch.ones(1, 6)


FAST = ensemble.EnsembleConfig(steps=60)
RLFAST = rl.RLConfig(actor_steps=30, n_perturb=64)


def runtime():
    return rl.Runtime(StubEnv().feasible, qss_fn, q1_np, stub_a1(), QREF, 86.0, game_q1=game_q1)


@pytest.fixture
def rl_env(monkeypatch):
    monkeypatch.setattr(a3_search, 'RUNTIME', runtime())
    monkeypatch.setattr(a3_search, 'RL_PREP', {'qss_rows': qss_rows(), 'config': RLFAST, 'ens_cfg': FAST})


def drv_rows(n=12, seed=4):
    rng = np.random.default_rng(seed)
    P = rng.uniform(-0.5, 0.5, (n, DIM))
    return [{'p': p.tolist(), 'y_drv': 100 * (true_lap(p) + 0.1 * rng.standard_normal() - 86.0) / 86.0,
             'q1': float(q1_np(p)[0]), 'setup_key': f'd{i // 2}'} for i, p in enumerate(P)]


# --- ensemble critic -------------------------------------------------------------------------------------------------
def test_ensemble_td3_interface_and_seeds():
    Q, D = qss_rows(), drv_rows()
    c, info = ensemble.fit_ensemble(Q, D, FAST, ensemble.member_seeds(0), game_q1=game_q1)
    assert [m['seed'] for m in info['members']] == [0, 1, 2, 3, 4] and ensemble.member_seeds(2)[0] == 20
    P = torch.as_tensor(np.array([d['p'] for d in D[:3]]), dtype=torch.float32)
    q1, q2 = c(None, P)
    M = c.members(None, P)
    assert M.shape == (3, 5) and torch.equal(q1, M[:, 0]) and torch.equal(q2, M[:, 1]) and torch.equal(c.Q1(None, P), q1)
    yd, _ = c.y_np(P.numpy())
    assert np.allclose(-yd.T, M.numpy())
    c2, _ = ensemble.fit_ensemble(Q, D, FAST, ensemble.member_seeds(0), game_q1=game_q1)
    assert np.array_equal(c2.y_np(P.numpy())[0], yd)                       # deterministic given the seeds
    c3, _ = ensemble.fit_ensemble(Q, D, FAST, ensemble.member_seeds(1), game_q1=game_q1)
    assert not np.array_equal(c3.y_np(P.numpy())[0], yd)
    assert len({m['n_drv_setups_unique'] for m in info['members']}) > 1      # own bootstrap per member


def test_no_driven_rows_residual_zero():
    c, info = ensemble.fit_ensemble(qss_rows(), [], FAST, game_q1=game_q1)
    P = np.random.default_rng(0).uniform(-1, 1, (5, DIM))
    yd, yq = c.y_np(P)
    assert np.array_equal(yd, yq) and all(m['n_drv_rows'] == 0 for m in info['members'])


def test_arms():
    Q, D = qss_rows(), drv_rows()
    c, _ = ensemble.fit_ensemble(Q, D, FAST, game_q1=game_q1)
    P = np.array([d['p'] for d in D])
    yd, _ = c.y_np(P)
    s = {a: ensemble.arm_scores(a, c, P, D) for a in ensemble.ARMS}
    assert np.allclose(s['lcb_1'], yd.mean(0) + yd.std(0)) and np.allclose(s['q1'], yd[0])
    assert np.allclose(s['qmin'], np.maximum(yd[0], yd[1]))
    means = dict((k, v) for k, v in [(d['setup_key'], None) for d in D])
    sm = ensemble.setup_means(D)
    assert np.allclose(s['nearest'][::2], [v for _, v in sm])               # a measured setup's nearest is itself
    assert len(means) == len(sm)
    kind, res = ensemble.local_ridge_kind(np.array([p for p, _ in sm]), np.array([v for _, v in sm]))
    assert kind in ('linear', 'rbf', 'constant') and np.all(np.isfinite(s['local_ridge']))


# --- S4a rule --------------------------------------------------------------------------------------------------------
def test_top_regret_and_rule():
    meas = [86.0, 86.5, 86.2, 87.0, 86.1]
    assert s4a.top_regret([1, 2, 3, 4, 5], meas) == pytest.approx(np.mean([86.0, 86.5, 86.2]) - np.mean([86.0, 86.1, 86.2]))
    assert s4a.top_regret(meas, meas) == 0.

    def fold(reg):
        return {a: {'top3_regret_s': reg.get(a, 0.3), 'spearman': 0.5} for a in ensemble.ARMS}
    folds = {'r5_k2': fold({'lcb_1': 0.1, 'q1': 0.05}), 'r5_k3': fold({'lcb_1': 0.2, 'q1': 0.1}),
             'r6b_loo': fold({'lcb_1': 0.1, 'q1': 0.2})}
    assert s4a.decide(folds)['arm'] == 'lcb_1'                             # q1 loses on one fold
    folds['r6b_loo']['q1']['top3_regret_s'] = 0.05
    folds = {k: dict(v, nearest={'top3_regret_s': 0.01, 'spearman': 0.1}) for k, v in folds.items()}
    d = s4a.decide(folds)
    assert set(d['beats_default_everywhere']) == {'q1', 'nearest'} and d['arm'] == 'nearest'


# --- trust ball ------------------------------------------------------------------------------------------------------
def test_ball_helpers():
    cfg = rl.RLConfig()
    assert rl.next_radius(0.35, True, cfg) == pytest.approx(0.525) and rl.next_radius(0.35, False, cfg) == 0.175
    assert rl.next_radius(0.6, True, cfg) == 0.7 and rl.next_radius(0.15, False, cfg) == 0.1
    c = np.zeros(DIM)
    q, moved = rl.ball_project(np.full(DIM, 1.0), c, 0.35)
    assert moved and np.linalg.norm(q) == pytest.approx(0.35)
    S = rl.ball_sample(np.random.default_rng(0), np.full(DIM, 0.95), 0.35, 500)
    assert np.all(np.linalg.norm(S - 0.95, axis=1) <= 0.35 + 1e-12) and np.all(np.abs(S) <= 1)


# --- full RL runs ----------------------------------------------------------------------------------------------------
def test_rl_run_budget_batches_and_production(tmp_path, rl_env):
    run = simulate(tmp_path / 'rl', 'rl', 1)
    ev = run.st.evals
    search.check_budget(ev, 1, search.B, [j for v in run.st.batches.values() for j in v['unused']])
    assert [e['physical'] for e in ev if e['batch'] == 1] == [x['physical'] for x in batch1_stub()]
    m = pickle.loads((run.dir / 'method_b5_told.pkl').read_bytes())
    assert len(m.log) == 4
    r = rl.RLConfig().r0
    for lg in m.log:
        assert lg['r'] == pytest.approx(r) and lg['arm'] == 'lcb_1'
        r = rl.next_radius(r, lg['improved'], rl.RLConfig())
        picked = lg['picked']
        assert sum(p['kind'] == 'actor' for p in picked) <= 4
        assert picked[0]['kind'] == 'actor' and picked[0]['anchor_rank'] == 0       # actor output at H(n) first
        h = np.asarray(search.setup_stats(ev)[lg['h_key']]['p'])
        for e in [x for x in ev if x['batch'] == lg['batch']]:
            assert np.linalg.norm(np.asarray(e['p']) - h) <= lg['r'] + 1e-9           # inside the trust ball
        assert lg['n_sweep_new'] > 0 and all(np.isfinite([p['lcb_1'], p['y_std']]).all() for p in picked)
    prod = run.st.info['production']
    fp = run.st.info['final_pick']
    assert prod['anchor_key'] == fp['key'] and np.linalg.norm(np.subtract(prod['p'], fp['p'])) <= prod['r'] + 1e-9


def test_rl_determinism_and_resume(tmp_path, rl_env):
    a = simulate(tmp_path / 'a', 'rl', 0)
    b = simulate(tmp_path / 'b', 'rl', 0)
    assert json.dumps(a.st.evals, sort_keys=True) == json.dumps(b.st.evals, sort_keys=True)
    simulate(tmp_path / 'c', 'rl', 0, stop_after=(4, 'plan'))
    c = simulate(tmp_path / 'c', 'rl', 0)
    assert json.dumps(c.st.evals, sort_keys=True) == json.dumps(a.st.evals, sort_keys=True)
    assert c.st.info['production'] == a.st.info['production']


def test_rl_shares_batch1_with_baselines(tmp_path, rl_env):
    a = simulate(tmp_path / 'rl', 'rl', 0)
    b = simulate(tmp_path / 'local', 'local', 0)
    assert [e['job_id'] for e in a.st.evals[:8]] == [e['job_id'] for e in b.st.evals[:8]]


def test_zero_guess():
    anchor = np.linspace(-0.3, 0.3, DIM)
    z = rl.zero_guess(qss_rows(), anchor, runtime(), RLFAST, FAST)
    assert np.linalg.norm(np.subtract(z['p'], anchor)) <= RLFAST.r0 + 1e-9 and StubEnv().feasible(z['p'])
    assert all(m['n_drv_rows'] == 0 for m in z['critic']['members'])
    z2 = rl.zero_guess(qss_rows(), anchor, runtime(), RLFAST, FAST)
    assert z2['p'] == z['p']


def test_qss3_sweeps():
    ps = qss3.sweep_ps([np.zeros(DIM), np.full(DIM, 0.95)])
    assert len(ps) == 2 * DIM * 2 - DIM and all(np.all(np.abs(p) <= 1) for p in ps)
    rows = qss3.rows([{'p': [0.] * DIM, 'qss_s': 200., 'q1': 0., 'setup_key': 'x'},
                      {'p': [0.] * DIM, 'qss_s': 84., 'q1': 0., 'setup_key': 'y'}], QREF)
    assert [r['setup_key'] for r in rows] == ['y'] and rows[0]['y_qss'] == pytest.approx(100 * 1 / 83)
