"""A2 round 2 (rlsetup/a2: labels, stochastic_laps, critic2, actor2, qss_batch). The pure parts run anywhere; the
parts that map setups need the sf70h_f1 car and the actor-a1 worktree and are skipped otherwise.
Run: PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python -m pytest -q tests/test_a2_round2.py
"""
import math
import numpy as np
import pytest
import torch

from rlsetup.a2 import labels as L, critic2, actor2
from rlsetup.a2.config import EvalConfig


def ep(seed, clean, lap=87.):
    return {'seed': seed, 'clean': clean, 'lap_times_s': [lap + .01 * seed] if clean else []}


# --- labels (0b.7) ------------------------------------------------------------------------------------------------
def test_label7_first_seven_clean_in_seed_order():
    sto = [ep(s, s not in (1, 4)) for s in range(12)][::-1]          # unsorted on purpose
    lab = L.label7(sto)
    assert lab['reliable'] and lab['n_clean'] == 7 and lab['attempts'] == 9
    assert lab['laps_s'] == [87. + .01 * s for s in (0, 2, 3, 5, 6, 7, 8)]
    assert math.isclose(lab['mean7_s'], np.mean(lab['laps_s'])) and lab['best7_s'] == 87.
    assert math.isclose(lab['clean_rate'], 7 / 9)


def test_label7_unreliable_after_cap():
    sto = [ep(s, s % 5 == 0) for s in range(40)]                     # 6 clean in the first 30
    lab = L.label7(sto)
    assert not lab['reliable'] and lab['attempts'] == 30 and lab['n_clean'] == 6 and lab['complete']
    assert math.isnan(lab['mean7_s'])
    part = L.label7(sto[:10])
    assert not part['complete']                                      # more episodes needed


def test_stochastic_laps_round1_and_round2(monkeypatch):
    from rlsetup.a2 import job
    pattern = {s: s % 3 != 2 for s in range(100)}                    # 2 of 3 clean
    monkeypatch.setattr(job, 'run_episode', lambda m, e, deterministic, seed, n_laps: (ep(seed, pattern[seed]), None))
    r1 = job.stochastic_laps(None, None, EvalConfig())
    assert [x['seed'] for x in r1] == list(range(10))
    r2 = job.stochastic_laps(None, None, EvalConfig(sto_until_clean=7, sto_max=30))
    assert sum(x['clean'] for x in r2) == 7 and len(r2) == 10 and r2[-1]['clean']
    pattern.update({s: False for s in range(100)})
    r3 = job.stochastic_laps(None, None, EvalConfig(sto_until_clean=7, sto_max=30))
    assert len(r3) == 30


def _row(name, seed, mean7, det, key, control=False, reliable=True):
    return {'name': name, 'seed': seed, 'mean7_s': mean7 if reliable else math.nan, 'det_mean_s': det,
            'reliable': reliable, 'setup_key': key, 'is_control': control, 'qss_s': 84.}


def test_relabel_control_over_seeds_and_sigma():
    rows = [_row('r5_ft', 0, 87.0, 85.0, 'r5', True), _row('r5_ft', 1, 87.4, 85.4, 'r5', True),
            _row('x', 0, 86.6, math.nan, 'x'), _row('x', 1, 86.8, math.nan, 'x'), _row('y', 0, 0., 85.2, 'y', reliable=False)]
    s = L.relabel(rows, 84.)
    assert math.isclose(s['control_sto_s'], 87.2) and math.isclose(s['control_det_s'], 85.2)
    assert math.isclose(rows[2]['y_drv'], 100 * (86.6 - 87.2) / 87.2)
    assert math.isnan(rows[4]['y_drv']) and math.isclose(rows[4]['g_det'], 0.)
    assert math.isclose(s['sigma_drv_s'], math.sqrt((np.var([87, 87.4], ddof=1) + np.var([86.6, 86.8], ddof=1)) / 2))
    assert s['sigma_drv_dof'] == 2


def test_row_from_result_drops_repeat_from_control():
    spec = {'group': 'C0', 'name': 'r5_ft_repeat', 'seed': 0, 'finetune': True, 'physical': [0.] * 15,
            'critic': {'q1': 0.}, 'tag': 'a4_repeat'}
    res = {'job': 'j', 'p_applied': [0.] * 15, 'qss_lap_s': 84., 'status': 'clean5', 'report': {'flying_s': [85.]}}
    lab = L.label7([ep(s, True) for s in range(7)])
    assert not L.row_from_result(res, spec, lab, 1)['is_control']
    assert L.row_from_result(res, dict(spec, name='r5_ft', tag=''), lab, 1)['is_control']


# --- critic2 ------------------------------------------------------------------------------------------------------
def test_folds_grouped_and_balanced():
    f = critic2.folds(['a', 'a', 'b', 'c', 'd', 'e'], ['a', 'q1', 'q2', 'q3'], 5, 0)
    assert set(f) == {'a', 'b', 'c', 'd', 'e', 'q1', 'q2', 'q3'}
    assert sorted(f[k] for k in 'abcde') == [0, 1, 2, 3, 4]


def test_metrics_and_linear_baselines():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (60, 3))
    y = 1. + X @ np.array([2., -1., .5])
    m = critic2.metrics(y, y, 2., n_boot=50)
    assert math.isclose(m['r2'], 1.) and math.isclose(m['spearman'], 1.) and m['rmse_s'] == 0.
    w = critic2.ridge_fit(X, y, 1e-9)
    assert np.allclose(critic2.ridge_pred(w, X), y, atol=1e-6)
    d = rng.uniform(0, 1, 60)
    b = critic2.base3_fit(X[:, 0], d, .3 + 2 * X[:, 0] + 4 * d)
    assert np.allclose(b, [.3, 2., 4.])
    D = critic2.nearest_dist(X[:3], X[:3], ['a', 'b', 'c'], ['a', 'b', 'c'])
    assert np.all(D > 0)


def test_gp_ard_interpolates_smooth_function():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (40, 2))
    y = np.sin(2 * X[:, 0])                       # second input irrelevant
    gp = critic2.GP().fit(X, y, restarts=2)
    Xt = rng.uniform(-1, 1, (20, 2))
    assert np.sqrt(np.mean((gp.predict(Xt) - np.sin(2 * Xt[:, 0])) ** 2)) < .1
    assert gp.th[1] > gp.th[0]                    # longer length scale on the irrelevant input


def test_two_head_residual_and_fit():
    cfg = critic2.CriticConfig(lr=1e-2)
    rng = np.random.default_rng(0)
    Xq = rng.uniform(-1, 1, (200, 3))
    yq = Xq[:, 0] ** 2 + Xq[:, 1]
    Xd = Xq[:30]
    yd = yq[:30] + .5
    m, snaps = critic2.fit_mlp(Xq, yq, Xd, yd, 'residual', 1., (1, 800), cfg, 0)
    q0, d0 = critic2.predict(m, snaps[1], Xq)
    q1, d1 = critic2.predict(m, snaps[800], Xq)
    assert np.mean((q1 - yq) ** 2) < .1 * np.mean((q0 - yq) ** 2)
    assert abs(np.mean(d1[:30] - q1[:30]) - .5) < .1             # the residual head carries the offset
    m2, s2 = critic2.fit_mlp(Xq, yq, Xd, yd, 'residual', 1., (800,), cfg, 0)
    assert all(torch.equal(a, b) for a, b in zip(s2[800].values(), snaps[800].values()))   # deterministic


# --- actor2 -------------------------------------------------------------------------------------------------------
def test_ball_project_and_radius_schedule():
    A = np.zeros((2, 3))
    A[1, 0] = 1.
    P = np.array([[0., .1, 0.], [1., -.9, 0.]])
    out, idx, d = actor2.ball_project(P, A, .3)
    assert np.allclose(out[0], P[0]) and idx.tolist() == [0, 1]
    assert np.allclose(out[1], [1., -.3, 0.]) and math.isclose(d[1], .9)
    assert math.isclose(actor2.next_radius(.3, True), .45) and math.isclose(actor2.next_radius(.3, False), .15)
    assert actor2.next_radius(.5, True) == .6 and actor2.next_radius(.15, False) == .15


def test_optimise_moves_toward_better_score_within_bc():
    pytest.importorskip('ocd_lap.aero_map')
    from rlsetup.a2.config import ACTOR_WORKTREE
    if not ACTOR_WORKTREE.exists():
        pytest.skip('actor worktree missing')

    class Lin:                                   # y_drv_hat = -p_0 (larger p_0 = faster)
        def np(self, P, k=0):
            return -np.asarray(P)[:, 0]

        def s(self, P, k=0):
            return P[:, 0]
    a = np.zeros((1, 15))
    cfg = actor2.Actor2Config(steps=400)
    G = 1.                                        # |grad s| of the linear score
    P = actor2.optimise(Lin(), a.copy(), a, actor2.lam_of(1., .3, G), 1e9, cfg)
    assert abs(P[0, 0] - .3) < .03                # A1 calibration: displacement ~ alpha r along the gradient
    assert np.all(np.abs(P[0, 1:]) < .05)
    P2 = actor2.optimise(Lin(), a.copy(), a, actor2.lam_of(.5, .3, G), 1e9, cfg)
    assert abs(P2[0, 0] - .15) < .03


def test_forward_check_uses_new_setups_only():
    from rlsetup.a2.dataset import forward_check

    def r(key, rnd, y, p0, control=False, reliable=True):
        return {'setup_key': key, 'round': rnd, 'y_drv': y, 'p': [p0] + [0.] * 14, 'is_control': control,
                'reliable': reliable}
    rows = [r('r5', 1, 0., 0., True), r('old', 1, -1., 5.),
            r('r5', 2, .3, 0., True), r('r5', 2, -.3, 0., True), r('old', 2, 2., 5.), r('old', 2, -2., 5.),
            r('a', 2, -.5, 1.), r('a', 2, -.7, 1.), r('b', 2, 0., 2.), r('c', 2, .5, 3.), r('d', 2, 9., 4., reliable=False)]
    out = forward_check(rows, 2, lambda P: P[:, 0])      # predicts y = p0: increasing with p0, as are a < b < c
    assert out['new_setups'] == {'n': 3, 'spearman': 1.}
    assert out['all_rows']['n'] == 8 and out['all_rows']['spearman'] < 1.
