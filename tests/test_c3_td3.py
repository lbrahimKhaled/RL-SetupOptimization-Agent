"""C3 TD3 test pieces on synthetic data: person halves, distance budget, budgeted normalised ascent, bootstrap."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import critic_c3_td3 as TD                                                            # noqa: E402


def _d(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(n=n, data_hash='x', person=rng.integers(0, 40, n), game=rng.integers(0, 2, n),
                           track_key=np.array(['a', 'b'], object)[rng.integers(0, 2, n)],
                           p=np.clip(rng.normal(0, .3, (n, 15)), -1, 1))


def test_person_splits_halves_and_swap():
    d = _d()
    sp = TD.person_splits(d, 3)
    assert len(sp) == 6
    for a, b in sp:
        assert not (a & b).any() and (a | b).all()
        assert not set(d.person[a]) & set(d.person[b])
    assert np.array_equal(sp[0][0], sp[1][1])
    assert np.array_equal(TD.person_splits(d, 3)[2][0], sp[2][0])        # deterministic


def test_budget_and_ascent_freeze_and_step_length(monkeypatch):
    d = _d()
    B = np.arange(100, 200)
    ctx = np.arange(100, 110)
    bud = TD.budget(d, B, ctx)
    assert all(np.isfinite(D) and D > 0 for _, D in bud)
    assert np.allclose(TD._nn_dist(d.p[ctx], bud), 0., atol=1e-6)   # start points are B setups (1e-8 rounding)

    class Lin:                                                     # q = w . p: constant direction
        w = np.r_[1., np.zeros(14)]

        def grad(self, P, mode='q1'):
            return np.tile(self.w, (len(P), 1))
    import rlsetup.critic.knobs as K
    monkeypatch.setattr(K, 'knob_feasibility', lambda p: np.ones(len(p)))
    snaps, Pf, steps = TD.ascend(Lin(), d.p[ctx].copy(), bud, max_steps=30)
    moved = np.linalg.norm(Pf - d.p[ctx], axis=1)
    Ds = np.array([b[1] for b in bud])
    assert (TD._nn_dist(Pf, bud) <= Ds + 1e-12).all()             # frozen inside the budget
    unclipped = np.abs(Pf[:, 0]) < 1 - 1e-9
    assert np.allclose(moved[unclipped], .05 * steps[unclipped])   # normalised steps of 0.05
    assert set(snaps) == set(TD.TT['t_grid'])
    rng = np.random.default_rng(0)
    _, Pr, sr = TD.ascend(None, d.p[ctx].copy(), bud, direction='random', rng=rng, cap=steps, max_steps=30)
    assert np.array_equal(sr, steps)                               # random control: same step count


def test_strat_boot_point_and_spread():
    rng = np.random.default_rng(1)
    items = [(rng.normal(1., 1., 100), rng.integers(0, 20, 100)) for _ in range(3)]
    pt, bs = TD.strat_boot(items, 300, 0)
    assert abs(pt - np.mean(np.concatenate([v for v, _ in items]))) < 1e-12
    assert np.nanstd(bs) > 0 and abs(np.nanmean(bs) - pt) < .1
