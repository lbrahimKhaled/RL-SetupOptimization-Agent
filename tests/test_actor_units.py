"""A1 actor: shape / box, hard rule, lambda normalisation, anchors, projection, determinism, frozen critic, the one
scoring path vs `C3Bundle.critic`, lift penalty vs `lift_warnings`, bundle round trip, resume. Synthetic models only
(the delivered-bundle and data-row checks are in test_actor_data.py and skip without the artefacts)."""
import itertools
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from ocd_lap import aero_map
from rlsetup.actor.anchors import Pools, build_topsets, min_sq_dist, project, top_k
from rlsetup.actor.bundle import ActorBundle, save_actor
from rlsetup.actor.config import ActorConfig, arms
from rlsetup.actor.model import Actor, lift_cl, lift_warn, penalties
from rlsetup.actor.score import TwinScore
from rlsetup.actor.train import grad_norm_median, lam_of, train_actor
from rlsetup.critic.c3_bundle import C3Bundle
from rlsetup.critic.c3_config import BARCELONA_TARGET
from rlsetup.critic.config import KNOB_ORDER
from test_c3_bundle import _fits, _save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

N_IN = 19
FAST = ActorConfig(hidden=(32, 32), batch=64, steps=200, log_steps=(200,))


def _states(n, seed=0):
    rng = np.random.default_rng(seed)
    S = rng.normal(size=(n, N_IN)).astype(np.float32)
    S[:, 14:] = np.eye(5)[rng.integers(0, 5, n)]
    U = S.copy()
    U[:, 14:] = .2
    return S, U


def _twin():
    return TwinScore.from_fits(_fits('critic1'))


def test_arms_grid():
    a = arms()
    assert len(a) == 23 and len({x.name for x in a}) == 23


def test_output_shape_order_and_box():
    lo, hi = -np.linspace(.2, .9, 15), np.linspace(.1, .8, 15)
    act = Actor(N_IN, lo, hi, (32, 32), seed=0)
    with torch.no_grad():
        for m in act.net:
            if isinstance(m, torch.nn.Linear):
                m.weight.mul_(50.)                    # saturate the tanh
        out = act(torch.as_tensor(_states(500)[0])).numpy()
    assert out.shape == (500, len(KNOB_ORDER)) == (500, 15)
    assert (out >= lo - 1e-6).all() and (out <= hi + 1e-6).all()


def test_hard_rule_every_knob_gradient_reaches_actor_and_critic_frozen():
    sc = _twin()
    before = [q.detach().clone() for q in sc.parameters()]
    S, U = _states(256)
    bm = np.arange(256) % 3 == 0
    act = Actor(N_IN, -np.ones(15) * .8, np.ones(15) * .8, (32, 32), seed=1)
    pi = act(torch.as_tensor(S))
    assert pi.shape[-1] == 15
    for mode in ('q1', 'qmin'):
        act.zero_grad()
        sc.score(pi, torch.as_tensor(S), bm, mode).sum().backward(retain_graph=True)
        gb = act.net[-1].bias.grad                  # one bias per output knob: every knob's gradient reaches the actor
        assert gb.shape == (15,) and (gb.abs() > 1e-8).all()
    g = sc.grad(pi.detach().numpy(), S, bm, 'q1')   # the critic uses all 15 outputs
    assert (np.abs(g).mean(0) > 1e-6).all()
    P = np.random.default_rng(0).uniform(-.5, .5, (256, 15))
    train_actor(sc, S, U, bm, P, -np.ones(15) * .8, np.ones(15) * .8, mode='qmin', anchor='own', lam=.5, k_ref=1e5,
                cfg=FAST, seed=3)
    assert all(torch.equal(a, b) and not b.requires_grad for a, b in zip(before, sc.parameters()))


class _Linear:
    """q = w^T p (a critic whose gradient is w everywhere)."""

    def __init__(self, w):
        self.w = torch.as_tensor(w, dtype=torch.float32)

    def score(self, p, S, bmask, mode='q1'):
        return p @ self.w

    def grad(self, P, S, bmask, mode='q1'):
        return np.tile(self.w.numpy().astype(float), (len(P), 1))

    def parameters(self):
        return iter(())


@pytest.mark.parametrize('alpha', [0.5, 2.0])
def test_lambda_normalisation_linear_critic(alpha):
    """A1: at the fixed point of -lam w^T pi + mean_k (pi - p)^2, |pi - p| = 7.5 lam |w| = alpha D*_ref."""
    w = np.random.default_rng(1).normal(size=15)
    sc = _Linear(w)
    S, U = _states(512, seed=2)
    P = np.tile(np.random.default_rng(3).uniform(-.3, .3, 15), (512, 1))
    G = grad_norm_median(sc, S, np.zeros(512, bool), P, 'q1')
    assert G == pytest.approx(np.linalg.norm(w), rel=1e-5)
    dref = .3
    lam = lam_of(alpha, dref, G)
    cfg = ActorConfig(hidden=(32, 32), batch=128, steps=3000, log_steps=(3000,), kb_weight=0., lift_weight=0.,
                      lr=1e-3)
    act, log = train_actor(sc, S, U, np.zeros(512, bool), P, -np.ones(15) * 4, np.ones(15) * 4, mode='q1',
                           anchor='own', lam=lam, cfg=cfg, seed=0, dstar_ref=dref)
    with torch.no_grad():
        disp = np.linalg.norm(act(torch.as_tensor(S)).numpy() - P, axis=1).mean()
    assert disp == pytest.approx(alpha * dref, rel=.10)
    assert log['curve'][-1]['disp_over_dstar_ref'] == pytest.approx(alpha, rel=.10)


def test_lambda_zero_alpha():
    assert lam_of(0., 1., 1.) == 0. and lam_of(1., .6, .8) == pytest.approx(.6 / 6.)


def test_topset_rule_cell_layout_game_and_uniform():
    rng = np.random.default_rng(0)
    # cell (0, 'a'): 20 setups; cell (1, 'a'): 3 setups; cell (2, 'b'): 2 setups
    P = np.concatenate([rng.uniform(-1, 1, (20, 15)), rng.uniform(-1, 1, (3, 15)), rng.uniform(-1, 1, (2, 15))])
    game = np.r_[np.zeros(20, int), np.ones(3, int), 2 * np.ones(2, int)]
    lay = np.array(['a'] * 23 + ['b'] * 2, object)
    pools = Pools(P, game, lay)
    fn = lambda Q, S, bm: -Q[:, 0]                     # higher score = smaller knob 0
    S = np.zeros((5, 3), np.float32)
    q_game = np.array([0, 1, 2, 2, 0])
    q_lay = np.array(['a', 'a', 'b', 'zz', 'a'], object)
    uni = np.array([False, False, False, False, True])
    sets, mask, idx, info = build_topsets(fn, S, np.zeros(5, bool), q_game, q_lay, uni, pools, .25, 5)
    def members(i):
        return sets[idx[i]][mask[idx[i]]]
    m0 = members(0)                                    # own cell, 20 -> top ceil(5) = 5 smallest knob 0
    assert len(m0) == top_k(20, .25, 5) == 5
    assert np.allclose(np.sort(m0[:, 0]), np.sort(P[:20, 0])[:5], atol=1e-6)
    m1 = members(1)                                    # cell of 3 < 5 -> layout 'a' (23) -> ceil(5.75) = 6
    assert len(m1) == 6 and np.allclose(np.sort(m1[:, 0]), np.sort(P[:23, 0])[:6], atol=1e-6)
    assert len(members(2)) == 2                        # layout 'b' has 2 -> all of it
    assert len(members(3)) == 2                        # unknown layout -> the game's pool (game 2)
    assert len(members(4)) == 6 and idx[4] == idx[1]   # uniform -> layout across games, shared ranking
    assert info['pool_source_counts'] == {'cell': 1, 'layout': 2, 'game': 1}
    d = min_sq_dist(torch.as_tensor(m0[:1]).repeat(2, 1), torch.as_tensor(sets[[idx[0], idx[0]]]),
                    torch.as_tensor(mask[[idx[0], idx[0]]]))
    assert torch.allclose(d, torch.zeros(2))


def test_projection_returns_feasible_points():
    rng = np.random.default_rng(0)
    feas = lambda Q: np.atleast_2d(Q)[:, 0] <= 0.
    sets = np.stack([np.r_[rng.uniform(.1, .5, (2, 15)), rng.uniform(-1, -.1, (4, 15))]]).astype(np.float32)
    sets[0, :2, 0] = np.abs(sets[0, :2, 0])           # two infeasible members (nearest ones), skipped
    mask = np.ones((1, 6), bool)
    P = rng.uniform(-1, 1, (50, 15))
    Pp, infeas, moved, skips = project(P, sets, mask, np.zeros(50, int), feas, 20)
    assert feas(Pp).all()
    assert np.array_equal(infeas, ~feas(P)) and np.allclose(Pp[~infeas], P[~infeas]) and (moved[~infeas] == 0).all()
    assert (Pp[infeas, 0] > -1e-5).all()               # bisection lands at the boundary, not at the anchor
    # with the real constraints: lift corner pulled back to a feasible anchor
    from rlsetup.actor.model import feasible
    corner = np.zeros((1, 15))
    for k, v in (('aero_level', 1.), ('aero_front_share', -1.), ('ride_height_front_m', -1.), ('rake_m', -1.)):
        corner[0, KNOB_ORDER.index(k)] = v
    anchor = np.zeros((1, 1, 15), np.float32)
    assert feasible(anchor[0]).all()
    if not feasible(corner)[0]:
        Pp, infeas, _, _ = project(corner, anchor, np.ones((1, 1), bool), np.zeros(1, int), feasible)
        assert infeas[0] and feasible(Pp).all()


def test_determinism_given_seed():
    sc = _twin()
    S, U = _states(128)
    P = np.random.default_rng(0).uniform(-.5, .5, (128, 15))
    kw = dict(mode='q1', anchor='own', lam=.3, k_ref=1e5, cfg=FAST)
    a1, l1 = train_actor(sc, S, U, np.zeros(128, bool), P, -np.ones(15), np.ones(15), seed=7, **kw)
    a2, l2 = train_actor(sc, S, U, np.zeros(128, bool), P, -np.ones(15), np.ones(15), seed=7, **kw)
    a3, _ = train_actor(sc, S, U, np.zeros(128, bool), P, -np.ones(15), np.ones(15), seed=8, **kw)
    assert all(torch.equal(a1.state_dict()[k], a2.state_dict()[k]) for k in a1.state_dict())
    assert l1['curve'] == l2['curve']
    assert not torch.equal(a1.net[0].weight, a3.net[0].weight)


@pytest.mark.parametrize('mode', ['q1', 'qmin'])
def test_one_scoring_path_equals_c3bundle_critic(tmp_path, mode):
    path, P, _ = _save(tmp_path, fits=_fits('critic1'))
    b = C3Bundle.load(path)
    ts = TwinScore.from_bundle(b)
    p = torch.as_tensor(P[:16], dtype=torch.float32)
    style = np.random.default_rng(0).normal(size=12)
    rows, bms, ref = [], [], []
    for track in (BARCELONA_TARGET, 'monza'):
        for src in ('F1 25', None):
            st = b.state(track, None, src).expand(16, -1)
            cr = b.critic(track, src)
            ref.append(cr.Q1(st, p) if mode == 'q1' else cr.q_min(st, p))
            rows.append(st)
            bms.append(np.full(16, track == BARCELONA_TARGET))
    got = ts.score(p.repeat(4, 1), torch.cat(rows), np.concatenate(bms), mode)   # mixed tracks in one batch
    assert torch.allclose(got, torch.cat(ref), atol=1e-6, rtol=0)
    del style


def test_penalties_and_lift_cl_vs_lift_warnings_corners():
    """A7b: lift_cl > CL_MAX on an axle <=> lift_warnings fires, on all 2^15 corners of a box and random points."""
    lo, hi = -np.ones(15) * .9, np.ones(15)
    C = np.array(list(itertools.product((0, 1), repeat=15)), float)
    C = lo + C * (hi - lo)
    pred = (lift_cl(C) > aero_map.CL_MAX).any(1)
    assert np.array_equal(pred, lift_warn(C))
    assert pred.any() and not pred.all()
    R = np.random.default_rng(0).uniform(-1, 1, (2000, 15))
    assert np.array_equal((lift_cl(R) > aero_map.CL_MAX).any(1), lift_warn(R))
    t = torch.as_tensor(C[pred][:4], dtype=torch.float32).requires_grad_(True)
    pk, pl = penalties(t, 1e5)
    assert (pl > 0).all()
    pl.sum().backward()
    assert t.grad.abs().sum() > 0


def test_bundle_round_trip(tmp_path):
    act = Actor(N_IN, -np.ones(15) * .7, np.ones(15) * .6, (32, 32), seed=4)
    crit = tmp_path / 'critic.pt'
    crit.write_bytes(b'x')
    from rlsetup.actor.bundle import sha256_file
    path = save_actor(tmp_path / 'a.pt', act, {'critic_bundle_sha256': sha256_file(crit), 'arm': 'top_a1_q1'})
    b = ActorBundle.load(path)
    S = _states(10)[0]
    with torch.no_grad():
        assert np.allclose(b.act(S), act(torch.as_tensor(S)).numpy(), atol=0)
    b.check_critic(crit)
    crit.write_bytes(b'y')
    with pytest.raises(ValueError):
        b.check_critic(crit)
    assert b.meta['knob_order'] == list(KNOB_ORDER) and b.meta['hidden'] == [32, 32]


def test_resume_skips_finished_jobs(tmp_path):
    import actor_a1 as A
    (tmp_path / 'jobs').mkdir()
    jobs = [dict(id='j0', run=0, x=1), dict(id='j1', run=1, x=2)]
    todo = A._todo([dict(j) for j in jobs], {'code': 'c'}, tmp_path)
    assert [j['id'] for j in todo] == ['j0', 'j1']
    j0 = todo[0]
    import json
    (tmp_path / 'jobs' / 'j0.json').write_text(json.dumps({'hash': j0['hash']}))
    (tmp_path / 'jobs' / 'j0.npz').write_bytes(b'')
    assert [j['id'] for j in A._todo([dict(j) for j in jobs], {'code': 'c'}, tmp_path)] == ['j1']
    assert [j['id'] for j in A._todo([dict(j) for j in jobs], {'code': 'other'}, tmp_path)] == ['j0', 'j1']
