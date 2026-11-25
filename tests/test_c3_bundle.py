"""C3 bundle: save/load round trip behind the TD3 interface, Barcelona head binding, roles, per-game support box,
the extended hard rule (C3-R15). Synthetic models only."""
import numpy as np
import pytest
import torch
from rlsetup.critic.c3_bundle import C3Bundle, hard_rule, save_c3_bundle
from rlsetup.critic.c3_models import TwinCritic, build_member, with_style
from rlsetup.critic.c3_segment import SegData, SegFitted, SegmentCritic
from rlsetup.critic.c3_config import BARCELONA_TARGET
from rlsetup.critic.model import BarcelonaHead
from rlsetup.critic.track_features import TrackScaler
from rlsetup.critic.train import Fitted

GAMES = ['F1 2020', 'F1 23', 'F1 24', 'F1 25', 'F1 26']
SPEC = {'arch': 'fused', 'widths': (32, 32), 'act': 'silu', 'layernorm': True, 'grouped': False}


def _scaler():
    s = TrackScaler(3.)
    s.mean, s.std = np.zeros(5), np.ones(5)
    return s


def _fits(kind='critic1', bcn=True):
    out = []
    for seed in (1, 2):
        m = build_member(SPEC, None, n_g=5, seed=seed)
        if kind == 'critic1':
            m = with_style(m, np.random.default_rng(seed).normal(size=(2, 9)), 2)
            with torch.no_grad():
                m.W1e.normal_()
        h = BarcelonaHead(seed=seed) if bcn else None
        if h is not None:
            with torch.no_grad():
                h.l2.weight.normal_()
        out.append(Fitted(kind=kind, model=m, nuis=None, encoder=None, scaler=_scaler(), support=(-np.ones(15) * .8, np.ones(15) * .8),
                          bcn=h, info={'seed': seed}))
    return out


def _save(tmp_path, kind='critic1', fits=None, **kw):
    rng = np.random.default_rng(0)
    P, G = rng.uniform(-.8, .8, (100, 15)), rng.integers(0, 5, 100)
    return save_c3_bundle(tmp_path / f'{kind}.pt', kind, fits or _fits(kind), member_spec=SPEC, sources=GAMES,
                          track_z_raw={BARCELONA_TARGET: np.ones(5), 'monza': -np.ones(5)}, z_provisional={}, p_train=P,
                          game_train=G, **kw), P, G


def test_round_trip_td3_interface_and_head_binding(tmp_path):
    fits = _fits()
    path, P, G = _save(tmp_path, fits=fits)
    b = C3Bundle.load(path, require_td3_q=True)
    for track in (BARCELONA_TARGET, 'monza'):
        cr = b.critic(track, 'F1 25')
        assert isinstance(cr, TwinCritic)
        st = b.state(track, None, 'F1 25')
        p = torch.as_tensor(P[:8], dtype=torch.float32)
        q1, q2 = cr(st.expand(8, -1), p)
        z, g = st[9:14].expand(8, -1), st[14:].expand(8, -1)
        e = fits[0].model.encode(st[:9].expand(8, -1), clip=True)
        ref = fits[0].model(p, z, g, e=e) + (fits[0].bcn(p) if track == BARCELONA_TARGET else 0.)
        assert torch.allclose(q1, -ref, atol=1e-6) and torch.allclose(cr.Q1(st.expand(8, -1), p), q1)
        assert torch.equal(cr.q_min(st.expand(8, -1), p), torch.minimum(q1, q2))
        hard_rule(cr, st, P[:256])
    lo, hi = b.support_box('F1 23')
    assert np.allclose(lo, P[G == 1].min(0)) and np.allclose(hi, P[G == 1].max(0))
    assert b.off_support(np.full(15, .9)) and not b.off_support(np.zeros(15))


def test_roles_and_hard_rule_failure(tmp_path):
    with pytest.raises(ValueError):
        _save(tmp_path, 'critic3', fits=_fits('critic3'), role='td3_q')
    path, P, _ = _save(tmp_path, 'critic3', fits=_fits('critic3', bcn=False))
    b = C3Bundle.load(path)
    with pytest.raises(ValueError):
        C3Bundle.load(path, require_td3_q=True)
    cr = b.critic('monza', None)
    st = b.state('monza')
    with torch.no_grad():
        cr.members[0].out.weight[:] = 0.                     # Q1 flat in p -> the hard rule must fail
    with pytest.raises(AssertionError):
        hard_rule(cr, st, P)
    with pytest.raises(ValueError):
        hard_rule(cr, st, P[:, :14])


def test_t3_bundle_segment_context(tmp_path):
    S = 50
    seg = SegData(ctx=np.random.default_rng(0).normal(size=(1, S, 7)), row_ctx=np.zeros(1, int), has_ctx=np.ones(1, bool),
                  y_time=None, resp=None, share=None, mu=None, keys=(f'F1 25/26|{BARCELONA_TARGET}', ))
    fits = [SegFitted(SegmentCritic(seed=s), None, None, _scaler(), seg, support=(-np.ones(15), np.ones(15)), info={})
            for s in (3, 4)]
    path, P, _ = _save(tmp_path, 't3_style_off', fits=fits)
    b = C3Bundle.load(path)
    cr = b.critic(BARCELONA_TARGET, 'F1 26')
    st = b.state(BARCELONA_TARGET, None, 'F1 26')
    p = torch.as_tensor(P[:4], dtype=torch.float32)
    ref = fits[0].model(p, st[9:14].expand(4, -1), st[14:].expand(4, -1), torch.as_tensor(seg.ctx[0], dtype=torch.float32).expand(4, S, 7))
    assert torch.allclose(cr.Q1(st.expand(4, -1), p), -ref, atol=1e-5)
    hard_rule(cr, st, P)
    other = b.critic('monza', 'F1 26')                      # no geometry for the key -> position-only context
    assert not torch.allclose(other.Q1(st.expand(4, -1), p), cr.Q1(st.expand(4, -1), p))
