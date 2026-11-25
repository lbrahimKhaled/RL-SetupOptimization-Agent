"""T3 segment critic: hard rule, style init equality, track-only ablation, twins, segment targets (synthetic only)."""
import numpy as np
import pytest
import torch
from rlsetup.critic.c3_segment import SegmentCritic
from rlsetup.critic.config import KNOB_ORDER


def _x(n=128, S=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, 15, generator=g) * 2 - 1, torch.randn(n, 5, generator=g), torch.eye(5)[torch.zeros(n, dtype=torch.long)],
            torch.randn(n, S, 7, generator=g))


def test_hard_rule_segment_critic():
    m = SegmentCritic(seed=1)
    p, z, g, c = _x()
    p.requires_grad_(True)
    (-m(p, z, g, c)).sum().backward()
    gr = p.grad.abs().mean(0)
    assert p.shape[-1] == len(KNOB_ORDER) and torch.isfinite(gr).all() and (gr > 1e-6).all()


def test_track_only_ablation_ignores_p_and_style_init_equality():
    m = SegmentCritic(use_p=False, seed=2)
    p, z, g, c = _x()
    p.requires_grad_(True)
    m(p, z, g, c).sum().backward()
    assert p.grad is None or torch.equal(p.grad, torch.zeros_like(p))    # p never enters the graph
    base = SegmentCritic(seed=3)
    st = SegmentCritic(**base.cfg, n_e=2, seed=0)
    st.load_state_dict({k: v for k, v in base.state_dict().items() if k not in ('W1e', 'W', 'e_low', 'e_high')}, strict=False)
    with torch.no_grad():
        st.W.copy_(torch.randn(2, 9))
        q = st(p.detach(), z, g, c, e=st.encode(torch.randn(128, 9)))
    assert torch.allclose(q, base(p.detach(), z, g, c), atol=1e-7)


def test_lap_cost_is_inner_product_with_summed_segment_vectors():
    m = SegmentCritic(seed=4)
    p, z, g, c = _x(8)
    with torch.no_grad():
        a, b = m.setup_vec(p, z, g), m.seg_vecs(c, z, g)
        per_seg = (a[:, None, :] * b[:, :, 0, :]).sum(-1).sum(-1)
        assert torch.allclose(m(p, z, g, c), m.b + per_seg, atol=1e-5)


def test_segment_twin_interface():
    from rlsetup.critic.c3_segment import BoundSegment, SegData, SegFitted
    from rlsetup.critic.c3_models import TwinCritic
    S = 50
    seg = SegData(ctx=np.random.default_rng(0).normal(size=(1, S, 7)), row_ctx=np.zeros(1, int), has_ctx=np.ones(1, bool),
                  y_time=None, resp=None, share=None, mu=None, keys=('G|x', ))
    fits = [SegFitted(SegmentCritic(seed=s), None, None, None, seg) for s in (5, 6)]
    from rlsetup.critic.c3_segment import segment_twin
    tw = segment_twin(fits, 'G|x')
    assert isinstance(tw, TwinCritic) and all(isinstance(m, BoundSegment) for m in tw.members)
    state = torch.cat([torch.randn(4, 9), torch.randn(4, 5), torch.eye(5)[[0, 1, 2, 3]]], -1)
    a = (torch.rand(4, 15) * 2 - 1).requires_grad_(True)
    q1, q2 = tw(state, a)
    assert q1.shape == (4, ) and torch.allclose(tw.Q1(state, a), q1) and not torch.allclose(q1, q2)
    with torch.no_grad():
        ref = -fits[0].model(a, state[:, 9:14], state[:, 14:], torch.as_tensor(seg.ctx[0], dtype=torch.float32).expand(4, S, 7))
    assert torch.allclose(q1, ref, atol=1e-6)
    tw.Q1(state, a).sum().backward()
    assert (a.grad.abs().mean(0) > 0).all()                 # hard rule through the TD3 interface
    s0 = state.clone().requires_grad_(True)
    tw.Q1(s0, a.detach()).sum().backward()
    assert torch.equal(s0.grad[:, :9], torch.zeros(4, 9))   # style-off T3: dq/ds~ = 0
    with pytest.raises(ValueError):
        TwinCritic([fits[0].model, fits[0].model])
