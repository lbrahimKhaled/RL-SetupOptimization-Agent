"""C3 models and TD3 twins: hard rule (section 0.2 / C3-R15), critic-1 init ([ARCH] 1), twin separability and no
shared parameters (C3-T1), state interface (C3-T2), smoothing isolation (C3-T5), determinism. Synthetic data only."""
from pathlib import Path
import numpy as np
import pytest
import torch
from rlsetup.critic.c2_config import C2bConfig, FineTuneConfig, PretrainConfig
from rlsetup.critic.c2data import load_c2data
from rlsetup.critic.c3_models import (DeepGroupCritic, FusedCritic, TwinCritic, build_member, n_params, with_style)
from rlsetup.critic.c3_train import Smoothing, finetune_twins, pretrain_twins
from rlsetup.critic.config import KNOB_ORDER
from rlsetup.critic.groups import pca_groups
from rlsetup.critic.model import GroupCritic
from c2b_fixture import write_c2b_dataset

SPECS = {'group_c2': {'arch': 'group_c2', 'hidden': 16},
         'fused': {'arch': 'fused', 'widths': (32, 32)},
         'fused_relu': {'arch': 'fused', 'widths': (32,), 'act': 'relu', 'layernorm': False, 'init': 'torch'},
         'td3_paper': {'arch': 'fused', 'widths': (40, 30), 'act': 'relu', 'layernorm': False, 'reinject': True, 'init': 'torch'},
         'td3_paper_ln': {'arch': 'fused', 'widths': (40, 30), 'act': 'silu', 'layernorm': True, 'reinject': True, 'init': 'torch'},
         'group_deep': {'arch': 'group_deep', 'width': 8, 'depth': 2}}
GROUPS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14))
FAST = C2bConfig(pretrain=PretrainConfig(max_epochs=6, patience=3, weight_decay_grid=(0.,)),
                 finetune=FineTuneConfig(max_steps=20, patience=5, l2_grid=(1e-3,)))


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    torch.set_num_threads(1)
    return load_c2data(write_c2b_dataset(tmp_path_factory.mktemp('c3m'), n_persons=24))


def _train_rows(d):
    return np.flatnonzero(d.person % 5 != 0)


def _ctx(n, n_g=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(n, 15, generator=g) * 2 - 1
    z = torch.randn(n, 5, generator=g)
    gg = torch.zeros(n, n_g)
    gg[:, 0] = 1
    return p, z, gg


@pytest.mark.parametrize('name', list(SPECS))
def test_hard_rule_every_knob_moves_q(name):
    m = build_member(SPECS[name], GROUPS, n_g=2, seed=3)
    with torch.no_grad():                              # a trained final layer is not 1e-3 small: lift it
        for q in m.parameters():
            if q.numel() and q.dim() >= 1 and q.abs().max() < 1e-2:
                q.add_(torch.randn(q.shape, generator=torch.Generator().manual_seed(1)) * .3)
    p, z, g = _ctx(256)
    p.requires_grad_(True)
    (-m(p, z, g)).sum().backward()
    grad = p.grad.abs().mean(0)
    assert p.shape[-1] == len(KNOB_ORDER) == 15
    assert torch.isfinite(grad).all() and (grad > 1e-6).all(), grad


@pytest.mark.parametrize('name', ['fused', 'td3_paper_ln', 'group_deep', 'group_c2'])
def test_critic1_equals_critic3_at_init(name):
    m = build_member(SPECS[name], GROUPS, n_g=2, seed=5)
    W = np.random.default_rng(0).normal(size=(2, 9))
    c1 = with_style(m, W, 2)
    p, z, g = _ctx(64)
    s = torch.randn(64, 9)
    with torch.no_grad():
        assert torch.allclose(c1(p, z, g, e=c1.encode(s)), m(p, z, g), atol=1e-7)


def test_twins_share_no_parameter_and_differ_at_init():
    a, b = (build_member(SPECS['fused'], None, 2, seed=s) for s in (1, 2))
    tw = TwinCritic([a, b])
    with pytest.raises(ValueError):
        TwinCritic([a, a])
    assert not torch.equal(a.lins[0].weight, b.lins[0].weight)
    state = torch.cat([torch.randn(4, 9), torch.randn(4, 5), torch.tensor([[1., 0.]] * 4)], -1)
    act = torch.rand(4, 15) * 2 - 1
    q1, q2 = tw(state, act)
    assert torch.equal(q1, tw.Q1(state, act)) and torch.equal(tw.q_min(state, act), torch.minimum(q1, q2))
    with pytest.raises(ValueError):
        tw.Q1(state, act[:, :14])


def test_critic3_ignores_style_in_the_state():
    a, b = (build_member(SPECS['group_c2'], GROUPS, 2, seed=s) for s in (1, 2))
    tw = TwinCritic([a, b])
    state = torch.cat([torch.randn(4, 9), torch.randn(4, 5), torch.tensor([[1., 0.]] * 4)], -1).requires_grad_(True)
    tw.Q1(state, torch.rand(4, 15)).sum().backward()
    assert torch.equal(state.grad[:, :9], torch.zeros(4, 9))


def test_joint_twins_equal_separate_fits(data):
    d, rows = data, _train_rows(data)
    kw = dict(cfg=FAST, data_seed=11, fixed_epochs=4, wd_grid=(1e-5,))
    joint = pretrain_twins(d, rows, SPECS['fused'], None, init_seeds=(1, 2), **kw)
    for k, s in enumerate((1, 2)):
        single = pretrain_twins(d, rows, SPECS['fused'], None, init_seeds=(s,), **kw)[0]
        for (n, a), (_, b) in zip(joint[k].model.state_dict().items(), single.model.state_dict().items()):
            assert torch.allclose(a, b, atol=1e-6), n
    ids = {id(q) for q in joint[0].model.parameters()} | {id(q) for q in joint[0].nuis.parameters()}
    assert not any(id(q) in ids for q in [*joint[1].model.parameters(), *joint[1].nuis.parameters()])


def test_deterministic_and_smoothing_isolated(data):
    d, rows = data, _train_rows(data)
    grp = pca_groups(d.p[rows], None, 4)
    a = pretrain_twins(d, rows, SPECS['group_c2'], grp, FAST, data_seed=3, init_seeds=(1, 2))
    b = pretrain_twins(d, rows, SPECS['group_c2'], grp, FAST, data_seed=3, init_seeds=(1, 2))
    for fa, fb in zip(a, b):
        for (n, x), (_, y) in zip(fa.model.state_dict().items(), fb.model.state_dict().items()):
            assert torch.equal(x, y), n
    s = pretrain_twins(d, rows, SPECS['group_c2'], grp, FAST, data_seed=3, init_seeds=(1, 2), smoothing=Smoothing())
    assert s[0].info['smoothing'] == {'sigma': .2, 'clip': .5}
    assert not torch.equal(s[0].model.W1p, a[0].model.W1p)


def test_finetune_keeps_inherited_weights_bit_identical(data):
    d, rows = data, _train_rows(data)
    ex = rows[d.exact[rows] & d.has_style[rows]]
    for name in ('fused', 'group_deep'):
        base = pretrain_twins(d, rows, SPECS[name], GROUPS, FAST, data_seed=1, init_seeds=(1, 2))
        c1 = finetune_twins(d, ex, base, FAST, data_seed=1)
        for b, f in zip(base, c1):
            sd_b = dict(b.model.named_parameters())
            for n, q in f.model.named_parameters():
                if n in ('W', 'W1e'):
                    continue
                assert torch.equal(q, sd_b[n]), (name, n)
            assert float(f.model.W1e.abs().sum()) > 0


def test_param_counts_td3_points():
    paper = FusedCritic((400, 300), 'relu', False, True, 'torch', n_g=5)
    code = FusedCritic((256, 256), 'relu', False, False, 'torch', n_g=5)
    assert n_params(paper) == 25 * 400 + 400 + (400 + 15) * 300 + 300 + 301 == 135_501
    assert n_params(code) == 25 * 256 + 256 + 256 * 256 + 256 + 257 == 72_705
    ln = FusedCritic((256, 256), 'silu', True, False, 'torch', n_g=5)
    assert n_params(ln) == n_params(code)                          # LN affine excluded (C3-T4.4)
    assert isinstance(build_member({'arch': 'group_deep', 'width': 4, 'depth': 3}, GROUPS, 5), DeepGroupCritic)
    assert isinstance(build_member({'arch': 'group_c2'}, GROUPS, 5), GroupCritic)
