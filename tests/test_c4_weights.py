"""C4 sample weights in the C3 training path: unset (C3) and all-ones weights give bit-identical fits (critic-3 twins,
critic-1 fine-tune, Barcelona head, nuisance refits, nuisance-only comparator); non-uniform weights change them.
Synthetic data only."""
import copy
import numpy as np
import pytest
import torch
from rlsetup.critic import ridge
from rlsetup.critic import train as T
from rlsetup.critic.c2_config import C2bConfig, FineTuneConfig, PretrainConfig
from rlsetup.critic.c2data import load_c2data
from rlsetup.critic.c3_train import finetune_twins, predict_twins, pretrain_twins
from c2b_fixture import write_c2b_dataset

FAST = C2bConfig(pretrain=PretrainConfig(max_epochs=4, patience=2, weight_decay_grid=(0., 1e-4)),
                 finetune=FineTuneConfig(max_steps=15, patience=5, l2_grid=(1e-3, 1e-2)))
GROUPS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14))
SPEC = {'arch': 'group_c2', 'hidden': 8}


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    torch.set_num_threads(1)
    return load_c2data(write_c2b_dataset(tmp_path_factory.mktemp('c4w'), n_persons=20))


def _fit_all(d):
    rows = np.flatnonzero(d.person % 5 != 0)
    te = np.flatnonzero(d.person % 5 == 0)
    ex = rows[d.exact[rows] & d.has_style[rows]]
    c3 = pretrain_twins(d, rows, SPEC, GROUPS, FAST, data_seed=3, init_seeds=(1, 2))
    head, hinfo = T.fit_bcn_head(d, rows, c3[0], seed=1, smoke=True, smoke_epochs=3)
    c1 = finetune_twins(d, ex, c3, FAST, data_seed=3)
    nu = ridge.nuisance_only(d, rows, te, FAST)
    return {'c3': predict_twins(c3, d, te)['full'], 'c3_state': [f.model.state_dict() for f in c3],
            'c1': predict_twins(c1, d, te)['full'], 'head': head.state_dict(), 'head_info': hinfo, 'nu': nu['full'],
            'info': [f.info for f in c3]}


def _same(a, b):
    assert np.array_equal(a['c3'], b['c3']) and np.array_equal(a['c1'], b['c1']) and np.array_equal(a['nu'], b['nu'])
    for sa, sb in zip(a['c3_state'], b['c3_state']):
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert all(torch.equal(a['head'][k], b['head'][k]) for k in a['head'])
    assert a['head_info'] == b['head_info']


def test_ones_weights_bit_identical_and_nonuniform_differs(data):
    d = copy.copy(data)
    assert getattr(d, 'sample_weight', None) is None
    base = _fit_all(d)
    d.sample_weight = np.ones(d.n)
    _same(base, _fit_all(d))
    d.sample_weight = np.where(d.session == d.sessions.index('TT'), 1., .3)
    w = _fit_all(d)
    assert not np.array_equal(base['c3'], w['c3']) and not np.array_equal(base['nu'], w['nu'])
    assert not np.array_equal(base['c1'], w['c1'])


def test_row_weights_normalised():
    d = type('D', (), {})()
    assert T.row_weights(d, [0, 1]) is None
    d.sample_weight = np.array([1., .5, .25, 2.])
    w = T.row_weights(d, [1, 2])
    assert w.mean() == pytest.approx(1.) and w[0] / w[1] == pytest.approx(2.)
    d.sample_weight = np.array([1., -1.])
    with pytest.raises(ValueError):
        T.row_weights(d, [0, 1])
