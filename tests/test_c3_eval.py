"""C3 evaluation helpers on synthetic numbers: critic-1 bars, response accuracy vs the segment prior."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import critic_c3_eval as E                                                            # noqa: E402
from rlsetup.critic.evaluate import Evaluator                                        # noqa: E402


def _r(lo, e0):
    return {'delta_r2': {'point': 0., 'ci': [lo, .1]}, 'e0_pair_acc_A_minus_critic3': {'point': e0}}


def test_critic1_bars():
    assert E.critic1_bars({'F_person': _r(-.01, 0.), 'F_cell': _r(-.019, .005)})['passes']
    assert not E.critic1_bars({'F_person': _r(-.03, 0.), 'F_cell': _r(0., 0.)})['passes']
    assert not E.critic1_bars({'F_person': _r(0., .02), 'F_cell': _r(0., 0.)})['passes']
    assert E.critic1_bars({'F_person': _r(0., 0.)}) == {'evaluated': False}


def test_response_accuracy_model_beats_prior():
    rng = np.random.default_rng(0)
    n, S = 60, 10
    y = rng.normal(size=(n, S)).astype(np.float32)
    r = rng.normal(size=(n, S, 6)).astype(np.float32)
    S_ = {'seg_rows': np.arange(n), 'seg_y': y, 'seg_time': y + .1 * rng.normal(size=(n, S)), 'seg_mu': np.zeros((n, S)),
          'seg_r': r, 'seg_resp': np.zeros_like(r)}
    S_['seg_y'][0, :3] = np.nan
    d = SimpleNamespace(person=rng.integers(0, 12, n))
    c = SimpleNamespace(d=d, ev=Evaluator(d, n_boot=200))
    out = E.response_accuracy(c, S_)
    t = out['segment_time']
    assert t['mae_model']['point'] < t['mae_prior']['point'] and t['r2_vs_prior']['point'] > .9
    assert t['n_entries'] == n * S - 3
    assert abs(out['resp_mean_speed']['r2_vs_prior']['point']) < 1e-12          # model = prior = 0
