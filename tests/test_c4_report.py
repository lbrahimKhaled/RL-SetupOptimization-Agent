"""C4 report decision logic (A9 verdicts and adoption with the CLEAN_TT tie rule) and the pair outcome averaging."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import critic_c4_report as R                                                          # noqa: E402


def _s(lo, hi):
    return {'point': (lo + hi) / 2, 'ci': [lo, hi]}


def test_verdicts():
    assert R.verdict(_s(.01, .05), .02) == 'improves'
    assert R.verdict(_s(.01, .05), -.01).startswith('no measurable change')
    assert R.verdict(_s(-.02, .03), .02) == 'no measurable change'
    assert R.verdict(_s(-.05, -.01), .0) == 'worse'
    assert R.verdict(None) == 'not available'


def _con(tt_old, all_old, tt_all):
    con = {}
    for t in ('T0', 'T2'):
        con[f'{t}: CLEAN_TT - OLD'] = {'A8': tt_old, 'verdict': R.verdict(tt_old, 0.)}
        con[f'{t}: CLEAN_ALL - OLD'] = {'A8': all_old, 'verdict': R.verdict(all_old, 0.)}
        con[f'{t}: CLEAN_TT - CLEAN_ALL'] = {'A8': tt_all, 'verdict': None}
    return con


def test_adoption_rules():
    assert R.adopt(_con(_s(-.02, .02), _s(-.02, .02), _s(-.02, .02)))['chosen_build'] == 'CLEAN_TT'     # tie
    assert R.adopt(_con(_s(-.02, .02), _s(-.02, .02), _s(-.05, -.01)))['chosen_build'] == 'CLEAN_ALL'
    assert R.adopt(_con(_s(-.05, -.01), _s(-.02, .02), _s(-.02, .02)))['chosen_build'] == 'CLEAN_ALL'   # TT worse
    assert R.adopt(_con(_s(-.05, -.01), _s(-.05, -.01), _s(-.02, .02)))['chosen_build'] == 'OLD'


def test_pair_items_average_over_salts():
    y = np.array([1., 2., 3.])
    pairs = np.array([[0, 1], [1, 2]])
    setup = np.array([[1., 2., np.nan], [2., 1., 0.]])
    o = R.pair_items(setup, pairs, y)
    assert o.tolist() == [.5, 0.]
