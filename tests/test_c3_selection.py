"""C3 selection and run-hygiene pieces (QA C3 review M1, M2, m1, m2, m8): R10.2 eligibility incl. REF points whose
ladder stays 'pending', the R10.3 winner and its tie order, the smoothing seed name, the frozen-bars tie clause, and
the centred PCA groups partitioning KNOB_ORDER. Synthetic data only."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import critic_c3 as C                                                                  # noqa: E402
import critic_c3_td3 as TD                                                             # noqa: E402
from rlsetup.critic.config import KNOB_ORDER                                           # noqa: E402


def _elig_entry(ok, diff=0.):
    return {'eligible': ok, 'diff': {'point': diff, 'ci': [diff - .01, diff + .01]}}


def _metrics():
    return [{'T0|E': {'b23_ladder': {'delivered': 'rung2_selected'},
                      'eligibility_R10_2': {r: _elig_entry(True) for r in ('rung0', 'rung2_selected', 'rung2_L3')}},
             'T2|E': {'b23_ladder': {'delivered': 'rung0'},
                      'eligibility_R10_2': {r: _elig_entry(True, .002) for r in ('rung0', 'rung2_selected')}}},
            {'REF_a|E': {'b23_ladder': {'delivered': 'pending'},          # F_person only: ladder not evaluable
                         'eligibility_R10_2': {r: _elig_entry(False, -.012) for r in ('rung0', 'rung2_selected')}}}]


def _cands():
    return {'T0|E': {'kind': 'nn', 'trial': 'T0', 'rung': 'rung2_selected', 'spec': {'act': 'silu'}},
            'T2|E': {'kind': 'nn', 'trial': 'T2', 'rung': 'rung0', 'spec': {'act': 'silu'}},
            'REF_a|E': {'kind': 'nn', 'trial': 'REF', 'rung': 'rung0', 'spec': {'act': 'relu'}},
            'T0|E+smooth': {'kind': 'nn', 'trial': 'T0', 'rung': 'rung2_selected', 'smoothing': True},
            'T3|E': {'kind': 't3', 'trial': 'T3'}}


def _res(points, params):
    return {n: {'q1_gain_primary_mean': {'point': points[n]}, 'floor_passes': True, 'n_params': params.get(n)}
            for n in points}


def _paired(table):
    return lambda a, b: {'ci': table.get((a, b), [-1., 1.])}        # default: tie


def test_ref_eligibility_falls_back_to_the_fitted_rung():
    el = TD.resolve_eligibility(_metrics(), _cands())
    assert el['T0|E']['rung'] == 'rung2_selected' and el['T0|E']['eligible'] is True
    assert el['REF_a|E']['rung'] == 'rung0' and el['REF_a|E']['eligible'] is False     # not None
    assert 'TD3-test rung' in el['REF_a|E']['rung_source']


def test_missing_eligibility_raises_not_silently_dropped():
    cands = _cands()
    res = _res({'T0|E': .02, 'T2|E': .017, 'REF_a|E': .022}, {'T0|E': 1012, 'T2|E': 2020, 'REF_a|E': 135501})
    el = TD.resolve_eligibility(_metrics()[:1], cands)                 # REF metrics not passed
    with pytest.raises(RuntimeError, match='REF_a'):
        TD.select_winner(res, cands, el, _paired({}), True, 'relu')
    res['REF_a|E']['floor_passes'] = False                             # failing the floor: no eligibility needed
    pool, w = TD.select_winner(res, cands, el, _paired({}), True, 'relu')
    assert pool == ['T0|E', 'T2|E'] and w == 'T0|E'


def test_winner_tie_order():
    cands = _cands()
    el = TD.resolve_eligibility(_metrics(), cands)
    res = _res({'T0|E': .0206, 'T2|E': .0210, 'REF_a|E': .03}, {'T0|E': 1012, 'T2|E': 2020})
    pool, w = TD.select_winner(res, cands, el, _paired({}), True, 'relu')
    assert 'REF_a|E' not in pool and w == 'T0|E'                       # tie -> smaller model despite a lower point
    pool, w = TD.select_winner(res, cands, el, _paired({('T2|E', 'T0|E'): [.001, .01]}), True, 'relu')
    assert w == 'T2|E'                                                 # a clear win is not a tie
    res['T0|E']['n_params'] = None                                     # a missing count never wins a tie
    assert TD.select_winner(res, cands, el, _paired({}), True, 'relu')[1] == 'T2|E'
    res['T0|E']['n_params'] = 2020                                     # equal size -> trial order T0 > T2
    assert TD.select_winner(res, cands, el, _paired({}), True, 'relu')[1] == 'T0|E'
    assert TD.select_winner(res, cands, el, _paired({}), False, 'relu')[1] is None    # uninformative -> fallback


def test_activation_tie_at_equal_size_and_trial():
    cands = {'A|E': {'kind': 'nn', 'trial': 'T1', 'spec': {'act': 'silu'}},
             'B|E': {'kind': 'nn', 'trial': 'T1', 'spec': {'act': 'relu'}}}
    el = {n: {'eligible': True} for n in cands}
    res = _res({'A|E': .02, 'B|E': .019}, {'A|E': 100, 'B|E': 100})
    assert TD.select_winner(res, cands, el, _paired({}), True, 'relu')[1] == 'B|E'
    assert TD.select_winner(res, cands, el, _paired({}), True, 'silu_ln')[1] == 'A|E'


def test_smoothing_variant_shares_seeds():
    assert TD.seed_name('T0|E+smooth', {'smoothing': True}) == 'T0|E'
    assert TD.seed_name('T0|E+ens3', {'boot_person': 3}) == 'T0|E+ens3'
    assert TD.seed_name('T0|E', {}) == 'T0|E'


def test_frozen_bars_allow_only_the_tie_clause(tmp_path):
    C.write_bars(tmp_path)
    p = tmp_path / 'bars.json'
    doc = json.loads(p.read_text())
    rule = doc['bars']['selection']['rule']
    other = 'silu_ln' if '-> relu' in rule else 'relu'
    doc['bars']['selection']['rule'] = rule.replace('equal size -> relu', 'equal size -> ' + other).replace(
        'equal size -> silu_ln', 'equal size -> ' + other)
    p.chmod(0o644)
    p.write_text(json.dumps(doc))
    C.write_bars(tmp_path)                                             # tie clause only: accepted
    doc['bars']['selection']['rule'] += ' changed'
    p.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError):
        C.write_bars(tmp_path)


def test_centred_groups_partition_knob_order():
    rng = np.random.default_rng(3)
    n = 300
    p = np.clip(rng.normal(0, .4, (n, 15)), -1, 1)
    p[:, 7] = .2                                                       # a constant knob
    game = rng.integers(0, 3, n)
    game[0] = 4                                                        # a one-row game
    d = SimpleNamespace(p=p, game=game, track=np.array(['a', 'b'], object)[rng.integers(0, 2, n)],
                        setup_hash=np.array([f'h{i}' for i in range(n)], object))
    for k in (2, 4, 6):
        g = C.centred_groups(d, np.arange(n), k)
        flat = [j for grp in g for j in grp]
        assert sorted(flat) == list(range(len(KNOB_ORDER))) and len(flat) == len(set(flat))
