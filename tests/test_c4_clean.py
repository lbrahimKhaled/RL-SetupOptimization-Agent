"""C4 cleaning rules on synthetic rows (K1, K2 median / best with ties, K3 keep rule and whole-group cap, A5 session
sigma and weights), and invariants of the latest written build against its parent (skipped without the data)."""
from types import SimpleNamespace
import numpy as np
import pytest
from rlsetup.critic.c4_clean import (C4CleanConfig, clean, k1_dedup, k2_collapse, k3_presets, preset_mask,
                                     session_sigma, session_weights, _keys)


def test_k1_keeps_one_and_prefers_exact():
    key = np.array([0, 0, 1, 2, 2])
    exact = np.array([False, True, False, False, False])
    assert k1_dedup(key, exact, np.arange(5)).tolist() == [1, 2, 3]


def test_k2_median_representative_and_ties():
    key = np.array([0, 0, 0, 1, 1, 2])
    lap = np.array([90., 92., 95., 80., 81., 70.])
    date = np.array([5, 1, 3, 9, 2, -1])
    exact = np.array([True, False, False, False, False, False])
    rep, val, n, ss, lost = k2_collapse(key, lap, date, exact, np.arange(6), 'median')
    assert val.tolist() == [92., 80.5, 70.]
    assert rep.tolist() == [1, 4, 5]               # group 1: 80 and 81 tie at the median, earlier date (2) wins
    assert n.tolist() == [3, 2, 1] and ss[2] == 0. and ss[0] > 0
    assert lost.tolist() == [0]                    # exact lap not the representative: logged, not reassigned
    rep_b, val_b, *_ = k2_collapse(key, lap, date, exact, np.arange(6), 'best')
    assert val_b.tolist() == [90., 80., 70.] and rep_b.tolist() == [0, 3, 5]


def test_k2_unknown_date_goes_last():
    key, lap = np.zeros(2, int), np.array([80., 81.])
    rep, *_ = k2_collapse(key, lap, np.array([-1, 7]), np.zeros(2, bool), np.arange(2))
    assert rep.tolist() == [1]


def _preset_rows():
    """One preset P used by 20 drivers on layout 0 (game 0); driver 0 also runs setup Q; drivers 1..19 only P,
    driver 1 in two sessions."""
    game, track, driver, setup = [], [], [], []
    for dv in range(20):
        game.append(0); track.append(0); driver.append(dv); setup.append('P')
    game.append(0); track.append(0); driver.append(0); setup.append('Q')
    game.append(0); track.append(0); driver.append(1); setup.append('P')        # second session of driver 1
    return np.array(game), np.array(track), np.array(driver), np.array(setup)


def test_k3_keep_rule_and_whole_group_cap():
    game, track, driver, setup = _preset_rows()
    pre = preset_mask(game, driver, setup, 20)
    assert pre.sum() == 21 and not pre[20]
    cfg = C4CleanConfig()
    kept, info = k3_presets(game, track, driver, setup, pre, np.arange(len(game)), cfg)
    assert 0 in kept and 20 in kept               # driver 0 ran 2 distinct setups: preset row kept
    assert info['kept_within_driver'] == 1
    drawn = [r for r in kept if r not in (0, 20)]
    assert len(drawn) <= cfg.preset_keep_per_cell
    assert (1 in drawn) == (21 in drawn)          # whole (driver, preset, layout) groups
    kept2, _ = k3_presets(game, track, driver, setup, pre, np.arange(len(game)), cfg)
    assert np.array_equal(kept, kept2)            # fixed seed
    kept3, _ = k3_presets(game, track, driver, setup, pre, np.arange(len(game)), cfg, salt='other')
    assert len(kept3) <= len(kept) + 1


def test_session_sigma_and_weight_clip():
    sess = np.array([0, 0, 1, 1, 2])
    n = np.array([2, 1, 3, 2, 2])
    ss = np.array([2., 0., 8., 2., 0.5])
    sg = session_sigma(sess, n, ss, np.ones(5, bool), ('Race', 'Quali', 'TT'))
    assert sg['Race'] == pytest.approx(np.sqrt(2.)) and sg['Quali'] == pytest.approx(np.sqrt(10. / 3))
    w = session_weights(sg, 'TT', (.1, 1.))
    assert w['TT'] == 1. and w['Race'] == pytest.approx(.5 / 2.) and 0.1 <= w['Quali'] <= 1.
    assert session_weights({'TT': 1., 'Race': 100.})['Race'] == .1


def _synthetic_build(seed=0, n=400):
    rng = np.random.default_rng(seed)
    game = rng.integers(0, 2, n)
    track = rng.integers(0, 2, n)
    driver = rng.integers(0, 40, n)
    session = rng.integers(0, 3, n)
    setup = np.array([f's{x}' for x in rng.integers(0, 60, n)])
    lap = 80 + rng.normal(0, .5, n)
    lap[1] = lap[0]                                # make one exact duplicate
    game[1], track[1], driver[1], session[1], setup[1] = game[0], track[0], driver[0], session[0], setup[0]
    return SimpleNamespace(n=n, game=game, track=track, driver=driver, session=session, setup_hash=setup,
                           lap_s=lap, exact=np.zeros(n, bool), date_days=rng.integers(0, 100, n),
                           p=rng.uniform(-1, 1, (n, 15)), outside_box=np.zeros(n, bool),
                           games=('A', 'B'), track_names=('t0', 't1'), sessions=('Race', 'Quali', 'TT'))


def test_clean_end_to_end_invariants():
    d = _synthetic_build()
    for kw in (dict(sessions=['TT']), dict()):
        r = clean(d, C4CleanConfig(), None, **kw)
        rows = r['rows']
        k2 = _keys(d.game, d.driver, d.track, d.session, d.setup_hash)
        assert len(np.unique(k2[rows])) == len(rows)          # no repeats left
        assert len(r['gap']) == len(rows) == len(r['median_s']) == len(r['k2_n'])
        assert np.allclose(r['gap'], 100 * (r['lap_s'] / r['median_s'] - 1))
        if kw:
            assert (d.session[rows] == 2).all()
    assert len(clean(d, C4CleanConfig(), None)['steps'][0][1]) == d.n - 1


def test_written_build_matches_parent():
    from rlsetup.critic.c3data import load_c3data
    from rlsetup.critic.config import REPO_ROOT
    root = REPO_ROOT / 'runs/critic_c4/data'
    stamps = sorted(p for p in root.iterdir() if (p / 'clean_log.json').exists()) if root.exists() else []
    if not stamps:
        pytest.skip('no C4 build written')
    import json
    log = json.loads((stamps[-1] / 'clean_log.json').read_text())
    parent = load_c3data(REPO_ROOT / 'runs/critic_c3/data' / log['parent']['dir'])
    for name in ('CLEAN_TT', 'CLEAN_ALL'):
        d = load_c3data(stamps[-1] / name)
        z = np.load(stamps[-1] / name / 'dataset.npz')
        src = z['c4_source_row']
        assert d.data_hash == parent.data_hash                 # A7: same data hash and person ids
        assert np.array_equal(d.person, parent.person[src]) and np.array_equal(d.p, parent.p[src])
        assert np.allclose(d.gap, 100 * (d.lap_s / d.label_median_s - 1))
        k2 = _keys(d.game, d.driver, d.track, d.session, d.setup_hash.astype(str))
        assert len(np.unique(k2)) == d.n
        assert (z['sample_weight'] == 1).all()
