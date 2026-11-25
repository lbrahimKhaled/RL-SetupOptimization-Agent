"""C3 data step: decision-8 map per game, sessions, ids, small-group B1, lap QC, steering factor, segment table,
layout keys, round T as a subset with restricted folds. Synthetic fixtures only (no real data, no usernames)."""
from dataclasses import fields
from types import SimpleNamespace
import numpy as np
import pytest
from rlsetup.critic.c2data import C2Data, load_c2data
from rlsetup.critic.c3_build import layout_keys, pair_count
from rlsetup.critic.c3_config import F1_25_MENU, GAME_MENUS, LapQCConfig, SegmentConfig
from rlsetup.critic.c3data import C3Data, restrict, restrict_folds
from rlsetup.critic.config import KNOB_ORDER, OK
from rlsetup.critic.dataset import robust_label
from rlsetup.critic.folds import make_folds
from rlsetup.critic.segments import SEG_CLOSURE, SEG_PREFIX_SHORT, lap_segments, segment_context
from rlsetup.critic.sources.f1_all import (LAP_CHANNEL_SHORT, LAP_NONMONOTONE, F1AllGamesAdapter, fit_steer_factors,
                                           lap_qc, monotone_prefix, scaled_lap)
from rlsetup.critic.sources.f1_game_map import GAME_COLUMNS
from rlsetup.critic.sources.f1_older_map import all_games_to_knobs, to_f1_25_scale
from rlsetup.critic.sources.f1laps import TelemetryLap, _published_days, session_of, setup_id_of
from c2b_fixture import write_c2b_dataset

K = {k: i for i, k in enumerate(KNOB_ORDER)}


def table(n=1, **kw):
    base = dict(front_wing=25., rear_wing=25., differential_on_throttle_pct=50., differential_off_throttle_pct=50.,
                front_camber_deg=-3., rear_camber_deg=-1.5, front_toe_deg=.05, rear_toe_deg=.2, front_suspension=21.,
                rear_suspension=21., front_anti_roll_bar=11., rear_anti_roll_bar=11., front_ride_height=25.,
                rear_ride_height=50., front_brake_bias_pct=55.)
    base.update(kw)
    return {c: np.full(n, float(base[c])) for c in GAME_COLUMNS}


# --------------------------------------------------------------------------------------------------- map
@pytest.mark.parametrize('game', ['F1 2020', 'F1 23', 'F1 24'])
def test_older_click_ends_map_to_f1_25_ends(game):
    menu = GAME_MENUS[game]
    for end in (0, 1):
        kw = {col: menu[kind][end] for col, kind in [('front_wing', 'wing'), ('rear_wing', 'wing'),
                                                     ('front_suspension', 'suspension'), ('rear_suspension', 'suspension'),
                                                     ('front_anti_roll_bar', 'arb'), ('rear_anti_roll_bar', 'arb'),
                                                     ('front_ride_height', 'ride_height_front'),
                                                     ('rear_ride_height', 'ride_height_rear')]}
        t = table(**kw)
        t['game'] = np.array([game], object)
        s = to_f1_25_scale(t, t['game'])
        assert s['front_wing'][0] == pytest.approx(F1_25_MENU['wing'][end])
        assert s['rear_suspension'][0] == pytest.approx(F1_25_MENU['suspension'][end])
        assert s['front_anti_roll_bar'][0] == pytest.approx(F1_25_MENU['arb'][end])
        assert s['front_ride_height'][0] == pytest.approx(F1_25_MENU['ride_height_front'][end])
        assert s['rear_ride_height'][0] == pytest.approx(F1_25_MENU['ride_height_rear'][end])


def test_diff_rule_per_game():
    games = np.array(['F1 2020', 'F1 23', 'F1 24', 'F1 25', 'F1 26'], object)
    t = table(5, differential_on_throttle_pct=75., differential_off_throttle_pct=50.)
    kn = all_games_to_knobs(t, games)
    assert kn[:2, K['lsd_lock_drive']] == pytest.approx([.5, .5])          # (75 - 50) / 50
    assert kn[:2, K['lsd_lock_coast']] == pytest.approx([0., 0.])          # 50 % = open
    assert kn[2:, K['lsd_lock_drive']] == pytest.approx([.75] * 3)        # pct / 100
    assert kn[2:, K['lsd_lock_coast']] == pytest.approx([.5] * 3)


def test_f1_25_rows_unchanged_and_degrees_direct():
    from rlsetup.critic.sources.f1_game_map import game_to_knobs
    t = table(2, front_camber_deg=-2.7, rear_toe_deg=.13)
    a = all_games_to_knobs(t, np.array(['F1 25', 'F1 26'], object))
    assert np.array_equal(a, game_to_knobs(t))
    b = all_games_to_knobs(t, np.array(['F1 2020', 'F1 23'], object))
    assert b[:, K['camber_front_deg']] == pytest.approx([-2.7, -2.7])
    assert b[:, K['toe_rear_deg']] == pytest.approx(a[:, K['toe_rear_deg']])
    assert b[:, K['brake_bias_front']] == pytest.approx([.55, .55])
    assert a.shape == (2, 15)


def test_unknown_game_raises():
    t = table()
    with pytest.raises(ValueError):
        to_f1_25_scale(t, np.array(['F1 22'], object))
    with pytest.raises(ValueError):
        F1AllGamesAdapter().to_knobs(table())                                # no 'game' column


# --------------------------------------------------------------------------------------------------- sources
@pytest.mark.parametrize('s', ['Qualifying 1', 'Qualifying 2', 'Qualifying 3', 'Qualifying'])
def test_q1_q2_q3_are_quali(s):
    assert session_of({'session': s, 'session_group': ''}) == 'Quali'


def test_setup_id_from_url_and_published_date():
    assert setup_id_of({'setup_id': '', 'source_url': 'https://example.org/f1-20/setups/x/123/'}) == '123'
    assert setup_id_of({'setup_id': '77', 'source_url': 'https://example.org/a/123'}) == '77'
    assert _published_days('Jul 8, 2024') == 19912
    assert _published_days('') == -1


def test_small_groups_skip_the_z_drop():
    lap = np.r_[[100., 100.1, 99.9, 100.2, 99.8, 100.05, 99.95, 100.15, 99.85, 150.], [100., 100.1, 99.9, 100.2, 99.8, 100.05, 99.95, 100.15, 99.85, 100.1, 150.]]
    group = np.r_[[0] * 10, [1] * 11]
    keep, gap, med, rep = robust_label(lap, group, min_rows=11)
    assert keep[:10].all() and not keep[-1]
    assert rep['small_groups'] == [0]
    keep0, *_ = robust_label(lap, group)
    assert not keep0[9]


def test_pair_count():
    assert pair_count(np.array(['a', 'a', 'a', 'b', 'c', 'c'], object)) == 4


# --------------------------------------------------------------------------------------------------- lap QC
def make_lap(n=400, L=4000., T=80., game='F1 25', steer_amp=.2, break_time_at=None, short=1., gap_at=None):
    d = np.linspace(L / n, L, n)
    t_ms = d / L * T * 1000.
    if break_time_at is not None:
        t_ms[break_time_at:] = t_ms[break_time_at:] - .9 * T * 1000.      # another lap's samples
    tm = np.column_stack([d, t_ms])
    if gap_at is not None:
        tm = np.delete(tm, np.arange(gap_at, gap_at + 20), axis=0)
    dc = np.linspace(0, L * short, 2 * n)
    steer = steer_amp * np.sin(dc / 150.)
    ch = {'steer': np.column_stack([dc, steer]), 'throttle': np.column_stack([dc, .5 + .5 * np.sin(dc / 300.)]),
          'brake': np.column_stack([dc, np.clip(-np.sin(dc / 300.), 0, 1)]), 'speed': np.column_stack([dc, 200 + 50 * np.sin(dc / 200.)])}
    return TelemetryLap(game=game, track='x', driver=0, lap_time_s=T, controller='Wheel', assists={}, date_days=0,
                        channels=ch, time_map=tm)


def test_lap_qc_reasons():
    assert lap_qc(make_lap()).reason == OK
    q = lap_qc(make_lap(break_time_at=350))
    assert q.reason == LAP_NONMONOTONE and not q.time_monotone and q.prefix_end_m < q.map_end_m
    assert lap_qc(make_lap(short=.95)).reason == LAP_CHANNEL_SHORT
    lap = make_lap()
    lap.lap_time_s = 82.                                                    # closure 2.4 % off
    assert lap_qc(lap).reason == 'lap_time_closure'
    assert monotone_prefix(np.array([1., 2., 3., 2.]), np.array([1., 2., 3., 4.])) == 3


def test_style_inputs_rejects_before_c2_pipeline_and_scales_steer():
    ad = F1AllGamesAdapter(steer_factor={'F1 2020': .5})
    assert ad.style_inputs(make_lap(break_time_at=350)).reason == LAP_NONMONOTONE
    a = ad.style_inputs(make_lap(game='F1 25'))
    b = ad.style_inputs(make_lap(game='F1 2020'))
    assert a.ok and b.ok
    np.testing.assert_allclose(b.raw_steer_deg, .5 * a.raw_steer_deg)
    lap = make_lap()
    assert scaled_lap(lap, 1.) is lap
    assert np.array_equal(scaled_lap(lap, 2.).channels['throttle'], lap.channels['throttle'])


def test_steer_factor_is_ratio_of_medians_on_shared_layouts():
    laps = {0: make_lap(game='F1 25', steer_amp=.2), 1: make_lap(game='F1 26', steer_amp=.2),
            2: make_lap(game='F1 2020', steer_amp=.4), 3: make_lap(game='F1 2020', steer_amp=.9)}
    lay = {0: 'a', 1: 'a', 2: 'a', 3: 'only2020'}
    qcs = {k: lap_qc(l) for k, l in laps.items()}
    f = fit_steer_factors(laps, qcs, lay, ('F1 2020', 'F1 25', 'F1 26', 'F1 23'))
    assert f['F1 2020']['k'] == pytest.approx(.5, rel=1e-3)
    assert f['F1 25']['k'] == 1. and f['F1 23']['k'] == 1.
    assert f['F1 2020']['shared_layouts'] == ['a']


# --------------------------------------------------------------------------------------------------- segments
def test_segment_times_close_on_the_time_map():
    lap = make_lap()
    s = lap_segments(lap, 50)
    assert s.reason == 'ok'
    assert np.nansum(s.time_s) == pytest.approx(lap.time_map[-1, 1] / 1000.)
    assert np.isfinite(s.resp).all()
    assert np.allclose(s.resp[:, 5], np.abs(s.resp[:, 5]))                 # |steer|


def test_segment_masks():
    lap = make_lap()
    lap.lap_time_s = 82.
    assert lap_segments(lap, 50).reason == SEG_CLOSURE
    assert lap_segments(make_lap(break_time_at=300), 50).reason == SEG_PREFIX_SHORT
    s = lap_segments(make_lap(break_time_at=380), 50)                       # prefix 95 % >= 90 %
    assert s.reason == 'ok' and np.isnan(s.time_s[-3:]).all() and np.isfinite(s.time_s[:40]).all()
    g = lap_segments(make_lap(gap_at=100), 50)                              # 200 m gap
    assert 0 < g.n_gap_masked < 50 and np.isnan(g.time_s).sum() == g.n_gap_masked


def test_segment_context_without_geometry_is_nan():
    assert np.isnan(segment_context(None, 50)).all()
    assert segment_context(None, 40).shape == (40, len(SegmentConfig().context_features))


# --------------------------------------------------------------------------------------------------- layouts
def test_layout_keys_rules():
    def L(game, track, dist):
        return SimpleNamespace(game=game, track=track, time_map=np.array([[dist / 2, 1.], [dist, 2.]]))
    laps = {0: L('F1 25', 'spain', 4660.), 1: L('F1 26', 'spain', 4660.), 2: L('F1 2020', 'spain', 4640.),
            3: L('F1 23', 'spain', 4661.), 4: L('F1 24', 'japan', 5900.), 5: L('F1 25', 'japan', 5800.),
            6: L('F1 2020', 'vietnam', 5600.)}
    data = SimpleNamespace(laps=laps, setups=[{'game': 'F1 2020', 'track': 'canada'}])
    k = layout_keys(data)
    assert k[('F1 2020', 'spain')]['key'] == 'spain_pre2023'
    assert k[('F1 23', 'spain')]['key'] == 'spain'
    assert k[('F1 24', 'japan')]['key'] == 'japan@F1 24'                   # 1.7 % longer
    assert k[('F1 2020', 'vietnam')]['key'] == 'vietnam'
    assert k[('F1 2020', 'canada')]['key'] == 'canada'


# --------------------------------------------------------------------------------------------------- round T
def test_round_T_is_a_subset_with_restricted_folds(tmp_path):
    base = load_c2data(write_c2b_dataset(tmp_path / 'b'))
    kw = {f.name: getattr(base, f.name) for f in fields(C2Data)}
    n = base.n
    d = C3Data(**kw, patch_era=np.zeros(n, int), outside_box=np.zeros(n, bool), game_track=base.track_key.astype(str),
               round_T=base.exact & base.has_style, exact_lap=np.where(base.exact, 1, -1), row_index=np.arange(n))
    t = restrict(d, d.round_T)
    assert t.n == int(d.round_T.sum()) and t.round == 'T' and t.data_hash == d.data_hash
    assert np.array_equal(t.gap, d.gap[d.round_T]) and np.array_equal(t.assists['traction_control'],
                                                                       d.assists['traction_control'][d.round_T])
    fE = make_folds(d.data_hash, np.array(d.games)[d.game], d.driver, d.track_key, d.person, d.setup_hash)
    fT = make_folds(t.data_hash, np.array(t.games)[t.game], t.driver, t.track_key, t.person, t.setup_hash)
    rf = restrict_folds(fE, t)
    for k in fE:
        assert np.array_equal(fT[k], rf[k])
