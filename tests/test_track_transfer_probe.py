"""Pure helpers of scripts/track_transfer_probe.py (no simulator run, no sf70h-f1 checkout needed)."""
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('track_transfer_probe', ROOT / 'scripts' / 'track_transfer_probe.py')
ttp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ttp)

UNITS = [  # a 1000 m toy track; U3's window wraps through s = 0
    {'name': 'U1', 'start_m': 100., 'apexes_m': [150., 180.], 'exit_m': 250.},
    {'name': 'U2', 'start_m': 400., 'apexes_m': [450.], 'exit_m': 550.},
    {'name': 'U3', 'start_m': 900., 'apexes_m': [980.], 'exit_m': 50.},
]


def r6b_env():
    from rlsetup.driving.train_config import PRESETS
    return PRESETS['bcn_f1_r6']().env


def test_transfer_same_track_is_identity():
    env = r6b_env()
    cfg, changes = ttp.transfer_env_config(env, env.track, 'csv:whatever.csv')
    assert cfg is env and changes == []


def test_transfer_changes_only_track_reference_and_split_points():
    env = r6b_env()
    assert env.reward.split_units == (1,) and env.reward.split_at_m == (930.,)
    cfg, changes = ttp.transfer_env_config(env, 'Monza', 'csv:runs/monza_probe/line.csv')
    assert (cfg.track, cfg.reference) == ('Monza', 'csv:runs/monza_probe/line.csv')
    assert cfg.reward.split_units == () and cfg.reward.split_at_m == ()
    assert len(changes) == 3
    back = replace(cfg, track=env.track, reference=env.reference,
                   reward=replace(cfg.reward, split_units=env.reward.split_units, split_at_m=env.reward.split_at_m))
    assert back == env                                  # nothing else (reward weights, obs, setup, aids) moved
    assert cfg.reward.apex_split and cfg.reward.exit_k == env.reward.exit_k and cfg.throttle_remap == env.throttle_remap


def test_transfer_without_split_points():
    env = replace(r6b_env(), reward=replace(r6b_env().reward, split_units=(), split_at_m=()))
    cfg, changes = ttp.transfer_env_config(env, 'Monza', 'csv:x.csv')
    assert len(changes) == 2 and cfg.reward == env.reward


def test_failure_site_inside_window():
    f = ttp.failure_site(170., UNITS, 1000.)
    assert f['where'] == 'U1' and f['in_window']
    assert f['m_from_start'] == pytest.approx(70.) and f['m_from_last_apex'] == pytest.approx(-10.)


def test_failure_site_wrapping_window_and_lap_wrap():
    f = ttp.failure_site(20., UNITS, 1000.)
    assert f['where'] == 'U3' and f['m_from_start'] == pytest.approx(120.) and f['m_from_last_apex'] == pytest.approx(40.)
    assert ttp.failure_site(1020., UNITS, 1000.)['where'] == 'U3'      # s wraps


def test_failure_site_on_a_straight():
    f = ttp.failure_site(300., UNITS, 1000.)
    assert f['where'] == 'after U1' and not f['in_window']
    assert f['m_after_exit'] == pytest.approx(50.) and f['next'] == 'U2' and f['m_to_next_start'] == pytest.approx(100.)
    g = ttp.failure_site(60., UNITS, 1000.)                              # after the wrapping window's exit
    assert g['where'] == 'after U3' and g['m_after_exit'] == pytest.approx(10.) and g['next'] == 'U1'


def _ep(clean, t=None, where=None):
    e = {'clean': clean, 'lap_times_s': [t] if clean else []}
    if where:
        e['fail'] = {'where': where}
    return e


def test_sto_summary():
    eps = [_ep(True, 80. + i) for i in range(8)] + [_ep(False, where='U1'), _ep(False, where='after U2')]
    s = ttp.sto_summary(eps)
    assert (s['n'], s['clean'], s['clean_rate']) == (10, 8, .8)
    assert s['mean_clean_s'] == pytest.approx(83.5) and s['min_clean_s'] == 80.
    assert s['mean7_s'] == pytest.approx(83.) and s['fail_where'] == ['U1', 'after U2']
    z = ttp.sto_summary([_ep(False, where='U1')])
    assert z['clean'] == 0 and math.isnan(z['mean_clean_s']) and math.isnan(z['mean7_s'])


def test_rates():
    r = ttp.rates(100_000, 50_000, 500.)
    assert r == {'env_steps_per_s': 200., 'grad_updates_per_s': 100., 'wall_s_per_100k': 500.}


def test_line_reference_resolves_back():
    from rlsetup.driving.reference import csv_reference_path
    ref, path = ttp.line_reference(ROOT / 'runs/monza_probe', 'Monza', 3.)
    assert ref == 'csv:runs/monza_probe/line_Monza_iqp_w3.csv'
    assert csv_reference_path(ref) == path.resolve()


def test_min_curv_line_reads_the_tracks_own_centre_line(monkeypatch):
    """sha_line_setup.min_curv_line takes the centre line of its `track` argument, not the module's TRACK."""
    spec = importlib.util.spec_from_file_location('sha_line_setup', ROOT / 'scripts' / 'sha_line_setup.py')
    sls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sls)
    seen = []

    def fake_loadtxt(path, **kw):
        seen.append(Path(path).name)
        raise RuntimeError('stop')

    monkeypatch.setattr(sls.np, 'loadtxt', fake_loadtxt)
    assert sls.TRACK == 'Shanghai'
    with pytest.raises(RuntimeError, match='stop'):
        sls.min_curv_line(3., type('T', (), {'name': 'Monza'})(), iterate=True)
    assert seen == ['Monza.csv']
