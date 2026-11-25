"""A2 pilot scorer (rlsetup/a2): setup mapping, feasibility gate, per-setup tables with R5's corner topology,
alpha frozen in the fine-tune, J labelling, job ids. Needs the sf70h_f1 car (ocd_first_lap-f1 worktree on
PYTHONPATH) and the R5 model; skipped otherwise.
Run: PYTHONPATH=<ocd_first_lap-f1>:. .venv/bin/python -m pytest -q tests/test_a2_pilot.py
"""
import json
import math
from dataclasses import replace
import numpy as np
import pytest

ocd_cars = pytest.importorskip('ocd_lap.cars')
if 'sf70h_f1' not in getattr(ocd_cars, 'CARS', {}):
    pytest.skip('car sf70h_f1 not available (put ocd_first_lap-f1 on PYTHONPATH)', allow_module_level=True)

from rlsetup.a2 import config as C, setup_map, critic_link, job as J, joblist   # noqa: E402

if not C.R5_MODEL_DIR.exists():
    pytest.skip('R5 model missing', allow_module_level=True)


@pytest.fixture(scope='module')
def r5():
    from rlsetup.driving.train_config import train_config_from_dict
    from rlsetup.driving import setups
    cfg = train_config_from_dict(json.loads((C.R5_MODEL_DIR / 'config.json').read_text()))
    return cfg, setups.get(cfg.env.setup)


@pytest.fixture(scope='module')
def world(r5, tmp_path_factory):
    from ocd_lap.track import Track
    from rlsetup.driving.reference import ReferenceLine
    from rlsetup.a2 import tables
    cfg, base = r5
    track = Track(cfg.env.track)
    ref = ReferenceLine.for_track(track, cfg.env.reference)
    cache = tmp_path_factory.mktemp('a2cache')
    q, t = tables.r5_tables(track, ref, cfg.env, base, cache)
    return track, ref, q, t, cache


# --- setup mapping ------------------------------------------------------------------------------------------------
def test_critic_link_resolves_this_repo():
    """A3 S0: no path hack, rlsetup.critic is this repo's package."""
    import rlsetup
    from rlsetup.provenance import REPO_ROOT
    k = critic_link.knobs()
    assert k.__file__.startswith(str(REPO_ROOT / 'rlsetup' / 'critic'))
    assert rlsetup.__path__ == [str(REPO_ROOT / 'rlsetup')]
    assert len(critic_link.knob_order()) == 15


def test_r5_p_maps_back_to_r5_exactly(r5):
    _, base = r5
    s = setup_map.setup_from_p(setup_map.p_of(base), base)
    assert s.to_dict() == base.to_dict()


def test_all_15_knobs_applied(r5):
    _, base = r5
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.9, 0.9, 15)
    s = setup_map.setup_from_p(p, base)
    x = critic_link.knobs().denormalise(p)
    np.testing.assert_allclose(setup_map.physical_of(s), x, rtol=0, atol=1e-12)
    d, d0 = s.to_dict(), base.to_dict()
    others = [k for k in d0 if k not in critic_link.knob_order()]
    assert others and all(d[k] == d0[k] for k in others)       # non-critic knobs stay R5 (incl. heave 10 Hz)
    assert d0['heave_freq_front_hz'] == 10.


def test_each_knob_reaches_ocd(r5):
    """Every knob changes at least one applied OCD parameter (brake bias: the backend wrapper's split)."""
    _, base = r5
    p0 = setup_map.p_of(base)
    expect = {'brake_bias_front': 'wrapper.brake_bias_front', 'lsd_lock_coast': 'drivetrain.LSD_lock_coast',
              'lsd_lock_drive': 'drivetrain.LSD_lock_drive', 'aero_level': 'aero'}
    for i, name in enumerate(critic_link.knob_order()):
        if name == 'ride_freq_front_hz':
            continue                                    # +-0.2 p: tested in the feasibility test (bar clamp)
        p = p0.copy()
        p[i] += -0.2 if p[i] > 0 else 0.2
        diff, warn = setup_map.applied_diff(setup_map.setup_from_p(p, base), base)
        assert diff, name
        if name in expect:
            assert any(expect[name] in k for k in diff), (name, list(diff))
        if name == 'brake_bias_front':
            assert list(diff) == ['wrapper.brake_bias_front']


# --- feasibility --------------------------------------------------------------------------------------------------
def test_feasibility_gate(r5):
    _, base = r5
    p0 = setup_map.p_of(base)
    assert setup_map.feasibility(p0, base)['feasible']
    i = critic_link.knob_order().index('ride_freq_front_hz')
    p = p0.copy()
    p[i] += 0.2
    s = setup_map.setup_from_p(p, base)
    f = setup_map.feasibility(setup_map.p_of(s), s)
    assert not f['feasible'] and f['kb_min_Nm_per_rad'] < 0
    assert any('bar roll rate' in w for w in f['translator_warnings'])
    p = p0.copy()
    p[0] = 1.2
    assert 'p outside [-1, 1]' in setup_map.feasibility(p, base)['reasons']


# --- tables -------------------------------------------------------------------------------------------------------
def test_r5_table_rebuild_is_exact(r5, world):
    from rlsetup.a2 import tables
    cfg, base = r5
    track, ref, q, t, cache = world
    q2, t2, info = tables.setup_tables(track, ref, cfg.env, base, t, cache)
    np.testing.assert_array_equal(q2.v, q.v)
    np.testing.assert_array_equal(t2.s, t.s)
    np.testing.assert_array_equal(t2.v, t.v)
    assert t2.units == t.units and t2.lap_time_s == t.lap_time_s
    assert len(t.units) == 8 and info['n_units_free_rebuild'] == 8 and info['max_abs_dv_line_grid_mps'] == 0.


def test_aero040_keeps_r5_units_rebuilds_speeds(r5, world):
    """Review A6 check: a free rebuild finds a 9th unit for aero 0.40; the frozen table keeps R5's 8."""
    from rlsetup.a2 import tables
    cfg, base = r5
    track, ref, q, t, cache = world
    s = base.replace(aero_level=0.40)
    q2, t2, info = tables.setup_tables(track, ref, cfg.env, s, t, cache)
    keys = ('name', 'apexes_m', 'start_m', 'exit_m')
    assert [{k: u[k] for k in keys} for u in t2.units] == [{k: u[k] for k in keys} for u in t.units]
    assert info['n_units_free_rebuild'] == 9
    assert not np.array_equal(t2.v, t.v) and not np.array_equal(q2.v, q.v)
    for u in t2.units:
        assert u['v_qss_exit'] == pytest.approx(float(t2.speed(u['exit_m'])))
        assert u['v_apex'] == pytest.approx([float(t2.speed(a)) for a in u['apexes_m']])
    assert abs(info['qss_lap_s'] - q.lap_time_s) > 0.1                 # slower car, slower QSS lap


def test_eval_start_speed_matches_env_rule(r5, world):
    from rlsetup.driving.env import DrivingEnv
    cfg, base = r5
    track, ref, q, t, _ = world
    env = DrivingEnv(replace(cfg.env, evaluation=True), track=track, reference=ref, qss=q, corners=t, setup=base)
    s0 = (-cfg.env.eval_run_in_m) % float(track.length)
    assert env._sample_start({})[2] == J.eval_start_speed(q, cfg.env, s0)


# --- fine-tune: alpha frozen ------------------------------------------------------------------------------------
def test_finetune_freezes_alpha_and_trains(r5, world, tmp_path):
    cfg, base = r5
    track, ref, q, t, cache = world
    ft = C.FineTuneConfig(total_steps=120, checkpoints=(60, 120), min_buffer_batches=0)
    a2 = C.A2Config(finetune=ft)
    ctx = J.Context.__new__(J.Context)
    ctx.a2, ctx.cfg, ctx.track, ctx.ref = a2, cfg, track, ref
    ctx.model_zip = C.R5_MODEL_DIR / 'checkpoints/last.zip'
    snaps, rec = J.finetune(ctx, base.replace(aero_level=0.45), q, t, 0, tmp_path, log=lambda m: None)
    assert rec['grad_updates'] > 0 and rec['env_steps'] == 120
    assert rec['alpha_start'] == rec['alpha_end'] and rec['alpha_frozen']
    assert rec['lr_effective'] == {'actor': pytest.approx(1e-6), 'critic': pytest.approx(3e-6)}
    assert rec['retry_on'] == [False] * 4
    assert sorted(snaps) == [60, 120]
    assert rec['snapshots'][0]['policy_sha256'] != rec['snapshots'][1]['policy_sha256']


def test_alternate_driver_context_uses_saved_environment(r5, tmp_path):
    from rlsetup.provenance import sha256_file
    cfg_path = tmp_path / 'config.json'
    cfg = json.loads((C.R5_MODEL_DIR / 'config.json').read_text())
    cfg['env']['throttle_remap'] = [0.7, 0.85]
    cfg_path.write_text(json.dumps(cfg))
    model = C.R5_MODEL_DIR / 'checkpoints/last.zip'
    driver = C.DriverSource('test_driver', str(cfg_path), str(model), sha256_file(cfg_path), sha256_file(model))
    a2 = replace(C.A2Config(), driver=driver)
    ctx = J.Context(C.config_from_dict(a2.to_dict()), tmp_path / 'cache')
    assert ctx.model_zip == model and ctx.cfg.env.throttle_remap == (0.7, 0.85)
    _, base = r5
    assert ctx.r5_setup == base
    env = ctx.eval_env(base, ctx.qss_r5, ctx.table_r5, 1, ctx.report_start)
    try:
        assert env.env.cfg.throttle_remap == (0.7, 0.85)
    finally:
        env.close()


# --- J labelling and selection ----------------------------------------------------------------------------------
def test_labels_and_j():
    assert J.label(5) == 'clean5' and J.label(3) == 'partial' and J.label(1) == 'partial'
    assert J.label(0) == 'undrivable' and J.label(5, feasible=False) == 'infeasible'
    assert J.j_of([85.0, 85.2]) == pytest.approx(85.1) and math.isnan(J.j_of([]))


def test_selection_ranking():
    ep = lambda n, m, d: {'n_flying': n, 'mean_flying_s': m, 'distance_m': d}
    assert J.pick([ep(3, 86.0, 1e4), ep(2, 85.0, 9e3)]) == 0           # more flying laps first
    assert J.pick([ep(3, 86.0, 1e4), ep(3, 85.9, 1e4)]) == 1           # then lower mean
    assert J.pick([ep(0, math.nan, 500.), ep(0, math.nan, 900.)]) == 1  # then distance
    assert J.pick([ep(3, 86.0, 1e4), ep(3, 86.0, 1e4)]) == 1           # tie -> the later snapshot


def test_job_ids_and_c0_list(r5):
    _, base = r5
    cfg = C.A2Config().to_dict()
    specs = joblist.c0(base, cfg)
    assert len(specs) == 13 and len({s['job_id'] for s in specs}) == 13
    names = [(s['name'], s['seed'], s['finetune']) for s in specs]
    assert ('r5_frozen', 0, False) in names and sum(n == 'r5_ft' for n, _, _ in names) == 5
    assert sum(n == 'aero0.40_ft' for n, _, _ in names) == 3 and sum(n == 'aero0.60_ft' for n, _, _ in names) == 3
    assert specs[0]['job_id'] == joblist.c0(base, cfg)[0]['job_id']      # stable
    smoke = joblist.c0(base, C.smoke_config().to_dict())
    assert smoke[1]['job_id'] != specs[1]['job_id']                     # another protocol never reuses a result
    s = setup_map.setup_from_physical(specs[1]['physical'], base)
    assert s.to_dict() == base.to_dict()


def test_c4_rule(r5):
    _, base = r5
    specs, log = joblist.c4(base, C.A2Config().to_dict(), 1e-9)
    knobs = {s['source']['knob'] for s in specs}
    assert len(knobs) == 4 and 'lsd_lock_coast' not in knobs
    for s in specs:
        x0 = setup_map.physical_of(base)
        changed = np.flatnonzero(np.asarray(s['physical']) != x0)
        assert [critic_link.knob_order()[i] for i in changed] == [s['source']['knob']]
        assert abs(abs(s['p'][changed[0]] - setup_map.p_of(base)[changed[0]]) - 0.3) < 1e-9


def test_c1_rule_on_a_synthetic_delivery(r5, tmp_path):
    """C1 picks 5 seeds x {median, 2 person styles farthest apart} + nearest + 2 farthest of the rest."""
    _, base = r5
    d = critic_link.c3_data()
    tgt = critic_link.barcelona_target()
    bm = np.flatnonzero((d.track_key == tgt) & d.has_style)
    n_p = min(8, len({int(p) for p in d.person[bm]}))
    styles = ['median'] + [f'person{i + 1}' for i in range(n_p)]
    rng = np.random.default_rng(1)
    p0 = setup_map.p_of(base)
    per_seed = [[{'style': s, 'projected': {'p': list(np.clip(p0 + rng.normal(0, .05, 15) * (1 + j), -1, 1)),
                                            'q1': 0., 'feasible': True}} for j, s in enumerate(styles)] for _ in range(5)]
    f = tmp_path / 'proposals.json'
    f.write_text(json.dumps({'styles': styles, 'per_seed': per_seed}))
    specs = joblist.c1(f, base, C.A2Config().to_dict(), 1e-9)
    core = [s for s in specs if s['source']['why'] == 'core 15']
    assert len(core) == 15 and {s['source']['style'] for s in core} == {'median', *core[0]['source']['styles_far_apart']}
    extra = [s['source']['why'] for s in specs if s['source']['why'] != 'core 15']
    if n_p > 2:
        assert extra == ['nearest to R5', 'farthest from R5', 'farthest from R5']
    assert [s['seed'] for s in specs] == [i % 5 for i in range(len(specs))]
