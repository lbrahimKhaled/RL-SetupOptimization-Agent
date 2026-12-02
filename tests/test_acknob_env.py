"""AC car in the driving stack: registry, backend factory, QSS dispatch, cache keys, provenance, failure modes (docs/specs/AC_CAR_knobs.md §3)."""
import json
import numpy as np
import pytest

from ac_helpers import needs_ac, GATE_REFUSED_AT_85
from ocd_lap import backend as bk, cars, powertrain as stock_powertrain
from ocd_lap.backend import StartPose
from ocd_lap.track import Track
from rlsetup import ac
from rlsetup.ac import car as accar_mod, sources, translate as tr
from rlsetup.ac.data import AcCarConfig
from rlsetup.ac.env import ac_env_config
from rlsetup.ac.knobs import ACSetup
from rlsetup.driving import corners, qss_profile, setups
from rlsetup.driving.backends import make_backend
from rlsetup.driving.config import EnvConfig
from rlsetup.driving.env import DrivingEnv

pytestmark = needs_ac


@pytest.fixture(scope='module')
def track():
    return Track('Catalunya')


@pytest.fixture(scope='module')
def prof(track):
    cfg = ac_env_config('Catalunya')
    return qss_profile.compute(track, setups.get(cfg.setup), car=cfg.car, brake_torque_Nm=cfg.max_brake_torque_Nm)[0]


def test_registry_has_the_ac_car_with_its_parameters():
    spec = cars.get('ac_sf70h')
    assert spec.setup_cls is ACSetup and isinstance(cars.default_setup('ac_sf70h'), ACSetup)
    assert spec.brake_torque_Nm == 7800. and spec.steer_max_rad == pytest.approx(0.3141592653589793) and spec.ers is None
    assert spec.qss_speeds == (15., 30., 45., 60., 75., 90.) and spec.qss_dyn_model_exp == 2.0
    assert spec.ocd == tr.load_car().default_ocd
    assert setups.get('ac_default') == ACSetup()
    assert ac.register() is spec or ac.register().name == 'ac_sf70h'          # idempotent
    assert accar_mod.REGISTER_STATUS['registered']


def test_brake_torque_is_a_parameter():
    spec = ac.register(AcCarConfig(brake_torque_total_Nm=3900.), strict=True)
    try:
        assert spec.brake_torque_Nm == 3900. and ac_env_config('Catalunya').max_brake_torque_Nm == 3900.
        assert AcCarConfig().digest() != AcCarConfig(brake_torque_total_Nm=3900.).digest()
        assert AcCarConfig().digest() == AcCarConfig(gate='off', snap=False).digest()             # switches do not change the physics
        b = make_backend(ac_env_config('Catalunya'))
        assert b.control_limits()['brake_torque_Nm'] == 3900.
    finally:
        ac.register(AcCarConfig(), strict=True)
    assert cars.get('ac_sf70h').brake_torque_Nm == 7800.


def test_config_from_environment():
    assert AcCarConfig.from_env({}) == AcCarConfig()
    assert AcCarConfig.from_env({'RLSETUP_AC_CONFIG': json.dumps({'brake_torque_total_Nm': 15600.})}).brake_torque_total_Nm == 15600.
    with pytest.raises(ValueError, match='unknown'):
        AcCarConfig.from_env({'RLSETUP_AC_CONFIG': json.dumps({'nope': 1})})
    with pytest.raises(ValueError):
        AcCarConfig(gate='maybe')


def test_make_backend_for_the_ac_car():
    b = make_backend(ac_env_config('Catalunya'))
    assert type(b).__name__ == 'AcSetupBackend' and b.max_brake_torque_Nm == 7800. and b.ers is None
    with pytest.raises(ValueError, match='generic default'):
        make_backend(EnvConfig(car='ac_sf70h'))                          # EnvConfig's 12 kN m would silently override the car's brake torque
    assert make_backend(EnvConfig(car='ac_sf70h', max_brake_torque_Nm=7800.)).max_brake_torque_Nm == 7800.


def test_powertrain_patch_is_restored_even_when_reset_fails(monkeypatch):
    b = make_backend(ac_env_config('Catalunya'))
    monkeypatch.setattr(bk.OCDBackend, 'reset', lambda self, setup, pose: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(RuntimeError, match='boom'):
        b.reset(ACSetup(), StartPose(speed=0.))
    assert bk.Powertrain is stock_powertrain.Powertrain


def test_qss_profile_for_the_ac_car(prof, track):
    key = prof.meta['key']
    assert 80. < prof.lap_time_s < 90. and key['car'] == 'ac_sf70h'
    for k in ('ac_replica_sha256', 'ac_f1modell_sha256', 'ac_accar_commit', 'ac_accar_sources_sha256', 'ac_package_sha256', 'ac_config'):
        assert k in key, k
    assert key['ac_config']['brake_torque_total_Nm'] == 7800.
    # a changed calibration constant or brake torque changes the key (no stale cache), a switch does not
    s = setups.get('ac_default')
    k0 = qss_profile.cache_key(track, s, 'ac_sf70h', False, 7800.)
    assert k0 == key
    ac.register(AcCarConfig(rod_to_height_front=2.0), strict=True)
    try:
        assert qss_profile.cache_key(track, s, 'ac_sf70h', False, 7800.) != k0
    finally:
        ac.register(AcCarConfig(), strict=True)
    ac.register(AcCarConfig(gate='off', snap=False), strict=True)
    try:
        assert qss_profile.cache_key(track, s, 'ac_sf70h', False, 7800.) == k0
    finally:
        ac.register(AcCarConfig(), strict=True)
    assert qss_profile.default_path('Catalunya', 'ac_default', car='ac_sf70h', brake_torque_Nm=7800.).name == 'qss_profile_Catalunya_ac_default_ac_sf70h_brake7800.npz'
    assert qss_profile.qss_functions('ac_sf70h')[0].__module__ == 'rlsetup.ac.qss'


def test_ac_qss_matches_the_spec_default_lap_and_dispatch_helpers(prof, track):
    cfg = ac_env_config('Catalunya')
    from rlsetup.driving.reference import ReferenceLine
    ref = ReferenceLine.for_track(track, 'path')
    v, t = corners.line_speed_profile(track, ref, prof, cfg)
    assert t == pytest.approx(prof.lap_time_s, rel=1e-9) and v.shape == (len(ref.path) - 1,)
    assert qss_profile.line_lap_time(prof, track, ref.path, cfg) == pytest.approx(prof.lap_time_s, rel=1e-9)


def test_driving_env_runs_on_the_ac_car_and_reports_its_provenance(prof, track):
    cfg = ac_env_config('Catalunya')
    env = DrivingEnv(cfg, track=track, qss=prof)
    obs, info = env.reset(seed=1)
    assert isinstance(info['setup'], ACSetup) and info['setup_warnings'] == []
    for _ in range(20):
        obs, r, term, trunc, info = env.step(np.array([0., 0.2, -1.], dtype=np.float32))
        assert np.all(np.isfinite(obs)) and np.isfinite(r)
    meta = env.env_metadata()
    json.dumps(meta)                                                    # serialisable
    ac_meta = meta['ac_car']
    assert ac_meta['ac_accar']['commit'].startswith('b51f7b4') and ac_meta['ac_config_full']['brake_torque_total_Nm'] == 7800.
    assert ac_meta['ac_replica_sha256'] == tr.load_car().sha256 and 'differential' in ac_meta['ac_calibration_status']
    assert meta['config']['car'] == 'ac_sf70h' and meta['setup'] == ACSetup().to_dict()
    assert bk.Powertrain is stock_powertrain.Powertrain


def test_ground_contact_gate_refuses_a_setup_at_reset_in_the_env(prof, track):
    env = DrivingEnv(ac_env_config('Catalunya'), track=track, qss=prof)
    from rlsetup.ac.car import InfeasibleSetup
    with pytest.raises(InfeasibleSetup):
        env.reset(seed=1, options={'setup': ACSetup(**GATE_REFUSED_AT_85)})       # min front rod + softest front heave + wing 20: front axle -1.4 mm at 85 m/s
    env.reset(seed=1, options={'setup': ACSetup(wing_front_deg=10.)})


# --- failure modes of hosting the AC car ------------------------------------------------------------------------------------------
def test_soft_registration_fails_quietly_and_strict_raises(monkeypatch):
    monkeypatch.setattr(sources, 'ocd_lap_supports_ac', lambda: False)
    saved = dict(accar_mod._STATE), dict(accar_mod.REGISTER_STATUS)
    try:
        assert ac.register() is None and 'ocd_first_lap-f1' in accar_mod.REGISTER_STATUS['reason']
        with pytest.raises(sources.AcUnavailable):
            ac.register(strict=True)
    finally:
        accar_mod._STATE.update(saved[0])
        accar_mod.REGISTER_STATUS.clear()
        accar_mod.REGISTER_STATUS.update(saved[1])


def test_accar_must_be_the_pinned_version(monkeypatch):
    ident = sources.accar_identity()
    assert ident['commit'].startswith(sources.ACCAR_PINNED_COMMIT) and ident['sources_sha256'] == sources.ACCAR_PINNED_SOURCES_SHA256
    monkeypatch.setattr(sources, 'ACCAR_PINNED_SOURCES_SHA256', '0' * 64)
    monkeypatch.setattr(sources, '_ACCAR_CHECKED', {})
    with pytest.raises(sources.AcUnavailable, match='not the pinned version'):
        sources.accar_identity()
    assert sources.accar_identity(verify=False)['commit']


def test_a_stock_checkout_is_detected():
    assert sources.ocd_lap_supports_ac() is True
    assert sources.f1modell_sha256() == sources.f1modell_sha256(sources.f1modell_dir())
    assert len(sources.package_sha256()) == 64
