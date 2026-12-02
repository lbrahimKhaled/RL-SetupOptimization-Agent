"""T7: the non-AC path is untouched by the AC work (docs/specs/AC_CAR_knobs.md). Golden hashes were recorded BEFORE the env / backend refactor
from `OCDBackend(powertrain='engine', max_brake_torque_Nm=15000, car='sf70h_f1', ers=False).reset(setup, StartPose(speed=0))` and from a 150-decision
DemoPolicy rollout (Catalunya, bcn_f1_best, seed 3, f 0.6)."""
import hashlib
import json
import numpy as np
import pytest

from ocd_lap import cars
from ocd_lap.backend import OCDBackend, StartPose
from ocd_lap.track import Track
from rlsetup.driving import qss_profile, setups
from rlsetup.driving.backends import make_backend
from rlsetup.driving.config import EnvConfig
from rlsetup.driving.demo_driver import DemoPolicy
from rlsetup.driving.env import DrivingEnv

HAS_F1 = 'sf70h_f1' in cars.CARS
needs_f1 = pytest.mark.skipif(not HAS_F1, reason='sf70h_f1 needs ocd_first_lap branch sf70h-f1 on the path')

GOLDEN_PARAMS = {'bcn_f1_best': '813114a5f740683b6ba18d043a3e991e5cae3b5fc654e97c18055824fd797b86',
                 'sha_f1_best': '45302010f094e5c6884df87ac59de222c4066eb4e48c003c4e3c3e97247b6618',
                 'p1_TUM_f1': '428597eb4272c1c664b1702de73216afdd1ad7575ff987478580a02e16c00a53'}
GOLDEN_ROLLOUT = '1481585612cd7458c0985aaeb79d8cc8eb7fbf19a3f4533f51d74a48501062df'


def params_hash(b):
    return hashlib.sha256(json.dumps({'params': b.params, 'bias': b.brake_bias_front, 'max_brake': b.max_brake_torque_Nm, 'warnings': b.warnings},
                                     sort_keys=True).encode()).hexdigest()


@needs_f1
@pytest.mark.parametrize('name', sorted(GOLDEN_PARAMS))
def test_t7_sf70h_f1_parameters_equal_the_prerefactor_hash(name):
    b = make_backend(EnvConfig(car='sf70h_f1', max_brake_torque_Nm=15000.))
    b.reset(setups.get(name), StartPose(speed=0.))
    assert type(b) is OCDBackend
    assert params_hash(b) == GOLDEN_PARAMS[name]


@pytest.mark.parametrize('car, setup, brake', [('av21', 'p0', 12000.), ('sf70h_tum', 'p1_TUM', 15000.)])
def test_t7_make_backend_equals_the_old_direct_construction(car, setup, brake):
    cfg = EnvConfig(car=car, max_brake_torque_Nm=brake)
    new = make_backend(cfg)
    old = OCDBackend(powertrain='engine', max_brake_torque_Nm=cfg.max_brake_torque_Nm, car=cfg.car, ers=cfg.ers)
    for b in (new, old):
        b.reset(setups.get(setup), StartPose(speed=0.))
    assert type(new) is type(old) is OCDBackend
    assert params_hash(new) == params_hash(old)


@needs_f1
def test_t7_rollout_stream_equals_the_prerefactor_hash():
    cfg = EnvConfig(track='Catalunya', car='sf70h_f1', setup='bcn_f1_best', max_brake_torque_Nm=15000.)
    track = Track('Catalunya')
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qss = qss_profile.for_env(track, cfg)
    env = DrivingEnv(cfg, track=track, qss=qss)
    env.reset(seed=3)
    pol = DemoPolicy(env, 0.6)
    pol.reset()
    h = hashlib.sha256()
    for _ in range(150):
        obs, r, term, trunc, info = env.step(pol())
        h.update(np.asarray(obs, dtype=np.float32).tobytes())
        h.update(np.float64(r).tobytes())
        if term or trunc:
            break
    assert h.hexdigest() == GOLDEN_ROLLOUT
    assert 'ac_car' not in env.env_metadata()


def test_non_ac_cache_keys_have_no_ac_fields():
    track = Track('Shanghai')
    key = qss_profile.cache_key(track, setups.get('p0'), 'av21')
    assert not any(k.startswith('ac_') for k in key)
    if HAS_F1:
        key = qss_profile.cache_key(Track('Catalunya'), setups.get('bcn_f1_best'), 'sf70h_f1', False, 15000.)
        assert not any(k.startswith('ac_') for k in key)


def test_qss_functions_dispatch():
    from ocd_lap import qss_lap
    assert qss_profile.qss_functions('av21') == (qss_lap.measure_ggv, qss_lap.lap_time)
    assert qss_profile.qss_functions('sf70h_tum') == (qss_lap.measure_ggv, qss_lap.lap_time)
