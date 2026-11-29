"""T8: the AC car in spawn and forkserver children (docs/specs/AC_CAR_knobs.md): the registry works, make_backend returns the AC backend, and the
rollout hash is identical in process and across processes for the default and one non-default setup."""
import multiprocessing as mp
import os
import subprocess
import sys
import pytest

from ac_helpers import needs_ac, rollout_hash, child_rollouts

pytestmark = needs_ac

SETUPS = [{}, {'wing_front_deg': 8., 'spring_front_kNpm': 60., 'rod_front_u': 300., 'camber_front_u': -25., 'toe_rear_u': -50., 'heave_spring_front_kNpm': 160., 'heave_spring_rear_kNpm': 90.}]


@pytest.fixture(scope='module')
def in_process():
    return [rollout_hash(kw) for kw in SETUPS]


def test_in_process_is_deterministic_and_uses_the_ac_backend(in_process):
    again = [rollout_hash(kw) for kw in SETUPS]
    assert [r['hash'] for r in again] == [r['hash'] for r in in_process]
    assert in_process[0]['hash'] != in_process[1]['hash']                 # the setup is felt
    assert all(r['backend'] == 'AcSetupBackend' for r in in_process)
    assert 87.5 < in_process[0]['qss_lap_s'] < 89.5                        # 88.44 s at 7.8 kN m, ctrl_turbo0 (85.79 s with Jad's 'ac' law)


@pytest.mark.parametrize('method', ['spawn', 'forkserver'])
def test_t8_child_process_gives_the_same_hashes(method, in_process):
    ctx = mp.get_context(method)
    q = ctx.Queue()
    p = ctx.Process(target=child_rollouts, args=(q, SETUPS))
    p.start()
    try:
        got = q.get(timeout=120)
    finally:
        p.join(30)
        if p.is_alive():
            p.kill()
    assert p.exitcode == 0
    assert got == in_process


def test_first_register_in_a_fresh_process_keeps_its_own_config():
    """Regression: register(cfg) imports rlsetup.driving (corner-profile dispatch), whose __init__ registers the DEFAULT config on its first import in a process;
    that used to replace the cfg of a first explicit register() (a brake-torque 15 600 config silently ran at 7 800)."""
    code = ("from rlsetup import ac; from rlsetup.ac.data import AcCarConfig; ac.register(AcCarConfig(brake_torque_total_Nm=15600.), strict=True); "
            "from rlsetup.ac import car; print(car.active_config().brake_torque_total_Nm, car.spec().brake_torque_Nm)")
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120, env={**os.environ, 'PYTHONPATH': os.pathsep.join(p for p in sys.path if p)})
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.split()[-2:] == ['15600.0', '15600.0'], r.stdout + r.stderr[-400:]
