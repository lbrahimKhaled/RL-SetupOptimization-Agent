"""T8: the AC car in spawn and forkserver children (docs/specs/AC_CAR_knobs.md): the registry works, make_backend returns the AC backend, and the
rollout hash is identical in process and across processes for the default and one non-default setup."""
import multiprocessing as mp
import pytest

from ac_helpers import needs_ac, rollout_hash, child_rollouts

pytestmark = needs_ac

SETUPS = [{}, {'wing_front_deg': 8., 'spring_front_kNpm': 60., 'rod_front_u': 300., 'camber_front_u': -25., 'toe_rear_u': -50., 'damp_bump_front_Nspm': 2000.}]


@pytest.fixture(scope='module')
def in_process():
    return [rollout_hash(kw) for kw in SETUPS]


def test_in_process_is_deterministic_and_uses_the_ac_backend(in_process):
    again = [rollout_hash(kw) for kw in SETUPS]
    assert [r['hash'] for r in again] == [r['hash'] for r in in_process]
    assert in_process[0]['hash'] != in_process[1]['hash']                 # the setup is felt
    assert all(r['backend'] == 'AcSetupBackend' for r in in_process)
    assert 85.0 < in_process[0]['qss_lap_s'] < 86.5                        # 85.77 s at 7.8 kN m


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
