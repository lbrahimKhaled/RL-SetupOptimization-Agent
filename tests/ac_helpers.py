"""Shared helpers of the AC knob tests (tests/test_acknob_*.py): availability check, own ini parser (independent of accar)."""
from pathlib import Path
import re
import pytest

from rlsetup import ac
from rlsetup.ac import sources

HAS_AC = ac.available()

# A legal setup (inside setup.ini bounds, on the grid) that truly bottoms out at the default ground-contact gate (85 m/s, 4 s, 0 mm) on the replica with
# ride_height_ref 59.2 / 77.0 mm (change F1, 30 Nov): front rod at MIN, softest front heave spring, front wing 20 deg -> front axle -1.4 mm after 4 s at 85 m/s.
# The lowest front rod alone (+5.4 mm) and rod + softest heave spring (+1.9 mm) pass at 85 m/s; before change F1 (45 / 90 mm) the lowest rod alone was refused.
GATE_REFUSED_AT_85 = dict(rod_front_u=100., heave_spring_front_kNpm=80., wing_front_deg=20.)
needs_ac = pytest.mark.skipif(not HAS_AC, reason='the AC car needs ocd_lap with the AC CarSpec fields (PYTHONPATH=ocd_first_lap-f1), accar at the '
                                                  'pinned commit and data/ac/replica_f1modell_v2.json (scripts/ac_build_replica_v2.py): '
                                                  + str(ac.car.REGISTER_STATUS.get('reason')))


def parse_ini(path):
    """{section: {key: value string}} of an AC .ini (comments after ';' and '//' lines dropped); duplicate keys keep the first."""
    out, cur = {}, None
    for line in Path(path).read_text(encoding='latin-1').splitlines():
        line = line.split(';')[0].strip()
        if not line or line.startswith('//'):
            continue
        m = re.match(r'\[(.+)\]', line)
        if m:
            cur = out.setdefault(m.group(1), {})
        elif '=' in line and cur is not None:
            k, v = line.split('=', 1)
            cur.setdefault(k.strip(), v.strip())
    return out


def f1modell(name):
    return parse_ini(sources.f1modell_dir() / name)


def setup_ini_range(item):
    """(MIN, MAX, STEP) of a setup.ini section."""
    s = f1modell('setup.ini')[item]
    return float(s['MIN']), float(s['MAX']), float(s['STEP'])


# --- shared by the process tests (T8): run in the parent and in spawn / forkserver children -------------------------------------------------
def rollout_hash(setup_kwargs, n_decisions=250, f=0.7):
    """sha256 of the (observation, reward) stream of a DemoPolicy evaluation start on Catalunya with the AC car at `setup_kwargs` (ACSetup fields),
    plus the type name of the backend and whether `cars.get('ac_sf70h')` resolved. Top-level so that a spawn child can import it."""
    import hashlib
    import numpy as np
    from ocd_lap import cars
    from ocd_lap.track import Track
    from rlsetup.driving import qss_profile, setups
    from rlsetup.driving.demo_driver import DemoPolicy
    from rlsetup.driving.env import DrivingEnv
    from rlsetup.ac.env import ac_env_config
    from rlsetup.ac.knobs import ACSetup
    cfg = ac_env_config('Catalunya')
    assert cars.get('ac_sf70h').setup_cls is ACSetup
    track = Track('Catalunya')
    prof, _ = qss_profile.compute(track, setups.get('ac_default'), car=cfg.car, brake_torque_Nm=cfg.max_brake_torque_Nm)
    env = DrivingEnv(cfg, track=track, qss=prof, setup=ACSetup(**setup_kwargs))
    env.reset(options={'evaluation': True})
    pol = DemoPolicy(env, f)
    pol.reset()
    h = hashlib.sha256()
    for _ in range(n_decisions):
        obs, r, term, trunc, info = env.step(pol())
        h.update(np.asarray(obs, dtype=np.float32).tobytes() + np.float64(r).tobytes())
        if term or trunc:
            break
    return {'hash': h.hexdigest(), 'backend': type(env.backend).__name__, 'qss_lap_s': prof.lap_time_s}


def child_rollouts(queue, setups_kwargs):
    queue.put([rollout_hash(kw) for kw in setups_kwargs])
