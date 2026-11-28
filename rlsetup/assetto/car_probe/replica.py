"""The probe's maneuvers on our AC backend (rlsetup.ac), for the comparisons of brake torque, turbo law and wing / aero.

Needs the AC car to be hostable (ocd_lap with the AC CarSpec fields: PYTHONPATH=<ocd_first_lap-f1>, accar at the pinned commit, the replica file).
The Windows PC may lack accar; then the probe records the measurements and `python -m rlsetup.assetto.car_probe --analyze FILE` finishes the
comparison on the Mac. Samples are taken every 40 ms (20 physics steps of 2 ms), the rate of the AC telemetry, so the same estimators apply.

Turbo variants (docs/handoff/AC_CAR_check.md §1.4): 'jad' = the replica's own boost law (758 kW peak, AcCarConfig.turbo = 'ac'); 'ctrl_turbo0' = the
rpm x gear boost target of F1MODELL/ctrl_turbo0.ini (about 531 kW). The second is installed on one backend instance only (the powertrain's
`_boost_target`), never in the shared classes.
"""
import math
import re

import numpy as np

from .config import G

DT_S = .04
STEPS = 20


def available():
    """(True, '') if the AC car can be hosted in this process, else (False, reason)."""
    try:
        from rlsetup import ac
    except Exception as exc:                                 # noqa: BLE001 - any import problem means: no replica here
        return False, f'{type(exc).__name__}: {exc}'
    if ac.available():
        return True, ''
    return False, str(ac.car.REGISTER_STATUS.get('reason'))


def ctrl_turbo0_laws(folder=None):
    """((rpm, boost) LUT, (gear index, factor) LUT) of F1MODELL/ctrl_turbo0.ini: CONTROLLER_0 = rpm, CONTROLLER_1 = gear (index 1 = first gear)."""
    from rlsetup.ac import sources
    text = (sources.f1modell_dir() if folder is None else __import__('pathlib').Path(folder)).joinpath('ctrl_turbo0.ini').read_text(errors='replace').replace('\r', '')
    luts = re.findall(r'LUT=\(\|(.*?)\|\)', text)
    if len(luts) < 2:
        raise ValueError('ctrl_turbo0.ini: expected two LUT lines')
    parse = lambda s: np.array([[float(a) for a in kv.split('=')] for kv in s.strip('|').split('|') if '=' in kv])
    return parse(luts[0]), parse(luts[1])


def _backend(brake_total_Nm, wing_front_deg=None, *, variant='jad', setup=None, gate='off'):
    from rlsetup.ac.car import make_ac_backend
    from rlsetup.ac.data import AcCarConfig
    from rlsetup.ac.knobs import ACSetup
    cfg = AcCarConfig(brake_torque_total_Nm=float(brake_total_Nm), gate=gate)
    b = make_ac_backend(max_brake_torque_Nm=float(brake_total_Nm), cfg=cfg)
    setup = setup if setup is not None else ACSetup() if wing_front_deg is None else ACSetup(wing_front_deg=float(wing_front_deg))
    return b, setup


def _install_variant(b, variant, boost_scale=1.):
    """Patch the turbo law of this backend's powertrain (after reset). 'jad': nothing (optionally scaled boost); 'ctrl_turbo0': the controller's target."""
    pt = b.powertrain
    tb = b.ac_model.powertrain['turbo']
    if variant == 'ctrl_turbo0':
        rpm_lut, gear_lut = ctrl_turbo0_laws()
        cap = min(tb['wastegate'] or tb['max_boost'], tb['max_boost'])

        def target(rpm):
            return min(cap, float(np.interp(rpm, rpm_lut[:, 0], rpm_lut[:, 1])) * float(np.interp(pt.gear + 1, gear_lut[:, 0], gear_lut[:, 1]))) * pt.pedal ** tb['gamma']
        pt._boost_target = target
    elif variant != 'jad':
        raise ValueError(f'unknown turbo variant {variant!r}')
    if boost_scale != 1.:
        inner = pt._boost_target
        pt._boost_target = lambda rpm: boost_scale * inner(rpm)
    return pt


def _warmup(b, v0_mps, seconds):
    """Hold `v0_mps` with the speed PI of ocd_lap.manoeuvres for `seconds` (the probe's warm-up: gearbox and turbo reach the state they have at the start
    of the full-throttle phase). Returns the last state."""
    from ocd_lap.backend import Inputs
    from ocd_lap.manoeuvres import DT_CONTROL, _speed_pedals
    st, integral = None, 0.
    for _ in range(int(seconds / DT_CONTROL)):
        err = v0_mps - (st['vx'] if st else v0_mps)
        integral = float(np.clip(integral + err * DT_CONTROL, -5., 5.))
        st = b.step(Inputs(0., *_speed_pedals(err, integral)), 10)
    return st


def _sample(b, state, t, brake):
    pt = b.powertrain
    return {'t': t, 'v': state['vx'], 'x': state['x'], 'gear': b.gear, 'rpm': pt.rpm(b.car.rear_axle_omega()), 'brake': brake,
            'kappa_front': .5 * (abs(b.get_telemetry()['kappa_FL']) + abs(b.get_telemetry()['kappa_FR']))}


def _arrays(rows):
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def run_accel_brake(brake_total_Nm, v0_mps, *, v_brake_mps, brake_pedal=1., v_end_mps=0., variant='jad', boost_scale=1., t_max_s=60., warmup_s=1.5):
    """Hold `v0_mps` for `warmup_s`, then full throttle until `v_brake_mps`, then brake pedal `brake_pedal` until `v_end_mps` (0 = until the speed falls
    below 1 m/s, the loop stops at t_max_s). Returns arrays t, v, x, gear, rpm, brake (pedal), kappa_front sampled every 40 ms from the full throttle."""
    from ocd_lap.backend import Inputs, StartPose
    b, setup = _backend(brake_total_Nm)
    b.reset(setup, StartPose(0., 0., 0., float(v0_mps)))
    _install_variant(b, variant, boost_scale)
    state = _warmup(b, v0_mps, warmup_s)
    rows, t, braking = [], 0., False
    while t < t_max_s:
        if not braking and state['vx'] >= v_brake_mps:
            braking = True
        pedal = brake_pedal if braking else 0.
        state = b.step(Inputs(0., 0. if braking else 1., pedal), STEPS)
        t += DT_S
        rows.append(_sample(b, state, t, pedal))
        if braking and state['vx'] <= max(v_end_mps, 1.):
            break
        if not all(math.isfinite(x) for x in state.values()):
            raise RuntimeError('non-finite replica state')
    return _arrays(rows)


def run_wot(v0_mps, seconds, *, variant='jad', brake_total_Nm=7800., boost_scale=1., warmup_s=1.5):
    """`warmup_s` at `v0_mps`, then full throttle for `seconds` on the replica (default setup): arrays as run_accel_brake."""
    from ocd_lap.backend import Inputs, StartPose
    b, setup = _backend(brake_total_Nm)
    b.reset(setup, StartPose(0., 0., 0., float(v0_mps)))
    _install_variant(b, variant, boost_scale)
    _warmup(b, v0_mps, warmup_s)
    rows, t = [], 0.
    while t < seconds:
        state = b.step(Inputs(0., 1., 0.), STEPS)
        t += DT_S
        rows.append(_sample(b, state, t, 0.))
    return _arrays(rows)


def hold_speed(wing_front_deg, speed_mps, *, seconds=6., average_s=2., brake_total_Nm=7800., setup=None):
    """The replica held at `speed_mps` by a speed PI (the 4 s hold of rlsetup.ac.car.ground_contact, here `seconds`), gate off. Returns the means over the
    last `average_s` seconds: ride heights front / rear [m], tyre loads Fz FL..RR [N], aero_Fz_N, and the same at a standstill (static) for the loads."""
    import numpy as np
    from ocd_lap.backend import Inputs, StartPose
    from ocd_lap.manoeuvres import DT_CONTROL, _speed_pedals
    b, setup = _backend(brake_total_Nm, wing_front_deg, setup=setup)
    out = {}
    st = b.reset(setup, StartPose(0., 0., 0., 0.))
    for _ in range(25):                                       # 0.5 s at rest: static loads and heights
        st = b.step(Inputs(0., 0., 0.), STEPS)
    t = b.get_telemetry()
    out['static'] = {'load_N': [t[f'Fz_{w}_N'] for w in ('FL', 'FR', 'RL', 'RR')], 'ride_height_front_m': t['ride_height_front_m'],
                     'ride_height_rear_m': t['ride_height_rear_m']}
    st = b.reset(setup, StartPose(0., 0., 0., float(speed_mps)))
    integral, acc = 0., []
    n = int(seconds / DT_CONTROL)
    for k in range(n):
        err = speed_mps - st['vx']
        integral = float(np.clip(integral + err * DT_CONTROL, -5., 5.))
        st = b.step(Inputs(0., *_speed_pedals(err, integral)), 10)
        if k * DT_CONTROL >= seconds - average_s:
            t = b.get_telemetry()
            acc.append([t[f'Fz_{w}_N'] for w in ('FL', 'FR', 'RL', 'RR')] + [t['ride_height_front_m'], t['ride_height_rear_m'], t['aero_Fz_N'], st['vx']])
    m = np.mean(acc, axis=0)
    out.update({'load_N': [float(x) for x in m[:4]], 'ride_height_front_m': float(m[4]), 'ride_height_rear_m': float(m[5]), 'aero_Fz_N': float(m[6]),
                'speed_mps': float(m[7])})
    return out


def aero_cza(speed_mps, rh_front_m, rh_rear_m, front_deg, rear_deg):
    """AC's own wing law (accar AcAero) at the given ride heights: {'front', 'rear'} CzA [m2] and 'cxa'; None if the model is not available."""
    try:
        from rlsetup.ac.aero import get_model
        r = get_model().evaluate(speed_mps * 3.6, rh_front_m, rh_rear_m, front_deg, rear_deg)
        return {'front': r['front'], 'rear': r['rear'], 'cxa': r['cxa']}
    except Exception:                                         # noqa: BLE001
        return None


def car_constants():
    """Replica numbers the fits use: wheelbase, CG to the axles, static ride heights, CG height, mass, air density, drag area."""
    from rlsetup.ac.translate import load_car
    car = load_car()
    g, k = car.geometry, car.constants
    P = 'vehicle_dynamics_double_track.'
    ocd = car.default_ocd
    return {'wheelbase_m': g.wheelbase_m, 'cg_to_front_axle_m': g.cog_to_front_axle_m, 'cg_to_rear_axle_m': g.wheelbase_m - g.cog_to_front_axle_m,
            'ride_height_ref_m': dict(k['ride_height_ref_m']), 'cg_height_m': ocd[P + 'cog.height_m'], 'mass_kg': ocd[P + 'mass_vehicle_kg'],
            'front_weight_share': k['cg_location'], 'air_density': ocd.get(P + 'aerodynamics.air_density_kgpm3', 1.2),
            'c_d': ocd.get(P + 'aerodynamics.c_d'), 'area_m2': ocd.get(P + 'aerodynamics.A_m2', 1.)}
