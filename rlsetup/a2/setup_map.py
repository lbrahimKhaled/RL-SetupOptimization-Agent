"""Setup mapping and feasibility gate (spec §2.1, decision 0.5: all 15 critic knobs are set for every setup).

p (15, normalised to [-1, 1] with `ocd_lap.car_setup.KNOB` bounds, critic KNOB_ORDER) -> physical knobs
(`rlsetup.critic.knobs.denormalise`, actor-a1 worktree) -> the R5 setup (`bcn_f1_best`) with those 15 knobs
replaced (`Setup.replace`). A knob whose physical value is within `snap_rel_tol` (relative) of R5's takes R5's exact
value, so the R5 control is literally the R5 setup (normalise/denormalise is not bit-exact). Knobs outside the 15
(dampers, heave incl. heave_freq_front_hz 10 Hz outside its KNOB bound, final drive, preload, packers) stay at R5.

Feasibility (infeasible -> recorded, not driven): p inside [-1, 1]; min bar roll rate K_b >= 0
(`knob_feasibility`, critic CarConfig); no `ocd_lap.translator.translate` warning on the sf70h_f1 base parameters
(this includes OCD's own K_b < 0 clamp and `ocd_lap.aero_map.lift_warnings`); `lift_warnings(setup)` empty.
Units: SI / knob units of ocd_lap.car_setup (Hz, N m/rad, m, deg, share 0-1).
"""
import hashlib
import json
import numpy as np
from . import critic_link

P_BOUND_TOL = 1e-9


def knob_order():
    return critic_link.knob_order()


def physical_of(setup):
    """The 15 critic knobs of `setup` (physical, KNOB_ORDER)."""
    d = setup.to_dict()
    return np.array([float(d[k]) for k in knob_order()])


def p_of(setup):
    return critic_link.knobs().normalise(physical_of(setup))


def setup_from_physical(x, base, snap_rel_tol=1e-9):
    """`base` with all 15 critic knobs set to x (snapped to base within snap_rel_tol, relative)."""
    x = np.asarray(x, float)
    b = physical_of(base)
    vals = {}
    for k, xi, bi in zip(knob_order(), x, b):
        vals[k] = float(bi) if abs(xi - bi) <= snap_rel_tol * max(1., abs(bi)) else float(xi)
    return base.replace(**vals)


def setup_from_p(p, base, snap_rel_tol=1e-9):
    return setup_from_physical(critic_link.knobs().denormalise(np.asarray(p, float)), base, snap_rel_tol)


def setup_digest(setup):
    """sha256 (16 hex) of the full Setup.to_dict() (all knobs, not only the 15): cache key of the QSS / table."""
    return hashlib.sha256(json.dumps(setup.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def applied(setup, car='sf70h_f1', max_brake_torque_Nm=15000.):
    """(OCD parameters after `OCDBackend.reset(setup)`, wrapper brake bias front, warnings). Brake bias is not an OCD
    parameter: the backend applies it in its brake split."""
    from ocd_lap.backend import OCDBackend, StartPose
    be = OCDBackend(powertrain='engine', max_brake_torque_Nm=max_brake_torque_Nm, car=car)
    be.reset(setup, StartPose(speed=0.))
    md = be.run_metadata()
    return dict(md['parameters']), float(be.brake_bias_front), list(md['warnings'])


def applied_diff(setup, base, **kw):
    """{name: (base value, setup value)} of every applied OCD parameter (plus 'wrapper.brake_bias_front') that
    differs between `base` and `setup`, and the setup's warnings."""
    pa, ba, _ = applied(base, **kw)
    pb, bb, w = applied(setup, **kw)
    diff = {k: (pa.get(k), pb.get(k)) for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)}
    if ba != bb:
        diff['wrapper.brake_bias_front'] = (ba, bb)
    return diff, w


def feasibility(p, setup, car='sf70h_f1', max_brake_torque_Nm=15000.):
    """{'feasible', 'reasons' [str], 'kb_min_Nm_per_rad', 'translator_warnings', 'lift_warnings'}."""
    from ocd_lap.aero_map import lift_warnings
    p = np.asarray(p, float)
    reasons = []
    if not np.all(np.isfinite(p)) or np.any(np.abs(p) > 1. + P_BOUND_TOL):
        reasons.append('p outside [-1, 1]')
    kb = float(critic_link.knobs().knob_feasibility(p[None])[0])    # (1, 15): the helper wants an array batch
    if not kb >= 0.:
        reasons.append(f'K_b min {kb:.0f} N m/rad < 0')
    _, _, tw = applied(setup, car=car, max_brake_torque_Nm=max_brake_torque_Nm)
    lw = list(lift_warnings(setup))
    reasons += [f'translator: {w}' for w in tw] + [f'lift: {w}' for w in lw if w not in tw]
    return {'feasible': not reasons, 'reasons': reasons, 'kb_min_Nm_per_rad': kb, 'translator_warnings': tw,
            'lift_warnings': lw}
