"""QSS g-g-v and lap time on the AC car (port of runs/ac_car_check/ac_common.qss_line from public pieces, docs/specs/AC_CAR_knobs.md §3 item 3).

`ocd_lap.qss_lap.lap_time` has no `overrides` hand-over for the whole pass and takes the engine limit from the stock TUM Powertrain
(`qss_lap.machine_limit`, imported at module level, so the AC powertrain patch never reaches it). Here the g-g-v is measured with
`overrides = fixed replica keys + ac_overrides(setup)` on the AC car, the speeds are 15..90 m/s with friction-ellipse exponent 2, and the engine
limit is the best-gear full-pedal force of the AC engine with the config's boost law (ctrl_turbo0 by default, rlsetup.ac.turbo) and no turbo lag:
optimistic, as in AC_CAR_check §4. The setup is snapped first when the config says so (O3), so the QSS of a setup is the QSS of the setup that is driven.

`measure_ggv` and `lap_time` mirror the signatures and return keys of `qss_lap.measure_ggv` / `qss_lap.lap_time` that rlsetup uses.
"""
import numpy as np
import trajectory_planning_helpers as tph

from ocd_lap import qss_lap
from ocd_lap.backend import OCDBackend, StartPose
from ocd_lap.translator import P

from . import sources
from .car import active_config, spec, QSS_SPEEDS, QSS_DYN_MODEL_EXP
from .data import CAR_NAME
from .translate import load_car, merged_overrides, shim_setup


def _setup(setup, cfg):
    return setup.snapped() if cfg.snap else setup


def measure_ggv(setup, speeds=None, *, overrides=None, car=CAR_NAME, slip_limit=qss_lap.SLIP_LIMIT, brake_torque_Nm=None):
    """Rows [v, ax_brake, ay_max] and traction rows [v, ax_traction] plus per-speed details, as qss_lap.measure_ggv, for an ACSetup.
    `overrides` must be None (the AC overrides come from the setup); brake torque default = the config's total brake torque."""
    if overrides is not None:
        raise ValueError('the AC QSS builds its own overrides from the ACSetup')
    cfg = active_config()
    s = _setup(setup, cfg)
    merged, _ = merged_overrides(s, load_car(), cfg)
    return qss_lap.measure_ggv(shim_setup(s), QSS_SPEEDS if speeds is None else speeds, overrides=merged, car=spec(), slip_limit=slip_limit,
                               brake_torque_Nm=cfg.brake_torque_total_Nm if brake_torque_Nm is None else brake_torque_Nm)


def machine_limit(pt, params, speeds, turbo=None):
    """Engine-limited acceleration [m/s2] per speed: AC engine at full pedal, steady boost, best gear, no drag (qss_lap.machine_limit's role).
    `turbo` default = the config's law: 'ctrl_turbo0' takes the ctrl_turbo0.ini boost (rlsetup.ac.turbo), the others Jad's steady boost."""
    from accar.powertrain import full_throttle_axle_force
    from .turbo import full_throttle_axle_force as ctrl_force
    law = active_config().turbo if turbo is None else turbo
    m = params[P + 'mass_vehicle_kg']
    if law == 'ctrl_turbo0':
        return np.array([ctrl_force(pt, v) / m for v in speeds])
    return np.array([full_throttle_axle_force(pt, v, turbo='steady', wheel_radius_m=pt['wheel_radius_m']) / m for v in speeds])


def lap_time(setup, track, *, ggv_data=None, car=CAR_NAME, ers=False, drs=False, path=None, dyn_model_exp=None, slip_limit=qss_lap.SLIP_LIMIT):
    """QSS lap time on `track` for an ACSetup (qss_lap.lap_time's non-ERS branch with the AC engine). `path`: a closed (s, x, y) line instead of
    track.path. Returns lap_time_s, v_min_mps, v_max_mps, v_mean_mps, ggv, traction, details, drag_coeff, v_profile, s_m, car, ers, drs."""
    if ers or drs:
        raise ValueError('the AC car has no ERS / DRS model')
    sources.ensure_accar()
    cfg = active_config()
    s = _setup(setup, cfg)
    model = load_car()
    exp = QSS_DYN_MODEL_EXP if dyn_model_exp is None else dyn_model_exp
    ggv, traction, details = ggv_data if ggv_data is not None else measure_ggv(s, slip_limit=slip_limit)
    merged, _ = merged_overrides(s, model, cfg)
    backend = OCDBackend(overrides=merged, car=spec())
    backend.reset(shim_setup(s), StartPose(speed=0.))
    params = backend.params
    if path is None:
        path, kappa = track.path, track.curvature
        el = np.diff(path[:, 0])
    else:
        kappa, el = qss_lap.path_curvature(path)
    ggv_full = np.vstack([[0., ggv[0, 1], ggv[0, 2]], ggv, [100., ggv[-1, 1], ggv[-1, 2]]])
    drag = .5 * params[P + 'aerodynamics.air_density_kgpm3'] * params[P + 'aerodynamics.c_d'] * params[P + 'aerodynamics.A_m2']
    m = params[P + 'mass_vehicle_kg']
    v_grid = np.arange(0., 101., 5.)
    engine = machine_limit(model.powertrain, params, v_grid)
    trac = np.interp(v_grid, traction[:, 0], traction[:, 1])
    ax_machines = np.column_stack([v_grid, np.minimum(engine, trac)])
    v = tph.calc_vel_profile.calc_vel_profile(ax_max_machines=ax_machines, kappa=kappa, el_lengths=el, closed=True, drag_coeff=drag, m_veh=m, ggv=ggv_full,
                                              v_max=100., dyn_model_exp=exp)
    t = tph.calc_t_profile.calc_t_profile(vx_profile=np.r_[v, v[0]], el_lengths=el)
    return dict(car=CAR_NAME, ers=False, drs=False, lap_time_s=float(t[-1]), v_min_mps=float(v.min()), v_max_mps=float(v.max()),
                v_mean_mps=float((path[-1, 0] - path[0, 0]) / t[-1]), ggv=np.asarray(ggv).tolist(), traction=np.asarray(traction).tolist(), details=details,
                drag_coeff=drag, v_profile=v, s_m=path[:-1, 0])
