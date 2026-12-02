"""Backend factory of the driving env: the stock OCDBackend for every car of ocd_lap, `AcSetupBackend` for the AC car (docs/specs/AC_CAR_knobs.md §3 item 2).

`make_backend(cfg)` is what `DrivingEnv` calls for its `backend_factory`. For every non-AC car it constructs exactly what the env constructed before
(same arguments), so nothing changes for sf70h_f1 / sf70h_tum / av21 (test T7: hash of the OCD parameters and a rollout hash equal the pre-refactor ones).
"""
from ocd_lap.backend import OCDBackend

from ..ac import is_ac_car

# EnvConfig's generic default; for the AC car it would silently put 12 kN m of brake torque on a car whose parameter is `AcCarConfig.brake_torque_total_Nm`
GENERIC_BRAKE_TORQUE_NM = 12000.


def make_backend(cfg):
    """A new vehicle backend for the EnvConfig `cfg` (car, max_brake_torque_Nm, ers)."""
    if is_ac_car(cfg.car):
        from ..ac.car import make_ac_backend, active_config
        if cfg.max_brake_torque_Nm == GENERIC_BRAKE_TORQUE_NM and active_config().brake_torque_total_Nm != GENERIC_BRAKE_TORQUE_NM:
            raise ValueError('EnvConfig.max_brake_torque_Nm is the generic default 12000 N m, not the AC car\'s brake torque '
                             f'({active_config().brake_torque_total_Nm:g} N m): build the config with rlsetup.ac.env.ac_env_config()')
        return make_ac_backend(max_brake_torque_Nm=cfg.max_brake_torque_Nm, ers=cfg.ers)
    return OCDBackend(powertrain='engine', max_brake_torque_Nm=cfg.max_brake_torque_Nm, car=cfg.car, ers=cfg.ers)
