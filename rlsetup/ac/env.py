"""EnvConfig preset for the AC car (docs/specs/AC_CAR_knobs.md §3 item 6).

`EnvConfig.max_brake_torque_Nm` defaults to 12 kN m for every car and the env passes it to the backend, overriding the CarSpec; for the AC car it
must be the car's brake-torque PARAMETER (`AcCarConfig.brake_torque_total_Nm`, O5: 7.8 kN m, x2 reading). `ac_env_config` builds the config with it
(`make_backend` refuses the generic 12 kN m for the AC car).

Demo driver for the AC car (placeholders, tuned for sf70h_f1 / the earlier AC checks):
  traction control 0.06 / 0.03  kept from sf70h_f1 (conservative: the AC longitudinal tyre curve peaks at slip ratio 0.12)
  brake cap                     the demo driver's brake pedal cap is a fraction of the total brake torque; 0.3 x 15.6 kN m = 4.7 kN m was the
                                absolute value of the AC checks (below the no-aero lock limit of this car, about 4.75 kN m), so the cap is
                                BRAKE_CAP_TORQUE_NM / total
Turbo law: AcCarConfig.turbo ('ctrl_turbo0' default since 29 Nov 2026, from the in-game probe; 'ac' / 'steady' / 'linear' remain available; rlsetup.ac.turbo).
"""
from dataclasses import replace

from ..driving.config import DemoConfig, EnvConfig
from .car import active_config
from .data import CAR_NAME, SETUP_NAME

BRAKE_CAP_TORQUE_NM = 4700.    # PLACEHOLDER absolute brake-torque cap of the demo driver [N m, total]
TRACTION_SLIP_START, TRACTION_SLIP_SPAN = .06, .03


def demo_config(brake_torque_total_Nm):
    return DemoConfig(traction_slip_start=TRACTION_SLIP_START, traction_slip_span=TRACTION_SLIP_SPAN,
                      brake_cap=round(min(1., BRAKE_CAP_TORQUE_NM / brake_torque_total_Nm), 3))


def ac_env_config(track='Catalunya', *, cfg=None, **overrides):
    """EnvConfig for the AC car on `track`: car 'ac_sf70h', setup 'ac_default', the brake-torque parameter, the demo driver preset above.
    `overrides` replace any EnvConfig field (e.g. reference='csv:...', setup=...)."""
    cfg = active_config() if cfg is None else cfg
    base = EnvConfig(track=track, car=CAR_NAME, setup=SETUP_NAME, max_brake_torque_Nm=cfg.brake_torque_total_Nm, demo=demo_config(cfg.brake_torque_total_Nm))
    return replace(base, **overrides)
