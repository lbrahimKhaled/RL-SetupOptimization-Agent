"""The AC car as an ocd_lap car: registry, backend with the AC translator, ground-contact gate, provenance (docs/specs/AC_CAR_knobs.md §2.1, §3).

`register()` puts a `CarSpec` called 'ac_sf70h' into `ocd_lap.cars.CARS` (idempotent; called when `rlsetup.driving` is imported, so
forkserver / spawn workers, demo and eval processes have it). `cars.default_setup('ac_sf70h')` is then an `ACSetup`.

`AcSetupBackend` is a dynamic subclass of the class `accar.ocdlap_glue.build` returns (Jad's code is wrapped, never edited). Per reset it
(1) snaps the setup (O3), (2) computes the owned OCD keys (translate.ac_overrides) and sets `overrides = fixed replica keys + owned` -- OCD applies
`overrides` after its own setup translation, so the AC values win --, (3) checks the ground-contact gate (O4), (4) resets with a private shim `Setup`
that carries only the brake bias and final drive 1.0, and (5) restores `ocd_lap.backend.Powertrain` in `finally` (Jad's reset leaves the AC powertrain
class installed for every later backend of the process: AC_CAR_check §2.3).
"""
from functools import lru_cache
import warnings

from . import sources
from .data import AcCarConfig, CAR_NAME, CALIBRATION_STATUS, TURBO_LAWS
from .knobs import ACSetup
from .translate import load_car, ac_overrides, shim_setup, merged_overrides
from .turbo import install_ctrl_turbo0

QSS_SPEEDS = (15., 30., 45., 60., 75., 90.)    # g-g-v speeds [m/s]; the car reaches ~94 m/s (sf70h_f1's default list stops at 75)
QSS_DYN_MODEL_EXP = 2.0                        # friction-ellipse exponent (sf70h_f1's value)
DESCRIPTION = 'Assetto Corsa Ferrari SF70H (F1MODELL data, accar b51f7b4) as an OCD car, AC knob translator'

REGISTER_STATUS = {'registered': False, 'reason': 'not tried'}    # why the car is (not) in cars.CARS in this process
_STATE = {'cfg': None, 'spec': None}


class InfeasibleSetup(ValueError):
    """The ground-contact gate (O4) refused a setup: the dynamic front or rear ride height at the gate speed is below the minimum."""


def active_config():
    """The AcCarConfig of this process: the one `register()` was last called with, else defaults + RLSETUP_AC_CONFIG."""
    return _STATE['cfg'] if _STATE['cfg'] is not None else AcCarConfig.from_env()


def build_spec(model, cfg):
    """The ocd_lap CarSpec of the AC car: `ocd` = the replica (fixed keys + the default setup's owned keys), steering lock, brake torque (parameter),
    footprint of the replica, QSS speeds up to 90 m/s with exponent 2, setup_cls = ACSetup."""
    from ocd_lap import cars
    cs, pt = model.replica['car_spec'], model.replica['powertrain']
    footprint = tuple(tuple(float(v) for v in p) for p in cs['footprint'])
    mass = model.replica['ocd']['vehicle_dynamics_double_track.mass_vehicle_kg']
    return cars.CarSpec(name=CAR_NAME, ocd=dict(model.default_ocd), rear_axle_m=cs['rear_axle_m'], wheelbase_m=cs['wheelbase_m'], driver_mass_kg=mass,
                        driver_radius_m=pt['wheel_radius_m'], footprint=footprint, ers=None, qss_dyn_model_exp=QSS_DYN_MODEL_EXP, qss_speeds=QSS_SPEEDS,
                        description=DESCRIPTION, steer_max_rad=cs['steer_max_rad'], steer_rate_max_radps=cs['steer_rate_max_radps'],
                        brake_torque_Nm=cfg.brake_torque_total_Nm, setup_cls=ACSetup)


def register(cfg=None, *, strict=False):
    """Register the AC car in `ocd_lap.cars.CARS` (replaces an earlier entry; the entry is rebuilt if `cfg` differs). Returns the CarSpec.
    strict=False (the import-time call of rlsetup.driving): returns None, with the reason in REGISTER_STATUS, when this checkout cannot host the AC
    car (ocd_lap without the AC CarSpec fields, replica file missing, accar missing or not the pinned version). strict=True raises instead."""
    try:
        if not sources.ocd_lap_supports_ac():
            raise sources.AcUnavailable("the importable ocd_lap has no CarSpec.steer_max_rad / brake_torque_Nm / setup_cls: put ocd_first_lap-f1 (or -ac) "
                                        "first on PYTHONPATH (the venv's default ocd_first_lap checkout lacks them)")
        cfg = cfg if cfg is not None else AcCarConfig.from_env()
        try:
            sources.ensure_accar()
        except sources.AcUnavailable as e:
            if not strict and 'not the pinned version' in str(e):
                warnings.warn(f'AC car not registered: {e}', stacklevel=2)       # accar is there but is not the pinned one: say so even in soft mode
            raise
        model = load_car()
        from ocd_lap import cars
        spec = build_spec(model, cfg)
        # The dispatch imports rlsetup.driving, whose __init__ calls register() with the default config when it is imported for the first time in this process:
        # do that first, so the state set below is the one of THIS call (otherwise a first register(cfg) was silently replaced by the defaults).
        _dispatch_corner_profile()
        cars.CARS[CAR_NAME] = spec
        _STATE.update(cfg=cfg, spec=spec)
        REGISTER_STATUS.update(registered=True, reason='ok')
        return spec
    except (sources.AcUnavailable, FileNotFoundError, ImportError) as e:
        REGISTER_STATUS.update(registered=False, reason=str(e))
        if strict:
            raise
        return None


def _dispatch_corner_profile():
    """Make `rlsetup.driving.corners.line_speed_profile` use the AC QSS for the AC car (corners.py is not edited: its sha256 is part of every corner-table
    cache key and pinned by tests/test_r4.py). Every other car goes through the original function unchanged. Idempotent."""
    from rlsetup.driving import corners
    from . import is_ac_car
    orig = corners.line_speed_profile
    if getattr(orig, '_ac_dispatch', False):
        return

    def line_speed_profile(track, ref, qss, env_cfg):
        if not is_ac_car(env_cfg.car):
            return orig(track, ref, qss, env_cfg)
        import numpy as np
        from rlsetup.driving.setups import get as get_setup
        from . import qss as ac_qss
        ggv_data = (np.asarray(qss.meta['ggv'], dtype=float), np.asarray(qss.meta['traction'], dtype=float), None)
        r = ac_qss.lap_time(get_setup(env_cfg.setup), track, ggv_data=ggv_data, car=env_cfg.car, ers=env_cfg.ers, drs=False, path=np.asarray(ref.path, dtype=float))
        return np.asarray(r['v_profile'], dtype=float), float(r['lap_time_s'])

    line_speed_profile.__doc__ = orig.__doc__
    line_speed_profile._ac_dispatch = True
    corners.line_speed_profile = line_speed_profile


def spec():
    """The registered CarSpec of this process (registers with the active config if needed; raises if the AC car cannot be hosted here)."""
    if _STATE['spec'] is None:
        register(strict=True)
    return _STATE['spec']


# --- ground-contact gate (O4) ------------------------------------------------------------------------------------------
_GATE_CACHE = {}


def ground_contact(setup, cfg=None, model=None):
    """Dynamic ride heights [m] (front, rear) after cfg.gate_hold_s at constant cfg.gate_speed_mps on a straight (the hold of scripts/bcn_setup_sweep.py),
    and whether the setup passes the gate: both heights >= cfg.gate_min_height_m. Returns {'front_m', 'rear_m', 'ok', 'speed_mps', 'min_m'}. Cached."""
    import numpy as np
    from ocd_lap.backend import OCDBackend, StartPose, Inputs
    from ocd_lap.manoeuvres import DT_CONTROL, STEPS, _speed_pedals
    cfg = active_config() if cfg is None else cfg
    model = load_car() if model is None else model
    key = (setup.digest(), cfg.digest(), model.sha256, cfg.gate_speed_mps, cfg.gate_hold_s, cfg.gate_min_height_m, cfg.brake_torque_total_Nm)
    if key not in _GATE_CACHE:
        overrides, _ = merged_overrides(setup, model, cfg)
        b = OCDBackend(powertrain='direct', max_drive_torque_Nm=8000., max_brake_torque_Nm=cfg.brake_torque_total_Nm, overrides=overrides, car=spec())
        v = cfg.gate_speed_mps
        st, integral = b.reset(shim_setup(setup), StartPose(0., 0., 0., v)), 0.
        for _ in range(int(cfg.gate_hold_s / DT_CONTROL)):
            err = v - st['vx']
            integral = float(np.clip(integral + err * DT_CONTROL, -5., 5.))
            st = b.step(Inputs(0., *_speed_pedals(err, integral)), STEPS)
        t = b.get_telemetry()
        f, r = float(t['ride_height_front_m']), float(t['ride_height_rear_m'])
        _GATE_CACHE[key] = {'front_m': f, 'rear_m': r, 'ok': bool(f >= cfg.gate_min_height_m and r >= cfg.gate_min_height_m),
                            'speed_mps': v, 'min_m': cfg.gate_min_height_m}
    return dict(_GATE_CACHE[key])


# --- backend -------------------------------------------------------------------------------------------------------------
_CLASSES = {}


def backend_class(turbo='ctrl_turbo0'):
    """The AcSetupBackend class for a turbo law: a subclass of the class accar.ocdlap_glue.build creates (cached per law). 'ctrl_turbo0' is not an accar
    law: Jad's backend is built with 'ac' (same boost lag) and the boost target of F1MODELL/ctrl_turbo0.ini (rlsetup.ac.turbo) is installed on the
    powertrain after every reset (a reset re-creates the powertrain)."""
    if turbo not in TURBO_LAWS:
        raise ValueError(f'turbo must be one of {TURBO_LAWS}, got {turbo!r}')
    if turbo not in _CLASSES:
        sources.ensure_accar()
        from accar.ocdlap_glue import build
        from ocd_lap import backend as bk
        model = load_car()
        jad_backend, _, _ = build(model.replica, turbo='ac' if turbo == 'ctrl_turbo0' else turbo, ers=False)
        Base = type(jad_backend)

        class AcSetupBackend(Base):
            """OCDBackend of the AC car taking `ACSetup`s (see the module docstring). One instance = one car; any number may live in a process."""
            ac_turbo = turbo

            def __init__(self, *, max_brake_torque_Nm=None, cfg=None, ers=False, extra_overrides=None):
                # extra_overrides: OCD keys applied after the setup's own (experiments only, e.g. scripts/ac_damper_study.py; empty = the translator alone)
                self.extra_overrides = dict(extra_overrides or {})
                self.ac_cfg = active_config() if cfg is None else cfg
                self.ac_model = load_car()
                self.ac_setup = None
                self.gate_result = None
                super().__init__(powertrain='engine', max_brake_torque_Nm=max_brake_torque_Nm, overrides=dict(self.ac_model.fixed_ocd),
                                 car=spec(), ers=bool(ers))

            def _resolve(self, setup):
                if setup is None:
                    setup = ACSetup()
                if not isinstance(setup, ACSetup):
                    raise TypeError(f'the AC backend takes an ACSetup, got {type(setup).__name__} (a stock ocd_lap Setup would silently run the replica '
                                    f'default; use rlsetup.ac.knobs.ACSetup)')
                return setup.snapped() if self.ac_cfg.snap else setup

            def reset(self, setup, start_pose):
                ac = self._resolve(setup)
                owned, warns = ac_overrides(ac, self.ac_model, self.ac_cfg)
                gate = None
                if self.ac_cfg.gate != 'off':
                    gate = ground_contact(ac, self.ac_cfg, self.ac_model)
                    if not gate['ok']:
                        msg = (f"ground contact at {gate['speed_mps']:g} m/s: front {1e3 * gate['front_m']:+.1f} mm, rear {1e3 * gate['rear_m']:+.1f} mm "
                               f"(minimum {1e3 * gate['min_m']:g} mm)")
                        if self.ac_cfg.gate == 'raise':
                            raise InfeasibleSetup(msg + f'; setup {ac.to_dict()}')
                        warns = warns + [msg]
                self.overrides = {**self.ac_model.fixed_ocd, **owned, **self.extra_overrides}
                saved = bk.Powertrain
                try:
                    state = super().reset(shim_setup(ac), start_pose)
                finally:
                    bk.Powertrain = saved               # Jad's reset installs the AC powertrain class for the whole process
                if turbo == 'ctrl_turbo0':
                    install_ctrl_turbo0(self.powertrain, self.ac_model.powertrain['turbo'])    # the reset re-created the powertrain
                self.warnings = warns
                self.ac_setup, self.gate_result = ac, gate
                return state

        _CLASSES[turbo] = AcSetupBackend
    return _CLASSES[turbo]


def make_ac_backend(*, max_brake_torque_Nm=None, ers=False, cfg=None, extra_overrides=None):
    """A new AcSetupBackend (registers the car first; raises AcUnavailable if this checkout cannot host it)."""
    cfg = active_config() if cfg is None else cfg
    if _STATE['spec'] is None:
        register(cfg, strict=True)
    return backend_class(cfg.turbo)(max_brake_torque_Nm=max_brake_torque_Nm, cfg=cfg, ers=ers, extra_overrides=extra_overrides)


# --- provenance and cache keys ---------------------------------------------------------------------------------------------
def cache_key_extra(cfg=None):
    """What every cache key of the AC car adds (spec §3 item 5): the replica and F1MODELL hashes, the accar identity, the hash of rlsetup/ac/*.py,
    and the physics-relevant config (brake torque, calibration constants, aero rule, gate)."""
    cfg = active_config() if cfg is None else cfg
    ident = sources.accar_identity(verify=False)
    return {'ac_replica_sha256': load_car().sha256, 'ac_f1modell_sha256': sources.f1modell_sha256(),
            'ac_accar_commit': ident['commit'] or ident['pinned_commit'], 'ac_accar_sources_sha256': ident['sources_sha256'],
            'ac_package_sha256': sources.package_sha256(), 'ac_config': cfg.physics_dict()}


def provenance(cfg=None):
    """JSON-ready provenance block of the AC car for run metadata: cache_key_extra + full config, accar identity, calibration status."""
    cfg = active_config() if cfg is None else cfg
    return {**cache_key_extra(cfg), 'ac_config_full': cfg.to_dict(), 'ac_accar': sources.accar_identity(verify=False),
            'ac_calibration_status': {k: list(v) for k, v in CALIBRATION_STATUS.items()}}
