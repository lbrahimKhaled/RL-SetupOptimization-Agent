"""The Assetto Corsa SF70H as a car of the driving env, and its 15 setup knobs on AC's own axes (docs/specs/AC_CAR_knobs.md).

Modules (this package never imports `rlsetup.critic`; AC code only):
    sources    where accar (Jad's package, pinned commit b51f7b4) and the F1MODELL data live, and how they are verified
    data       AcCarConfig (parameters + calibration constants, with status), the replica file
    knobs      ACSetup: the 15 knobs in AC units, normalised vector, AC-grid snapping, UI export
    setup_file read_setup_ini: a setup file saved by the game -> ACSetup (strict on the 15 knobs)
    aero       AC's wing model fitted to OCD's lift polynomial with rule R4
    translate  ac_overrides: AC setup -> the OCD keys the knobs own (pure); the shim Setup
    car        registry ('ac_sf70h' in ocd_lap.cars), AcSetupBackend, ground-contact gate, provenance
    qss        QSS g-g-v and lap time on the AC car (engine limit from accar)
    env        EnvConfig preset for the AC car

`register()` is called when `rlsetup.driving` is imported (soft: a checkout that cannot host the AC car is left alone). The ocd_lap that
hosts the AC car is `ocd_first_lap-f1` or `-ac` (CarSpec has steer_max_rad, brake_torque_Nm, setup_cls); the venv's default checkout lacks them.
Import cost of this module: nothing heavy (no accar, no ocd_lap until used).
"""
AC_CARS = frozenset({'ac_sf70h'})
CAR_NAME = 'ac_sf70h'
SETUP_NAME = 'ac_default'


def is_ac_car(car):
    """True for the name of an AC car (the CarSpec of the AC car has `setup_cls` ACSetup; names are enough here)."""
    return isinstance(car, str) and car in AC_CARS


def register(cfg=None, *, strict=False):
    """See car.register: put the CarSpec 'ac_sf70h' into ocd_lap.cars.CARS (soft failure unless strict)."""
    from .car import register as _register
    return _register(cfg, strict=strict)


def available():
    """True if the AC car can be hosted in this process (ocd_lap with the AC CarSpec fields, replica file, accar at the pinned commit)."""
    return register() is not None
