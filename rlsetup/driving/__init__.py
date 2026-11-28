"""Driving environment (D1): xi_ref-following SAC driver on OCD through ocd_first_lap."""
from rlsetup.ac import register as _register_ac

# The AC car ('ac_sf70h', docs/specs/AC_CAR_knobs.md) must be in ocd_lap.cars.CARS in every process that builds an env, demo driver or QSS profile
# (main, forkserver / spawn workers, eval): importing this package registers it. Soft: a checkout that cannot host it (no AC CarSpec fields, no
# replica file, no accar) is left alone and `make_backend` says why when an AC env is asked for.
_register_ac()
