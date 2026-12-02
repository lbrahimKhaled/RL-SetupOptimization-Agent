"""Named car setups for the driving env (`EnvConfig.setup`).

  p0      `Setup()`: ocd_lap's knob defaults (the AV-21 car shipped with OCD, converted to knob
          units). Every run before p1_TUM used it.
  p1_TUM  p0 with the knobs that TUM's laptime-simulation fixes in its model (laptimesim/src/
          car.py @ afa0aa7, F1_Shanghai.ini) set to TUM's values. TUM's car has no setup; these
          are the assumptions its point mass makes:
            roll_stiffness_front_share 0.4533  TUM splits lateral load transfer by static axle
                                               load, lr / (lf + lr) = 1.632 / 3.6
            aero_front_share           0.4508  TUM's constant CzA 2.20 front / 2.68 rear
            brake_bias_front           0.49    TUM brakes every wheel at its limit; median
                                               front share of the tyre potential over the
                                               braking points of TUM's `none` lap
                                               (comparison/tum/tum_none.csv, ax < -5 m/s^2)
            lsd_lock_drive             1.0     TUM sums both rear wheels' potential when
                                               accelerating ("a limited slip differential
                                               overcomes this problem", car.calc_f_x_pot)
          Unchanged from p0: springs, dampers, heave, packers, total roll stiffness, ride
          heights, aero level, final drive, camber / toe (TUM has none of these). Pair it with
          EnvConfig.max_brake_torque_Nm = 15 kN m (preset p1_TUM): TUM's tyres take up to
          13.7 kN m total at 79 m/s, and the front axle needs about 14.5 kN m at bias 0.49.
  bcn_best  QSS-best setup for Barcelona (Catalunya), sf70h_tum, ERS/DRS off, 15 kN m brakes
          (preset bcn). scripts/bcn_setup_sweep.py, 39 QSS evaluations, docs/results/bcn/
          SETUP_SELECTION.md. QSS lap on the safe line [s] (12 / 15 kN m): p0 89.233 / 89.031,
          p1_TUM 87.899 / 87.884; one knob at a time around p1_TUM @ 15 kN m, then greedy
          combination: + aero_level 1.0 -> 85.171, + aero_front_share 0.5384 -> 83.310,
          + brake_bias_front 0.55 -> 82.888 (bcn_best; 83.081 at 12 kN m). Not taken:
          roll_stiffness_front_share 0.35 (bound, -0.023 s), lower ride height / rake (the car is
          already below the ground at top speed, no floor contact in OCD). Flags: aero_level at
          its upper bound; understeer gradient -0.02 / -0.19 deg/g at 75 / 90 m/s (p1_TUM +0.12 /
          +0.44), i.e. mildly oversteer at top speed; front ride height at v_max -6.2 cm (p1_TUM -2.8).
  p1_TUM_f1  car 'sf70h_f1' only (ocd_first_lap branch sf70h-f1; preset f1_sha): p1_TUM's knob changes
          on the car's own setup class SF70HF1Setup (`for_car`: heave 12.95 / 5.85 Hz on), brake bias
          kept at the car's 0.58 (not p1_TUM's 0.49: 0.49 was TUM's tyre-potential split for
          sf70h_tum; 0.58 is the car's sourced default and the setup of the sf70h_f1 QSS reference,
          102.40 s, docs/reports/SF70H_F1_UPGRADE.md §3), plus heave_damping_ratio 0.3 (PLACEHOLDER,
          no F1 source: the diagnostic value that cuts the car's 4.5 Hz porpoising ~10x; QSS 102.53 s).
          Built on demand (CAR_SETUPS): SF70HF1Setup does not exist on other ocd_first_lap checkouts.
  sha_f1_best  car 'sf70h_f1' only: QSS-best setup for Shanghai, 15 kN m, ERS/DRS off
          (scripts/sha_line_setup.py sweep, 40 g-g-v measurements, docs/results/shanghai_line_setup/
          NOTES.md): p1_TUM_f1 + aero_front_share 0.5384, roll_stiffness_front_share 0.40,
          roll_stiffness_Nm_per_rad 4.0e5. QSS lap [s]: IQP w2.6 line 95.507 -> 93.304, IQP w3.5
          line 96.010 -> 93.825, safe line (Track.path) 102.532 -> 100.162. All g-g-v rows valid
          (15-90 m/s); front ride height in a 90 m/s hold +0.43 cm (p1_TUM_f1 +1.0 cm). Flags: limit
          oversteer in the ramp steer (spin at the end of the ramp), understeer gradient ~0 at
          60-90 m/s (-0.08 deg/g at 90; p1_TUM_f1 +1.6 to +2.2); the aero gain rests on the
          PLACEHOLDER aero map. Not taken: heave_freq_front_hz 10 (-0.06 s, only by lowering the
          front to +0.09 cm at 90 m/s), aero_level 0.7 / 0.75 (-0.6 / -0.9 s, front below the
          ground at 90 m/s with this aero balance), aero_level >= 0.9 (90 m/s settle collapses),
          lower ride height / rake (SENSIBLE rule of scripts/bcn_setup_sweep.py).
  bcn_f1_best  car 'sf70h_f1' only: QSS-best setup for Barcelona (Catalunya), 15 kN m, ERS/DRS off, chosen
          by Ibrahim on 17 Nov 2026 (`scripts/sha_line_setup.py sweep --track Catalunya --line iqp_w3`, 40
          g-g-v measurements, docs/results/bcn_line_setup/sweep.json): sha_f1_best + heave_freq_front_hz 10.
          QSS lap [s]: IQP w3.0 line 82.409 (p1_TUM_f1) -> 80.111, IQP w3.5 80.449, safe line 84.742. All
          g-g-v rows valid; front ride height in a 90 m/s hold +0.1 cm. Flags as sha_f1_best (ramp-steer
          spin, PLACEHOLDER aero map). Not taken: aero_level 0.7 / 0.75 (-1.0 / -1.3 s, front below the ground
          at 90 m/s), lower ride height / rake (SENSIBLE rule).
  bcn_f1_best_ac  car 'ac_sf70h' only: the AC version of bcn_f1_best as saved by the game (data/ac/setups/bcn_f1_best_ac.ini, committed 2e3d855), read by
          rlsetup.ac.setup_file.read_setup_ini (strict on the 15 knobs: inside setup.ini MIN..MAX, on the grid, left = right; the other sections are
          reported, not raised on). Differs from ac_default in 7 knobs: ARB front 48000 (64000) N/m, rear 23000 (15000), wing front 17 (14), rear 13 (16),
          brake bias 58 (54) %, toe front 31 (50), rear 8 (6). Ground gate (85 m/s hold) passes. QSS lap [s] (AC QSS, 7.8 kN m): IQP w3.0 line 82.861,
          Track.path 87.514 (docs/specs/AC_DRIVER_4b.md §1).
"""
from ocd_lap.car_setup import Setup

SETUPS = {
    'p0': Setup(),
    'p1_TUM': Setup().replace(roll_stiffness_front_share=.4533, aero_front_share=.4508,
                              brake_bias_front=.49, lsd_lock_drive=1.),
    'bcn_best': Setup().replace(roll_stiffness_front_share=.4533, aero_front_share=.5384,
                                brake_bias_front=.55, lsd_lock_drive=1., aero_level=1.),
}


AC_SETUP = 'ac_default'   # car 'ac_sf70h' only: ACSetup() = the AC SF70H's default setup (docs/specs/AC_CAR_knobs.md)
# car 'ac_sf70h' only: named setups that are files saved by the game, repo-relative (resolved against REPO_ROOT, not the cwd: spawn workers).
FILE_SETUPS = {'bcn_f1_best_ac': 'data/ac/setups/bcn_f1_best_ac.ini'}
HEAVE_DAMPING_F1 = .3   # PLACEHOLDER heave_damping_ratio of p1_TUM_f1 (no F1 source; SF70H_F1_UPGRADE.md §3)
# Named setups on a car's own Setup class: (named setup, car, knobs kept at the car's default, changes).
CAR_SETUPS = {
    'p1_TUM_f1': ('p1_TUM', 'sf70h_f1', ('brake_bias_front',), {'heave_damping_ratio': HEAVE_DAMPING_F1}),
    'sha_f1_best': ('p1_TUM', 'sf70h_f1', ('brake_bias_front',),
                    {'heave_damping_ratio': HEAVE_DAMPING_F1, 'aero_front_share': .5384,
                     'roll_stiffness_front_share': .40, 'roll_stiffness_Nm_per_rad': 4.0e5}),
    'bcn_f1_best': ('p1_TUM', 'sf70h_f1', ('brake_bias_front',),
                    {'heave_damping_ratio': HEAVE_DAMPING_F1, 'aero_front_share': .5384,
                     'roll_stiffness_front_share': .40, 'roll_stiffness_Nm_per_rad': 4.0e5,
                     'heave_freq_front_hz': 10.}),
}


def get(name):
    """The Setup called `name` (a key of SETUPS or CAR_SETUPS; the latter need their car in
    ocd_lap.cars, else ValueError; FILE_SETUPS and AC_SETUP give an rlsetup.ac ACSetup)."""
    if name in FILE_SETUPS:                 # saved by the game: read and checked once per process (rlsetup.ac.setup_file)
        from ..ac.setup_file import read_setup_ini
        return read_setup_ini(FILE_SETUPS[name])
    if name in CAR_SETUPS:
        base, car, keep, changes = CAR_SETUPS[name]
        return for_car(base, car, keep).replace(**changes)
    if name == AC_SETUP:                    # the AC car's own default setup (rlsetup.ac.knobs.ACSetup); not a stock ocd_lap Setup
        from ..ac.knobs import ACSetup
        return ACSetup()
    if name not in SETUPS:
        raise KeyError(f'unknown setup {name!r} (known: {sorted(SETUPS) + sorted(CAR_SETUPS) + sorted(FILE_SETUPS) + [AC_SETUP]})')
    return SETUPS[name]


def file_setup_provenance(name):
    """SetupFileReport.provenance() (file path, sha256, setup digest, non-knob problems) of a FILE_SETUPS name; None for every other name."""
    if name not in FILE_SETUPS:
        return None
    from ..ac.setup_file import read_setup_report
    return read_setup_report(FILE_SETUPS[name]).provenance()


def for_car(name, car, keep=()):
    """Named setup `name` moved onto a car that has its own knob defaults (ocd_lap CarSpec
    `setup_cls`, e.g. 'sf70h_f1' on ocd_first_lap branch sf70h-f1: heave on, brake bias 0.58).
    Start from the car's default setup and apply the knobs where `name` differs from `Setup()`,
    except those in `keep`, where the car's own default stays. `car` is a cars.CARS name or an
    object with a `setup_cls` attribute. For cars without their own class (av21, sf70h_tum, and
    every car on the main ocd_first_lap checkout) this returns get(name) itself."""
    from ocd_lap import cars
    spec = cars.get(car) if isinstance(car, str) else car
    cls = getattr(spec, 'setup_cls', None)
    if cls is None:
        return get(name)
    named, p0 = get(name).to_dict(), Setup().to_dict()
    return cls().replace(**{k: v for k, v in named.items() if v != p0[k] and k not in keep})
