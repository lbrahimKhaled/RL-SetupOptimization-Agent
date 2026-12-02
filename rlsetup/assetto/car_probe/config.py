"""Settings of the AC car probe: technical guards and test parameters, never vehicle parameters.

Units: seconds, metres, m/s, radians, N (km/h only where the name says so). Every number not yet justified by a measurement is PLACEHOLDER
(guards are sized by judgement, not by a measurement of this car). The vehicle numbers the probe measures end up in `AcCarConfig`
(rlsetup/ac/data.py), never here.
"""
from dataclasses import dataclass, asdict

TESTS = ('brake', 'power', 'setup')
DEFAULT_TESTS = ('brake', 'power')            # test 3 ('setup': camber / toe / rod / wing clicks) is run on request: --tests setup
SETUP_ITEMS = ('camber', 'toe', 'rod', 'wing')
CAR_NAME = 'ks_ferrari_sf70h'                  # the AC car the replica describes (static info CarName)
G = 9.80665                                    # m/s2


@dataclass(frozen=True)
class ProbeConfig:
    # --- transport ------------------------------------------------------------------------------------------------------------
    host: str = '127.0.0.1'
    port: int = 2345                           # ego telemetry/control UDP
    management_port: int = 2347                # management TCP (read-only inspection)
    handshake_s: float = 3.
    freshness_s: float = .5                    # PLACEHOLDER: no telemetry for this long -> abort and release (AC sends 25 Hz = 0.04 s)
    max_gap_s: float = .25                     # PLACEHOLDER: server-time gap between two samples that counts as lost telemetry
    max_batch: int = 64                        # packets drained per read (all are logged, one command per read)
    max_packets_per_block: int = 12000         # 8 min at 25 Hz
    # --- straight and run geometry ------------------------------------------------------------------------------------------
    straight_min_m: float = 600.               # PLACEHOLDER: shorter than this no useful brake/power run
    straight_kappa_max: float = 5e-4           # PLACEHOLDER: 1/m, radius >= 2 km counts as straight
    straight_smooth_m: float = 30.             # curvature smoothing window
    start_offset_m: float = 5.                 # the teleport puts the car this far into the straight
    end_margin_m: float = 60.                  # PLACEHOLDER: planned distance still left when the stop is complete
    emergency_margin_m: float = 25.            # PLACEHOLDER: full brake if closer than this to the straight's end and still fast
    # --- brake test ----------------------------------------------------------------------------------------------------------
    brake_start_kmh: float = 100.              # teleport speed
    brake_target_kmh: float = 300.             # full throttle until this speed (or until the straight runs out)
    brake_end_kmh: float = 100.                # full brake down to this speed
    brake_pedals: tuple = (1.0,)               # one run per pedal fraction; add 0.4 for a tyre-independent torque check
    brake_onset_frac: float = .5               # brakeStatus above this fraction of the commanded pedal marks the brake onset in the trace
    brake_settle_s: float = .3                 # PLACEHOLDER: seconds after the onset not used in the decel statistics (pedal ramp)
    stop_pedal: float = .5                     # brake to a stop after the measured phase
    plan_decel_mps2: float = 11.               # PLACEHOLDER: conservative full-brake deceleration for the 'must brake by' distance (the x1 reading gives >= 14)
    plan_stop_decel_mps2: float = 5.           # PLACEHOLDER: conservative deceleration of the final stop at stop_pedal
    # --- power test ----------------------------------------------------------------------------------------------------------
    power_start_kmh: float = 100.
    power_target_kmh: float = 300.
    run_stop_pedal: float = 1.                 # kinds power and wing: pedal of the stop after the measured phase
    # --- wing runs (setup test) ---------------------------------------------------------------------------------------------
    wing_kmh: float = 250.                     # constant-speed hold; AC's own wing fade starts at 250 km/h
    wing_start_kmh: float = 200.
    wing_hold_s: float = 5.
    wing_speed_tol_mps: float = 3.
    wing_accel_tol_mps2: float = .5            # a sample belongs to the steady window if |a| is below this
    hold_kp: float = .02                       # PLACEHOLDER: pedal per m/s; turbo lag is ~2 s, so the loop is slow on purpose
    hold_ki: float = .01                       # pedal per m (integral of the speed error)
    hold_pedal0: float = .85                   # PLACEHOLDER: first guess of the cruise pedal at wing_kmh
    # --- teleport and warm-up (same idea as driving._teleport_start) -----------------------------------------------------------
    teleport_timeout_s: float = 3.
    teleport_clearance_m: float = .3           # PLACEHOLDER: dropped this far above a height taken from the car's current position (later runs use the height measured on the straight)
    height_max_gap_m: float = 400.             # the car's current height is trusted only this close (along the track) to the start of the straight
    warmup_min_s: float = 1.
    warmup_max_s: float = 3.
    gear_stable_s: float = .4
    warmup_speed_tol: float = .15              # fraction of the start speed
    warm_kp: float = .4                        # SettleDriver's speed PI (pedal per m/s, per m)
    warm_ki: float = .2
    warm_brake_cap: float = .3
    # --- steering on the straight (pure pursuit, as SettleDriver) --------------------------------------------------------------
    rear_axle_m: float = 1.632                 # CG to rear axle (replica car_spec.rear_axle_m)
    wheelbase_m: float = 3.58
    lookahead_m: float = 3.
    lookahead_s: float = .35
    steer_lock_rad: float = .3
    steer_ay_cap_mps2: float = 6.              # PLACEHOLDER: lateral acceleration that caps the steering request at speed (keeps a weave small)
    # --- abort guards --------------------------------------------------------------------------------------------------------
    max_offset_m: float = 4.                   # lateral distance from the centre line
    max_heading_err_rad: float = .2
    max_speed_mps: float = 100.                # 360 km/h
    max_run_s: float = 60.
    min_accel_speed_mps: float = 8.            # slower than this after warm-up = stalled
    safe_stop_s: float = 25.                   # bound of the braking loop after an abort
    safe_stop_pedal: float = .6
    # --- stationary measurement ----------------------------------------------------------------------------------------------
    static_samples: int = 50                   # 2 s at 25 Hz
    static_max_s: float = 15.
    static_speed_mps: float = .05              # PLACEHOLDER: "standing" = horizontal speed below this (the telemetry noise of a car at rest in AC is not measured)
    static_settle_s: float = 1.
    static_attempts: int = 3                   # a stationary block is repeated (the user is asked) up to this many times per setup file
    # --- setup variations (item units of setup.ini; snapped to the grid and clipped to the item range; PLACEHOLDER sizes) ---------
    camber_deltas: tuple = (-10., 10.)         # 0.1 deg units around the default; front and rear change together, opposite ways
    toe_front_values: tuple = (0., 100.)       # item range 0..100; paired with toe_rear_values (same length, ascending front, descending rear)
    toe_rear_values: tuple = (-100., 100.)     # item range -120..120
    rod_front_deltas: tuple = (-100., 100.)    # 0.1 mm units: +-10 mm
    rod_rear_deltas: tuple = (-150., 150.)
    wing_front_values: tuple = (24., 30.)      # the default (14) is the baseline run; 24 = peak of the front-wing CL table, 30 = its plateau (data.py: wing_angle_offset_deg)
    # --- fit thresholds (no effect on the measurements) ----------------------------------------------------------------------------
    discriminate_g: float = .05                # best and second best brake-torque candidates must differ by this rms decel [g] to count as separated
    abs_lock_kappa: float = .2                 # PLACEHOLDER: a front wheel never beyond this slip ratio in a full brake means ABS is suspected
    min_change: float = .5e-3                  # a quantity that moves less than this (m or rad) between two setups did not change

    def to_dict(self):
        return asdict(self)
