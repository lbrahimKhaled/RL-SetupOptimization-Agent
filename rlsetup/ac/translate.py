"""AC setup -> OCD parameters: the pure translator of the 15 knobs (docs/specs/AC_CAR_knobs.md §2.1).

`ac_overrides(setup)` returns exactly the OCD keys the knobs own (`OWNED_KEYS`); the rest of the replica (`AcCarModel.fixed_ocd`) is
fixed. `AcSetupBackend` (car.py) sets `overrides = fixed_ocd + owned` before every reset; OCD applies `overrides` after its own setup
translation, so the AC values win and no placeholder of ocd_lap's translator leaks (test T4 enforces that against the installed ocd_lap).

Conversions (units in knobs.py), per knob:
  springs           K_w = kN/m * 1e3 (AC wheel rate = OCD wheel rate); packer gap = PACKER_RANGE - sprung corner load / (K_w + K_heave) (Jad's expression)
  heave springs     K_h = 2 x kN/m x 1e3 (AC applies the heave force to each hub, OCD half the axle force on each: accar.to_ocd's x2); the per-hub rate
                    (kN/m x 1e3, no x2) is the K_heave of the packer-gap expression, so a heave knob moves the packer gap of its axle too
  bars              c_ar = 2 k (AC's bar acts on each hub with k, OCD's with c/2 on the pair)
  rods              h = h_ref + rho (rod - rod_ref) 1e-4 m, static_ride_height = -h (OCD's sign); CoG height follows with ocd_lap's rule
  wings             AC angle = value + offset; the 21 aero keys come from the R4 fit (aero.py) at the setup's wings and static heights
  brake bias        no OCD key: the shim Setup carries it (OCDBackend.wheel_brake_torques)
  camber            radians(units / 10 + zero offset), item unit 0.1 deg, negative = top inward
  toe               radians(sign x units x deg_per_unit) per wheel, positive = toe-out in OCD (AcCarConfig: scale and rear sign are TODO parameters)
  dampers           not knobs (O2 revised): the replica's file values stay fixed; `damper_keys` maps one damper item to its OCD keys for experiments
                    (N s/m as in suspensions.ini; heave dampers x2) and tests
"""
from dataclasses import dataclass, field
from functools import lru_cache
import math

from .aero import COEFF_TERMS, get_model, ocd_lift_unclamped
from .data import AcCarConfig, load_replica, P
from .knobs import ACSetup

S = P + 'suspension.'
A = P + 'aerodynamics.'
WHEELS = ('front_left', 'front_right', 'rear_left', 'rear_right')
G = 9.81                      # as accar.to_ocd.G (the packer-gap expression is copied verbatim for bit identity with the replica)
AERO_KEYS = tuple(A + t for t in COEFF_TERMS) + (A + 'c_d',)


def damper_keys(name, value):
    """{OCD key: value} of the damper item `name` (a key of knobs.DAMPER_ITEMS) set to `value` [N s/m]. Corner dampers: the bump item also
    sets the plain damper coefficient (OCD's vehicle_damper_coefficient = bump slow, as the replica has it). Heave dampers: x2."""
    kind = ('fast_bump' if 'fast_bump' in name else 'fast_rebound' if 'fast_rebound' in name else 'bump' if 'bump' in name else 'rebound')
    axle = 'front' if name.endswith('front_Nspm') else 'rear'
    if name.startswith('heave_'):
        slot = {'bump': 'bump_slow', 'rebound': 'rebound_slow', 'fast_bump': 'bump_fast', 'fast_rebound': 'rebound_fast'}[kind]
        out = {S + f'heave.four_way_damper.{slot}_Nspm.{axle}': 2. * value}
        if kind == 'bump':
            out[S + f'heave.damper_coefficient_Nspm.{axle}'] = 2. * value
        return out
    slot = {'bump': 'bump_slow', 'rebound': 'rebound_slow', 'fast_bump': 'bump_fast', 'fast_rebound': 'rebound_fast'}[kind]
    out = {S + f'four_way_damper.{slot}_Nspm.{axle}': value}
    if kind == 'bump':
        out[S + f'vehicle_damper_coefficient_Nspm.{axle}'] = value
    return out


def _owned_keys():
    keys = set(AERO_KEYS)
    keys |= {A + 'static_ride_height_front_m', A + 'static_ride_height_rear_m', P + 'cog.height_m'}
    keys |= {S + f'vehicle_spring_stiffness_Npm.{a}' for a in ('front', 'rear')}
    keys |= {S + f'antirollbar_virtual_spring_stiffness_Npm.{a}' for a in ('front', 'rear')}
    keys |= {S + f'packer.gap_m.{a}' for a in ('front', 'rear')}
    keys |= {S + f'camber_out_rad.{w}' for w in WHEELS} | {S + f'toe_out_rad.{w}' for w in WHEELS}
    keys |= {S + f'heave.spring_stiffness_Npm.{a}' for a in ('front', 'rear')}
    return frozenset(keys)


OWNED_KEYS = _owned_keys()      # the OCD keys the 15 knobs own (40; test: ac_overrides produces exactly these)


@dataclass
class AcCarModel:
    """The replica of the AC car, split into the keys the knobs own and the ones that stay fixed, with the car constants of the translator."""
    replica: dict
    sha256: str
    fixed_ocd: dict = field(init=False)      # replica keys the knobs do not own (181: dampers and the two LSD locks among them)
    default_ocd: dict = field(init=False)    # the replica's own OCD dict (fixed + the default setup's owned values)
    constants: dict = field(init=False)      # replica['ac_knobs']
    geometry: object = field(init=False)     # ocd_lap CarGeometry of the replica
    masses: tuple = field(init=False)        # (front, rear) sprung mass per corner [kg]

    def __post_init__(self):
        from ocd_lap.translator import CarGeometry
        ocd = self.replica['ocd']
        self.default_ocd = dict(ocd)
        self.fixed_ocd = {k: v for k, v in ocd.items() if k not in OWNED_KEYS}
        if 'ac_knobs' not in self.replica:
            raise KeyError('replica has no ac_knobs section: rebuild it with scripts/ac_build_replica_v2.py')
        self.constants = self.replica['ac_knobs']
        self.geometry = CarGeometry.from_params(ocd)
        self.masses = self.geometry.corner_sprung_mass_kg

    @property
    def powertrain(self):
        return self.replica['powertrain']


@lru_cache(maxsize=None)
def _load_car(path):
    replica, sha = load_replica(path)
    return AcCarModel(replica, sha)


def load_car(path=None):
    """The AcCarModel of the replica file (default data/ac/replica_f1modell_v2.json), cached per path."""
    return _load_car(str(path) if path is not None else None)


def shim_setup(setup):
    """The private ocd_lap `Setup` that carries only what OCDBackend still reads from a setup: the brake bias (front share) and final drive 1.0.
    Everything else the translator writes from it is overwritten by `ac_overrides` / the fixed replica keys."""
    from ocd_lap.car_setup import Setup
    return Setup().replace(brake_bias_front=setup.brake_bias_front_pct / 100., final_drive_ratio=1.)


def ride_heights(setup, car, cfg):
    """(front, rear) static ride height [m] of the rod settings: h = h_ref + rho (rod - rod_ref) 1e-4."""
    k = car.constants
    h_f = k['ride_height_ref_m']['front'] + cfg.rod_to_height_front * (setup.rod_front_u - k['rod_ref_u']['front']) * 1e-4
    h_r = k['ride_height_ref_m']['rear'] + cfg.rod_to_height_rear * (setup.rod_rear_u - k['rod_ref_u']['rear']) * 1e-4
    return h_f, h_r


def toe_rad(setup, car, cfg):
    """(front, rear) toe per wheel [rad], positive = toe-out (OCD's convention): sign x units x deg_per_unit (AcCarConfig: TODO in-game parameters)."""
    return (math.radians(cfg.toe_sign_front * setup.toe_front_u * cfg.toe_deg_per_unit_front),
            math.radians(cfg.toe_sign_rear * setup.toe_rear_u * cfg.toe_deg_per_unit_rear))


def packer_gap(car, axle, k_corner_Npm, k_heave_Npm):
    """Packer gap [m] = PACKER_RANGE - static compression of the corner and heave spring in parallel (accar.to_ocd's expression, verbatim).
    `k_heave_Npm` is the heave spring per hub, AC's own number (SPRING_RATE_H? x 1e3), not the OCD key (x2)."""
    c = car.constants
    mass = car.replica['ocd'][P + 'mass_vehicle_kg']
    front_share = c['cg_location']
    sprung = (mass * (front_share if axle == 'front' else 1 - front_share)) / 2 - c['hub_mass_kg'][axle]
    static = sprung * G / (k_corner_Npm + k_heave_Npm)
    return max(0.0, c['packer_range_m'][axle] - static)


def aero_warnings(coefficients, h_f, h_r, cfg):
    """Warnings if the fitted polynomial's lift leaves OCD's [0, 5] clamp at the static heights or at the box floor (front 0 mm, rear h_r - 50 mm)."""
    out = []
    for where, rf, rr in (('static heights', h_f, h_r), ('lowest fit height', 0.0, max(h_r - cfg.aero_rear_box_below_m, 0.0))):
        lf, lr = ocd_lift_unclamped(coefficients, rf, rr)
        for axle, v in (('front', lf), ('rear', lr)):
            if not 0.0 <= v <= 5.0:
                out.append(f'{axle} lift coefficient {v:.2f} outside OCD clamp [0, 5] at the {where}')
    return out


_OV_CACHE = {}


def ac_overrides(setup, car=None, cfg=None):
    """(owned, warnings): the OCD parameters the 15 knobs own for `setup` (an ACSetup as given: snapping is the caller's decision), as a dict
    with exactly the keys `OWNED_KEYS`, and the translator warnings. Pure; cached by (setup, config, replica)."""
    car = load_car() if car is None else car
    cfg = AcCarConfig() if cfg is None else cfg
    key = (setup.digest(), cfg.digest(), car.sha256, get_model().sha256)
    if key not in _OV_CACHE:
        _OV_CACHE[key] = _ac_overrides(setup, car, cfg)
    owned, warnings = _OV_CACHE[key]
    return dict(owned), list(warnings)


def _ac_overrides(setup, car, cfg):
    k = car.constants
    out = {}
    kw = {'front': setup.spring_front_kNpm * 1e3, 'rear': setup.spring_rear_kNpm * 1e3}
    kh = {'front': setup.heave_spring_front_kNpm * 1e3, 'rear': setup.heave_spring_rear_kNpm * 1e3}       # per hub, AC's number
    for axle in ('front', 'rear'):
        out[S + f'vehicle_spring_stiffness_Npm.{axle}'] = kw[axle]
        out[S + f'heave.spring_stiffness_Npm.{axle}'] = 2 * kh[axle]
        out[S + f'packer.gap_m.{axle}'] = packer_gap(car, axle, kw[axle], kh[axle])
    out[S + 'antirollbar_virtual_spring_stiffness_Npm.front'] = 2 * setup.arb_front_Npm
    out[S + 'antirollbar_virtual_spring_stiffness_Npm.rear'] = 2 * setup.arb_rear_Npm
    # ride heights, static_ride_height = -h (OCD's sign), CoG height with ocd_lap's rule (aero_map.py) at AC's reference heights
    h_f, h_r = ride_heights(setup, car, cfg)
    out[A + 'static_ride_height_front_m'] = -h_f
    out[A + 'static_ride_height_rear_m'] = -h_r
    l, l_f = car.geometry.wheelbase_m, car.geometry.cog_to_front_axle_m
    ref = k['ride_height_ref_m']
    out[P + 'cog.height_m'] = car.default_ocd[P + 'cog.height_m'] + ((h_f - ref['front']) * (l - l_f) + (h_r - ref['rear']) * l_f) / l
    # aero: AC's wing model at the setup's angles and static heights, R4 fit
    fit = get_model().fit(setup.wing_front_deg + cfg.wing_angle_offset_deg, setup.wing_rear_deg + cfg.wing_angle_offset_deg, h_f, h_r, cfg)
    for t, v in fit['coefficients'].items():
        out[A + t] = v
    out[A + 'c_d'] = fit['c_d']
    for axle, cam in (('front', setup.camber_front_u), ('rear', setup.camber_rear_u)):
        for w in WHEELS:
            if w.startswith(axle):
                out[S + f'camber_out_rad.{w}'] = math.radians(cam / 10. + cfg.camber_zero_offset_deg)      # item unit 0.1 deg
    toe_f, toe_r = toe_rad(setup, car, cfg)
    for w in WHEELS:
        out[S + f'toe_out_rad.{w}'] = toe_f if w.startswith('front') else toe_r
    assert set(out) == OWNED_KEYS, sorted(set(out) ^ OWNED_KEYS)
    return out, aero_warnings(fit['coefficients'], h_f, h_r, cfg)


def merged_overrides(setup, car=None, cfg=None):
    """(overrides, warnings): `fixed_ocd` + `ac_overrides`, the dict to hand to OCDBackend(overrides=...) for this setup."""
    car = load_car() if car is None else car
    owned, warnings = ac_overrides(setup, car, cfg)
    return {**car.fixed_ocd, **owned}, warnings


def derived(setup, car=None, cfg=None, aero=True):
    """Physical quantities of `setup` for logs (units in the keys). Never acted on."""
    car = load_car() if car is None else car
    cfg = AcCarConfig() if cfg is None else cfg
    g = car.geometry
    kw = {'front': setup.spring_front_kNpm * 1e3, 'rear': setup.spring_rear_kNpm * 1e3}
    t = {'front': g.track_front_m, 'rear': g.track_rear_m}
    kh = {'front': setup.heave_spring_front_kNpm * 1e3, 'rear': setup.heave_spring_rear_kNpm * 1e3}
    kb = {'front': setup.arb_front_Npm * t['front'] ** 2, 'rear': setup.arb_rear_Npm * t['rear'] ** 2}      # bar roll rate k t^2
    kspring = {a: .5 * kw[a] * t[a] ** 2 for a in kw}
    k_phi = kb['front'] + kb['rear'] + kspring['front'] + kspring['rear']
    h_f, h_r = ride_heights(setup, car, cfg)
    tf, tr = toe_rad(setup, car, cfg)
    out = {'wheel_rate_Npm': kw, 'heave_rate_per_hub_Npm': kh, 'axle_heave_rate_Npm': {a: kw[a] + kh[a] for a in kw},      # heave motion: corner + heave per hub
           'ride_freq_hz': {a: math.sqrt(kw[a] / car.masses[i]) / (2 * math.pi) for i, a in enumerate(('front', 'rear'))},
           'bar_roll_rate_Nm_per_rad': kb, 'K_phi_Nm_per_rad': k_phi, 'chi_front_share': (kb['front'] + kspring['front']) / k_phi,
           'ride_height_m': {'front': h_f, 'rear': h_r}, 'rake_m': h_r - h_f,
           'camber_deg': {'front': setup.camber_front_u / 10., 'rear': setup.camber_rear_u / 10.},
           'toe_per_wheel_deg': {'front': math.degrees(tf), 'rear': math.degrees(tr)},
           'toe_total_deg': {'front': 2 * math.degrees(tf), 'rear': 2 * math.degrees(tr)},
           'brake_bias_front': setup.brake_bias_front_pct / 100.}
    if aero:
        ev = get_model().evaluate(cfg.aero_fit_kmh * 1.0, h_f, h_r, setup.wing_front_deg + cfg.wing_angle_offset_deg, setup.wing_rear_deg + cfg.wing_angle_offset_deg)
        cza = ev['front'] + ev['rear']
        out.update({'CzA_m2': cza, 'CxA_m2': ev['cxa'], 'aero_front_share': ev['front'] / cza})
    return out
