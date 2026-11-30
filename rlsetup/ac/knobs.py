"""The 15 setup knobs of the AC SF70H, on the axes and grids of Assetto Corsa's `setup.ini` (docs/specs/AC_CAR_knobs.md §2.2, §2.3).

`ACSetup` stores AC UI values in AC item units (N/mm, N/m, 0.1 mm rod units, 0.1 deg camber units, degrees of wing, % brake bias, 0.01 mm toe units,
N s/m), so a chosen setup can be typed into the game (docs/research/AC_setup_units.md). The knob box (what the [-1, 1] vector spans) is `setup.ini`
MIN/MAX, narrowed only where the spec says so (rear ARB top, camber above 0 deg). The vector is linear in AC units, except the two springs, which are
linear in ride frequency Hz = sqrt(K / m_corner) / 2 pi (the thesis unit; K_w = m (2 pi f)^2).

Slot order of the sf70h_f1 knob list is kept (A3 code indexes by slot); slots 2-3 and 5-7 are on AC's own axes (O1) and slots 13-14 are the heave
springs front / rear, SPRING_RATE_HF / SPRING_RATE_HR of `setup.ini` (O2 revised, 28 Nov: they replace the two LSD locks; the dampers measured <= 0.004 s of
lap time and went back to fixed car data; SF70H has no differential item, its lock is ctrl_single_lock.ini). The heave knobs are linear in N/mm (the AC unit
and slider grid; the corner springs are linear in Hz).

Snapping (O3): `snapped()` rounds every knob onto its slider grid MIN + k STEP, computed in AC units so grid values are exact floats. The CAMBER item
counts in 0.1 deg (MIN / MAX in the ini are degrees, divided by the label multiplier 0.1; STEP 1 = 0.1 deg): 47 front / 26 rear levels, 37 / 26 in the
narrowed box. Saved setups store the spinner INDEX from MIN for `SHOW_CLICKS=2` items (springs incl. heave, ARBs, toe) and the item value for
`SHOW_CLICKS=0` items (rods, wings, camber in 0.1 deg, bias): `saved_values()`.

Sign conventions: camber negative = top inward; toe positive = toe-out in OCD (the AC sign of the rear toe item is a TODO parameter, AcCarConfig);
brake bias = front share of the brake torque.
"""
from dataclasses import dataclass, fields, replace, asdict
from typing import ClassVar
import hashlib
import json
import math
import numpy as np

from .data import corner_sprung_mass_kg


@dataclass(frozen=True)
class ACKnob:
    name: str            # knob name (slot semantics); the field of ACSetup is `field`
    field: str           # ACSetup attribute, in AC UI units
    unit: str            # unit of `field` (AC UI unit)
    knob_unit: str       # unit of the knob as the thesis names it (Hz, m, deg, ...)
    item: str            # setup.ini item(s); left = right
    ac_min: float        # setup.ini MIN
    ac_max: float        # setup.ini MAX
    step: float          # setup.ini STEP (None: no usable grid)
    low: float           # knob box [low, high] in AC units (inside ac_min..ac_max, or narrower where noted)
    high: float
    default: float       # AC default in AC units
    kind: str = 'linear'     # 'linear' or 'freq' (spring: normalised in Hz)
    axle: str = ''
    note: str = ''
    label: float = 1.0       # setup.ini MIN / MAX are in item units x label (camber: degrees, item unit 0.1 deg -> 0.1)
    show_clicks: int = 0     # setup.ini SHOW_CLICKS: 2 = saved VALUE is the index from MIN in STEP, 0 = the value in item units

    @property
    def sections(self):
        """setup.ini sections of the item (left = right): 'SPRING_RATE_LF/RF' -> ('SPRING_RATE_LF', 'SPRING_RATE_RF'), 'WING_1/WING_2', 'WING_3'."""
        parts = self.item.split('/')
        if len(parts) == 1:
            return (parts[0],)
        return (parts[0], parts[1] if '_' in parts[1] else parts[0].rsplit('_', 1)[0] + '_' + parts[1])

    @property
    def snaps(self):
        return self.step is not None


# --- the damper items of setup.ini (per axle, left = right): the candidates of the O2 study (scripts/ac_damper_study.py) --------------------
# name -> (item, MIN, MAX, STEP, file default). Heave dampers are per axle already. Units N s/m (default inside the range).
# The dampers are NOT knobs (O2 revised, 28 Nov: <= 0.004 s of lap time over the whole range, docs/results/ac_dampers/): the replica keeps the file values.
# This table stays as the data of the study, the extra-override experiments and the tests of setup.ini consistency.
DAMPER_ITEMS = {
    'damp_bump_front_Nspm':          ('DAMP_BUMP_LF/RF',          1000., 5560., 190., 3500.),
    'damp_fast_bump_front_Nspm':     ('DAMP_FAST_BUMP_LF/RF',      500., 3380., 120., 1100.),
    'damp_rebound_front_Nspm':       ('DAMP_REBOUND_LF/RF',       1000., 5560., 190., 3850.),
    'damp_fast_rebound_front_Nspm':  ('DAMP_FAST_REBOUND_LF/RF',   500., 3380., 120., 1460.),
    'damp_bump_rear_Nspm':           ('DAMP_BUMP_LR/RR',          1000., 5560., 190., 4990.),
    'damp_fast_bump_rear_Nspm':      ('DAMP_FAST_BUMP_LR/RR',      500., 3380., 120., 1460.),
    'damp_rebound_rear_Nspm':        ('DAMP_REBOUND_LR/RR',       2000., 6560., 190., 5560.),
    'damp_fast_rebound_rear_Nspm':   ('DAMP_FAST_REBOUND_LR/RR',   500., 3380., 120., 2060.),
    'heave_damp_bump_front_Nspm':         ('DAMP_BUMP_HF',        2000., 6560., 190., 4090.),
    'heave_damp_fast_bump_front_Nspm':    ('DAMP_FAST_BUMP_HF',    500., 3380., 120., 1700.),
    'heave_damp_rebound_front_Nspm':      ('DAMP_REBOUND_HF',     2000., 6560., 190., 5560.),
    'heave_damp_fast_rebound_front_Nspm': ('DAMP_FAST_REBOUND_HF', 500., 3380., 120., 2660.),
    'heave_damp_bump_rear_Nspm':          ('DAMP_BUMP_HR',        2000., 6560., 190., 5560.),
    'heave_damp_fast_bump_rear_Nspm':     ('DAMP_FAST_BUMP_HR',    500., 3380., 120., 1580.),
    'heave_damp_rebound_rear_Nspm':       ('DAMP_REBOUND_HR',     2000., 6560., 190., 6420.),
    'heave_damp_fast_rebound_rear_Nspm':  ('DAMP_FAST_REBOUND_HR', 500., 3380., 120., 2540.),
}


KNOBS = (
    ACKnob('ride_freq_front_hz', 'spring_front_kNpm', 'N/mm', 'Hz', 'SPRING_RATE_LF/RF', 40., 80., 10., 40., 80., 40., 'freq', 'front',
           'item unit N/mm = kN/m (x1000 -> N/m); AC wheel rate = OCD wheel rate (no motion ratio); the knob is linear in Hz', show_clicks=2),
    ACKnob('ride_freq_rear_hz', 'spring_rear_kNpm', 'N/mm', 'Hz', 'SPRING_RATE_LR/RR', 15., 50., 5., 15., 50., 30., 'freq', 'rear', '', show_clicks=2),
    ACKnob('arb_front_Npm', 'arb_front_Npm', 'N/m', 'N/m', 'ARB_FRONT', 30000., 100000., 2000., 30000., 100000., 64000., 'linear', 'front',
           'O1: replaces roll_stiffness_Nm_per_rad; K_phi and chi are derived', show_clicks=2),
    ACKnob('arb_rear_Npm', 'arb_rear_Npm', 'N/m', 'N/m', 'ARB_REAR', 5000., 30000., 2000., 5000., 29000., 15000., 'linear', 'rear',
           'O1: replaces roll_stiffness_front_share; the box ends at the last grid point (29000)', show_clicks=2),
    ACKnob('ride_height_front_m', 'rod_front_u', '0.1 mm', 'm', 'ROD_LENGTH_LF/RF', 100., 500., 10., 100., 500., 250., 'linear', 'front',
           'ride height = 0.0592 + rho (rod - 250) 1e-4 m; rho = AcCarConfig.rod_to_height_front = 1.0 at the hub (code-backed, rustyAC)'),
    ACKnob('ride_height_rear_m', 'rod_rear_u', '0.1 mm', 'm', 'ROD_LENGTH_LR/RR', -300., 400., 50., -300., 400., 0., 'linear', 'rear',
           'O1: replaces rake_m; ride height = 0.077 + rho rod 1e-4 m; rake is derived'),
    ACKnob('front_wing_deg', 'wing_front_deg', 'deg', 'deg', 'WING_1/WING_2', 0., 30., 1., 0., 30., 14., 'linear', 'front',
           'O1: replaces aero_level; both front wings tied'),
    ACKnob('rear_wing_deg', 'wing_rear_deg', 'deg', 'deg', 'WING_3', 0., 30., 1., 0., 30., 16., 'linear', 'rear',
           'O1: replaces aero_front_share'),
    ACKnob('brake_bias_front', 'brake_bias_front_pct', '%', '-', 'FRONT_BIAS', 52., 68., 1., 52., 68., 54., 'linear', 'front',
           'knob unit = fraction (value / 100)'),
    ACKnob('camber_front_deg', 'camber_front_u', '0.1 deg', 'deg', 'CAMBER_LF/RF', -36., 10., 1., -36., 0., 0., 'linear', 'front',
           'item in 0.1 deg (ini MIN/MAX -3.6..1 deg, label 0.1; STEP 1 = 0.1 deg): 47 levels, 37 in the box (cut at 0 deg: no racing use); '
           'default 0 = replica placeholder, the likely AC default is CAMBER_LIKELY_AC_DEFAULT_U (TODO in game)', label=0.1),
    ACKnob('camber_rear_deg', 'camber_rear_u', '0.1 deg', 'deg', 'CAMBER_LR/RR', -25., 0., 1., -25., 0., 0., 'linear', 'rear',
           'item in 0.1 deg: 26 levels; default 0 = replica placeholder (likely AC default -1.9 deg)', label=0.1),
    ACKnob('toe_front_deg', 'toe_front_u', '0.01 mm', 'deg', 'TOE_OUT_LF/RF', 0., 100., 1., 0., 100., 50., 'linear', 'front',
           'unit 1e-5 m of steering-rod shift (code-backed); angle per unit = AcCarConfig.toe_deg_per_unit_front (TODO in game); toe-in is not reachable',
           show_clicks=2),
    ACKnob('toe_rear_deg', 'toe_rear_u', '0.01 mm', 'deg', 'TOE_OUT_LR/RR', -120., 120., 1., -120., 120., 6., 'linear', 'rear',
           'angle per unit and SIGN = AcCarConfig.toe_deg_per_unit_rear / toe_sign_rear (a positive AC value is probably toe-IN on this car; TODO in game)',
           show_clicks=2),
    ACKnob('heave_spring_front_kNpm', 'heave_spring_front_kNpm', 'N/mm', 'N/mm', 'SPRING_RATE_HF', 80., 180., 10., 80., 180., 120., 'linear', 'front',
           'O2 revised: heave spring per hub, item unit N/mm = kN/m; OCD key = 2 x (x1000) (AC applies the heave force to each hub, OCD half the axle force on each, '
           'accar.to_ocd); also enters the packer gap (corner and heave spring in parallel); linear in N/mm, not in Hz', show_clicks=2),
    ACKnob('heave_spring_rear_kNpm', 'heave_spring_rear_kNpm', 'N/mm', 'N/mm', 'SPRING_RATE_HR', 70., 150., 10., 70., 150., 120., 'linear', 'rear',
           'O2 revised: as the front heave spring (setup.ini range 70-150)', show_clicks=2),
)
# The likely AC defaults of the camber item (STATIC_CAMBER -3.0 / -2.0 deg in suspensions.ini, shown as -2.9 / -1.9 deg after the setup screen's round trip,
# docs/research/AC_setup_units.md §2.4, READING). TODO in game: displayed default. ACSetup() keeps the replica's placeholder 0 until then (the box top).
CAMBER_LIKELY_AC_DEFAULT_U = (-29., -19.)
KNOB = {k.name: k for k in KNOBS}
KNOB_BY_FIELD = {k.field: k for k in KNOBS}
KNOB_ORDER = tuple(k.name for k in KNOBS)
N_KNOBS = len(KNOBS)
assert N_KNOBS == 15


@dataclass(frozen=True)
class ACSetup:
    """The 15 knobs in AC UI units (field comments: setup.ini item, unit). Left = right. Defaults = the AC car's own setup."""
    spring_front_kNpm: float = KNOBS[0].default          # SPRING_RATE_LF/RF [kN/m]
    spring_rear_kNpm: float = KNOBS[1].default           # SPRING_RATE_LR/RR [kN/m]
    arb_front_Npm: float = KNOBS[2].default              # ARB_FRONT [N/m]
    arb_rear_Npm: float = KNOBS[3].default               # ARB_REAR [N/m]
    rod_front_u: float = KNOBS[4].default                # ROD_LENGTH_LF/RF [0.1 mm]
    rod_rear_u: float = KNOBS[5].default                 # ROD_LENGTH_LR/RR [0.1 mm]
    wing_front_deg: float = KNOBS[6].default             # WING_1 = WING_2 [deg]
    wing_rear_deg: float = KNOBS[7].default              # WING_3 [deg]
    brake_bias_front_pct: float = KNOBS[8].default       # FRONT_BIAS [%]
    camber_front_u: float = KNOBS[9].default             # CAMBER_LF/RF [0.1 deg], negative = top inward
    camber_rear_u: float = KNOBS[10].default             # CAMBER_LR/RR [0.1 deg]
    toe_front_u: float = KNOBS[11].default               # TOE_OUT_LF/RF [0.01 mm], positive = toe-out
    toe_rear_u: float = KNOBS[12].default                # TOE_OUT_LR/RR [0.01 mm]
    heave_spring_front_kNpm: float = KNOBS[13].default   # SPRING_RATE_HF [kN/m], per hub
    heave_spring_rear_kNpm: float = KNOBS[14].default    # SPRING_RATE_HR [kN/m], per hub

    KNOBS: ClassVar[tuple] = KNOBS

    def __post_init__(self):
        for k in KNOBS:
            v = getattr(self, k.field)
            if not isinstance(v, float):
                object.__setattr__(self, k.field, float(v))
                v = float(v)
            if not math.isfinite(v) or not k.low <= v <= k.high:
                raise ValueError(f'{k.field}={v} outside the knob box [{k.low}, {k.high}] ({k.item})')

    # --- normalised vector ------------------------------------------------------------------------------------------
    @staticmethod
    def _norm_space(k, v, masses):
        """AC value -> the axis the [-1, 1] mapping is linear in (Hz for springs, else AC units)."""
        if k.kind == 'freq':
            m = masses[0 if k.axle == 'front' else 1]
            return math.sqrt(v * 1e3 / m) / (2. * math.pi)
        return v

    @staticmethod
    def _from_norm_space(k, x, masses):
        if k.kind == 'freq':
            m = masses[0 if k.axle == 'front' else 1]
            return m * (2. * math.pi * x) ** 2 / 1e3
        return x

    @classmethod
    def norm_bounds(cls, masses=None):
        """(low, high) arrays of the knob box in the normalisation space (Hz for the two springs, AC units otherwise)."""
        masses = corner_sprung_mass_kg() if masses is None else masses
        lo = np.array([cls._norm_space(k, k.low, masses) for k in KNOBS])
        hi = np.array([cls._norm_space(k, k.high, masses) for k in KNOBS])
        return lo, hi

    def to_normalized(self, masses=None):
        """The 15 knob values mapped linearly to [-1, 1] over the knob box, in KNOBS order."""
        masses = corner_sprung_mass_kg() if masses is None else masses
        out = []
        for k in KNOBS:
            lo, hi = self._norm_space(k, k.low, masses), self._norm_space(k, k.high, masses)
            out.append(2. * (self._norm_space(k, getattr(self, k.field), masses) - lo) / (hi - lo) - 1.)
        return np.array(out)

    @classmethod
    def from_normalized(cls, a, snap=True, masses=None):
        """Inverse of `to_normalized`; values outside [-1, 1] are clipped. `snap` (default, O3): round to the AC grid."""
        a = np.clip(np.asarray(a, dtype=float), -1., 1.)
        if a.shape != (N_KNOBS,):
            raise ValueError(f'expected {N_KNOBS} values, got shape {a.shape}')
        masses = corner_sprung_mass_kg() if masses is None else masses
        vals = {}
        for k, x in zip(KNOBS, a):
            lo, hi = cls._norm_space(k, k.low, masses), cls._norm_space(k, k.high, masses)
            v = cls._from_norm_space(k, lo + (float(x) + 1.) * (hi - lo) / 2., masses)
            v = min(max(v, k.low), k.high)
            # the box ends are exact (the round trip through Hz would put the spring bounds an ulp off)
            vals[k.field] = k.low if x <= -1. else k.high if x >= 1. else v
        s = cls(**vals)
        return s.snapped() if snap else s

    # --- grid ------------------------------------------------------------------------------------------------------
    @staticmethod
    def snap_value(k, v):
        """`v` (item units) rounded to the AC grid MIN + n STEP (ties up) and clipped to the knob box."""
        if k.step is not None:
            v = k.ac_min + math.floor((v - k.ac_min) / k.step + .5) * k.step
        return min(max(v, k.low), k.high)

    def snapped(self):
        """The setup the game can show: every knob with a grid rounded onto it. Idempotent."""
        return replace(self, **{k.field: self.snap_value(k, getattr(self, k.field)) for k in KNOBS})

    def is_snapped(self):
        return self == self.snapped()

    # --- plumbing --------------------------------------------------------------------------------------------------
    def replace(self, **changes):
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{f.name: d[f.name] for f in fields(cls)})

    def digest(self):
        """sha256 (16 hex) of the AC-unit values: the (setup, seed) cache key of the snapped setup."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def knob_values(self):
        """{knob name: AC value} in KNOBS order (AC units; the Hz / m / deg views are in `derived()`)."""
        return {k.name: getattr(self, k.field) for k in KNOBS}

    def to_ac_ui(self):
        """The snapped setup as a table of what the game's setup screen shows / the setup file stores: one row per knob with item, value (AC item unit),
        unit, min / max / step (item units), display_value (camber in degrees, the screen's unit), the saved VALUE and the SHOW_CLICKS mode. Every value
        lies on its slider grid (camber: 0.1 deg; the click size of the on-screen slider for SHOW_CLICKS=0 items is a TODO in-game check)."""
        s = self.snapped()
        rows = []
        for k in KNOBS:
            v = getattr(s, k.field)
            rows.append({'knob': k.name, 'item': k.item, 'sections': k.sections, 'value': v, 'unit': k.unit, 'min': k.ac_min, 'max': k.ac_max, 'step': k.step,
                         'display_value': v * k.label if k.label != 1.0 else v, 'show_clicks': k.show_clicks, 'saved_value': self.saved_value(k, v), 'typeable': True})
        return rows

    @staticmethod
    def saved_value(k, v):
        """What a saved setup file stores for the item at value `v` (item units): the spinner index from MIN in STEP for SHOW_CLICKS=2 items (springs, ARBs,
        toe; docs/research/AC_setup_units.md §2.1, 7 exact hits on the saved SF70H file), the value itself for SHOW_CLICKS=0 items."""
        return int(round((v - k.ac_min) / k.step)) if k.show_clicks == 2 else int(round(v)) if float(v).is_integer() else v

    def saved_values(self):
        """{setup.ini section: saved VALUE} of the snapped setup for the 15 knobs, left = right (WING_1 = WING_2): what an AC setup file needs."""
        s = self.snapped()
        return {sec: self.saved_value(k, getattr(s, k.field)) for k in KNOBS for sec in k.sections}

    def to_setup_ini_text(self):
        """The 15 knobs as `[SECTION]` / `VALUE=` blocks of an AC setup file (sections only: no header, none of the other items). UNVERIFIED that the
        game loads such a partial file: TODO in game (the format of the saved SF70H file, ks_red_bull_ring/1.06.ini, is `[ITEM]` + `VALUE=`)."""
        return ''.join(f'[{sec}]\nVALUE={v}\n\n' for sec, v in self.saved_values().items())

    def derived(self, car=None, cfg=None, aero=True):
        """Physical quantities for logs (never acted on): wheel rates, bar roll rates, K_phi, chi, ride heights, rake, toe per wheel, and
        (aero=True, needs accar) CzA, CxA and front share at 200 km/h and the static heights. See translate.derived."""
        from .translate import derived
        return derived(self, car, cfg, aero=aero)


assert [f.name for f in fields(ACSetup)] == [k.field for k in KNOBS]
