"""Telemetry packet -> the columns the probe logs and fits. Units as the AC Gym plugin sends them (checked on runs/ac/network-check-005.jsonl):
timestamp_ac s, speed / velocity m/s, world position m (telemetry x, y = AC z, x; z = AC height), yaw / pitch / roll rad (pitch > 0 = nose up),
CamberRad, SuspensionTravel (compression), tyre_loaded_radius, tyres_load per wheel in the order FL, FR, RL, RR.
"""
import math

import numpy as np

from ..telemetry import _numeric

WHEELS = ('FL', 'FR', 'RL', 'RR')
REQUIRED = ('steps', 'timestamp_ac', 'velocity_x', 'velocity_z', 'world_position_x', 'world_position_y', 'yaw',
            'actualGear', 'accStatus', 'brakeStatus', 'numberOfTyresOut')
# per-wheel lists of the plugin (order FL, FR, RL, RR) -> column prefix
LIST_FIELDS = {'CamberRad': 'camber', 'SuspensionTravel': 'travel', 'tyres_load': 'load', 'tyre_loaded_radius': 'radius'}
# scalars -> column
SCALARS = {'timestamp_ac': 't', 'steps': 'steps', 'speed': 'speed_raw', 'world_position_x': 'x', 'world_position_y': 'y',
           'world_position_z': 'z', 'yaw': 'yaw', 'pitch': 'pitch', 'roll': 'roll', 'cgHeight': 'cg', 'RPM': 'rpm',
           'actualGear': 'gear', 'accStatus': 'acc', 'brakeStatus': 'brake', 'steerAngle': 'steer',
           'numberOfTyresOut': 'tyres_out', 'isInPit': 'in_pit', 'accelX': 'accel_x', 'accelY': 'accel_y'}
PER_WHEEL_LOWER = {'tyre_slip_ratio_': 'kappa', 'SlipAngle_': 'alpha', 'wheel_speed_': 'wheel_speed'}
# telemetry keys that could carry the electronic aids; the plugin's 90-field packet has none of them (nothing to read -> ask the user)
ASSIST_KEYS = ('abs', 'tc', 'tcs', 'tc_on', 'abs_on', 'tcinaction', 'absinaction', 'tc_in_action', 'abs_in_action', 'isabson', 'istcon',
               'abslevel', 'tclevel', 'abs_level', 'tc_level', 'traction_control', 'stability_control', 'esc', 'assists')
EXTRA_COLUMNS = ('v', 'hdg_FL', 'hdg_FR', 'hdg_RL', 'hdg_RR')


def columns():
    """Every column a sample row has, in a fixed order."""
    cols = list(SCALARS.values()) + ['v']
    for prefix in LIST_FIELDS.values():
        cols += [f'{prefix}_{w}' for w in WHEELS]
    for prefix in PER_WHEEL_LOWER.values():
        cols += [f'{prefix}_{w}' for w in WHEELS]
    cols += [f'hdg_{w}' for w in WHEELS]
    return tuple(cols)


COLUMNS = columns()


def number(packet, key):
    value = packet.get(key)
    if not _numeric(value):
        raise ValueError(f'missing/nonfinite telemetry: {key}')
    return float(value)


def speed_mps(packet):
    """Horizontal speed from the world velocity (AC x, z; y is up), the speed driving.py uses."""
    return math.hypot(number(packet, 'velocity_x'), number(packet, 'velocity_z'))


def validate(packet):
    """Raise ValueError if a field the probe's control logic needs is missing or not finite."""
    for key in REQUIRED:
        number(packet, key)
    steps = packet['steps']
    if type(steps) is not int or steps < 0:
        raise ValueError('invalid steps counter')


def wheel_heading(packet, wheel):
    """Rolling-direction angle [rad] of a wheel in the (AC z, AC x) plane, positive left (calibration.heading's convention); None if absent."""
    x, z = packet.get(f'tyreContactHeading_{wheel}_x'), packet.get(f'tyreContactHeading_{wheel}_z')
    if not (_numeric(x) and _numeric(z)) or math.hypot(x, z) < 1e-8:
        return None
    return math.atan2(x, z)


def row(packet):
    """{column: float or None} of one packet (missing optional channels are None; JSON-safe)."""
    out = {}
    for key, col in SCALARS.items():
        v = packet.get(key)
        out[col] = float(v) if _numeric(v) else None
    out['steps'] = int(packet['steps']) if type(packet.get('steps')) is int else None
    try:
        out['v'] = speed_mps(packet)
    except ValueError:
        out['v'] = None
    for key, prefix in LIST_FIELDS.items():
        values = packet.get(key)
        ok = isinstance(values, list) and len(values) == 4 and all(_numeric(x) for x in values)
        for i, w in enumerate(WHEELS):
            out[f'{prefix}_{w}'] = float(values[i]) if ok else None
    # load fallback: the per-wheel fields of the same packet
    for w in WHEELS:
        if out[f'load_{w}'] is None and _numeric(packet.get(f'{w.lower()}_wheel_load')):
            out[f'load_{w}'] = float(packet[f'{w.lower()}_wheel_load'])
        if out[f'travel_{w}'] is None and _numeric(packet.get(f'{w.lower()}_damper_linear_potentiometer')):
            out[f'travel_{w}'] = float(packet[f'{w.lower()}_damper_linear_potentiometer'])
    for src, prefix in PER_WHEEL_LOWER.items():
        for w in WHEELS:
            v = packet.get(f'{src}{w.lower()}')
            out[f'{prefix}_{w}'] = float(v) if _numeric(v) else None
    for w in WHEELS:
        out[f'hdg_{w}'] = wheel_heading(packet, w)
    return out


def assist_flags(packet):
    """{key: value} of the telemetry keys that may carry ABS / TC / stability state (case-insensitive). Empty = the packet does not carry them."""
    return {k: v for k, v in packet.items() if k.lower() in ASSIST_KEYS}


def assists_on(flags):
    """True if any assist value in `flags` is non-zero (numbers, bools, lists of numbers)."""
    def on(v):
        if isinstance(v, (list, tuple)):
            return any(on(x) for x in v)
        return bool(v) and v == v
    return any(on(v) for v in flags.values())


class Trace:
    """Columnar sample log of one block (run or stationary measurement); `add` takes the packet and optional annotations."""

    def __init__(self):
        self.cols = {c: [] for c in COLUMNS}
        self.notes = {}
        self.n = 0

    def add(self, packet, **notes):
        r = row(packet)
        for c in COLUMNS:
            self.cols[c].append(r.get(c))
        for k, v in notes.items():
            self.notes.setdefault(k, [None] * self.n).append(v)
        for k in self.notes:
            if k not in notes:
                self.notes[k].append(None)
        self.n += 1

    def to_dict(self):
        return {'n': self.n, 'columns': self.cols, 'notes': self.notes}

    @classmethod
    def from_dict(cls, d):
        t = cls()
        t.cols = {c: list(d['columns'].get(c, [None] * d['n'])) for c in COLUMNS}
        t.notes = {k: list(v) for k, v in d.get('notes', {}).items()}
        t.n = d['n']
        return t

    def array(self, col):
        """float array of a column, None -> nan."""
        return np.array([np.nan if v is None else v for v in self.cols[col]], dtype=float)

    def has(self, col, minimum=1):
        return int(np.isfinite(self.array(col)).sum()) >= minimum
