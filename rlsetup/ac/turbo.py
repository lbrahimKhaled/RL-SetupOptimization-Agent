"""The 'ctrl_turbo0' turbo law of the AC car: the boost target of F1MODELL/ctrl_turbo0.ini (about 531 kW at the wheels), chosen 29 Nov 2026 from the
in-game probe (0.15 g rms vs 0.33 g for Jad's 'ac' law, 758 kW; runs/windows/ac/car_probe_20261129_164045_v2_analysis_summary.txt).

Jad's powertrain (accar.powertrain.make_powertrain) has the laws 'ac' / 'steady' / 'linear' only. For 'ctrl_turbo0' the backend is built with 'ac' (same boost lag)
and the target of ONE powertrain instance is replaced (`install_ctrl_turbo0`): boost target = min(cap, rpm LUT(rpm) x gear LUT(gear)) x pedal^gamma, with the two
LUTs read from the real F1MODELL file (CONTROLLER_0 = rpm, CONTROLLER_1 = gear, index 1 = first gear). The powertrain is re-created on every reset, so the
install must follow every reset (rlsetup.ac.car does that). Shared by the car backend and the probe (rlsetup.assetto.car_probe.replica).
Units: rpm [1/min], boost [-] (torque factor 1 + boost), pedal [0, 1].
"""
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from . import sources

CTRL_TURBO0_FILE = 'ctrl_turbo0.ini'


@lru_cache(maxsize=8)
def _laws(path):
    text = Path(path).read_text(errors='replace').replace('\r', '')
    luts = re.findall(r'LUT=\(\|(.*?)\|\)', text)
    if len(luts) < 2:
        raise ValueError(f'{CTRL_TURBO0_FILE}: expected two LUT lines')
    parse = lambda s: np.array([[float(a) for a in kv.split('=')] for kv in s.strip('|').split('|') if '=' in kv])
    out = parse(luts[0]), parse(luts[1])
    for a in out:
        a.setflags(write=False)
    return out


def ctrl_turbo0_laws(folder=None):
    """((rpm, boost) LUT, (gear index, factor) LUT) of F1MODELL/ctrl_turbo0.ini: CONTROLLER_0 = rpm, CONTROLLER_1 = gear (index 1 = first gear).
    `folder` default: sources.f1modell_dir(). Read-only arrays (cached per file)."""
    return _laws(str((sources.f1modell_dir() if folder is None else Path(folder)) / CTRL_TURBO0_FILE))


def install_ctrl_turbo0(pt, turbo, folder=None):
    """Replace the boost target of the powertrain instance `pt` (an accar AcPowertrain, after reset) by the ctrl_turbo0.ini law. `turbo` = the replica's
    powertrain['turbo'] dict (wastegate, max_boost, gamma). The lag of the powertrain is kept. Returns `pt`."""
    rpm_lut, gear_lut = ctrl_turbo0_laws(folder)
    cap = min(turbo['wastegate'] or turbo['max_boost'], turbo['max_boost'])
    gamma = turbo['gamma']

    def target(rpm):
        return min(cap, float(np.interp(rpm, rpm_lut[:, 0], rpm_lut[:, 1])) * float(np.interp(pt.gear + 1, gear_lut[:, 0], gear_lut[:, 1]))) * pt.pedal ** gamma
    pt._boost_target = target
    return pt


def full_throttle_axle_force(pt, speed_mps, folder=None):
    """Best-gear full-pedal driving force at the wheels [N] at a steady speed with the ctrl_turbo0 boost (the QSS engine limit of the AC car):
    accar.powertrain.full_throttle_axle_force with the boost of `install_ctrl_turbo0` (no lag) in place of Jad's steady boost. `pt` = the replica's
    powertrain dict. Gears over the limiter are skipped; below accar's SLIP_RPM_FLOOR the torque is read at the floor, as accar does."""
    from accar.powertrain import SLIP_RPM_FLOOR
    rpm_lut, gear_lut = ctrl_turbo0_laws(folder)
    tb, r_w = pt['turbo'], float(pt['wheel_radius_m'])
    cap = min(tb['wastegate'] or tb['max_boost'], tb['max_boost'])
    curve = np.asarray(pt['engine_curve'], float)
    best = 0.
    for i, ratio in enumerate(np.asarray(pt['gears'], float) * float(pt['final'])):
        rpm = speed_mps / r_w * ratio * 60 / (2 * np.pi)
        if rpm > pt['limiter_rpm']:
            continue
        b = min(cap, float(np.interp(rpm, rpm_lut[:, 0], rpm_lut[:, 1])) * float(np.interp(i + 1, gear_lut[:, 0], gear_lut[:, 1])))
        torque = float(np.interp(max(rpm, SLIP_RPM_FLOOR), curve[:, 0], curve[:, 1])) * (1. + b)
        best = max(best, torque * ratio * float(pt['efficiency']) / r_w)
    return best
