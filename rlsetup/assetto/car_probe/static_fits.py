"""Fits of the setup test: static camber, toe, rod -> ride height, the static checks of the car, and the wing runs.

Inputs are the stationary summaries (`static_summary`) and the wing-run windows of `rlsetup.assetto.car_probe`; the setup values are in the item
units of setup.ini (camber 0.1 deg, toe 0.01 mm, rod 0.1 mm, wing deg). Telemetry facts the fits rest on (runs/ac/network-check-005.jsonl):
CamberRad / SuspensionTravel / tyres_load / tyre_loaded_radius are 4-lists in the order FL, FR, RL, RR; pitch > 0 is nose up; cgHeight is the CG
height above the road (0.2629 m at the default setup, the replica's 0.2625); the wheel heading vectors tyreContactHeading_* give the rolling direction
of each wheel, positive left, so toe-out of an axle is heading(left) - heading(right) (the sign is settled against the front axle, which has no toe-in).
"""
import math

import numpy as np

from .config import G
from .trace import WHEELS

DEG = 180. / math.pi


def wrap(a):
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


def fit_line(x, y):
    """(slope, intercept, rms residual, n) of the least-squares line y = a x + b; slope None if x does not vary."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.ptp(x) == 0:
        return None, float(y.mean()) if len(y) else None, None, int(len(x))
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b), float(np.sqrt(np.mean((a * x + b - y) ** 2))), int(len(x))


def _mean(trace, col, sel):
    a = trace.array(col)[sel]
    a = a[np.isfinite(a)]
    return (float(a.mean()), float(a.std())) if len(a) else (None, None)


def static_summary(trace, cfg):
    """Means (and standard deviations) over the last `static_samples` samples at standstill of one stationary block: per-wheel camber [rad],
    suspension travel [m], tyre load [N], loaded radius [m], body pitch / roll [rad], CG height [m], height z [m], and the axle toe-out
    totals [rad] from the wheel headings (positive = left wheel pointing more left than the right one, i.e. toe-out if the handedness is as assumed)."""
    v = trace.array('v')
    still = np.flatnonzero(np.isfinite(v) & (v < cfg.static_speed_mps))
    if len(still) < max(10, cfg.static_samples // 2):
        raise ValueError(f'only {len(still)} stationary samples (need {max(10, cfg.static_samples // 2)}): is the car moving?')
    sel = still[-cfg.static_samples:]
    out = {'n': int(len(sel)), 'camber_rad': {}, 'travel_m': {}, 'load_N': {}, 'radius_m': {}, 'std': {}}
    for prefix, key in (('camber', 'camber_rad'), ('travel', 'travel_m'), ('load', 'load_N'), ('radius', 'radius_m')):
        for w in WHEELS:
            m, s = _mean(trace, f'{prefix}_{w}', sel)
            out[key][w] = m
            out['std'][f'{prefix}_{w}'] = s
    for col, key in (('pitch', 'pitch_rad'), ('roll', 'roll_rad'), ('cg', 'cg_height_m'), ('z', 'height_m'), ('speed_raw', 'speed_raw_mps'), ('steer', 'steer_angle')):
        out[key], out['std'][col] = _mean(trace, col, sel)
    for axle, (l, r) in (('front', ('FL', 'FR')), ('rear', ('RL', 'RR'))):
        d = wrap(trace.array(f'hdg_{l}')[sel] - trace.array(f'hdg_{r}')[sel])
        d = d[np.isfinite(d)]
        out[f'toe_total_{axle}_rad'] = float(d.mean()) if len(d) else None
        out['std'][f'toe_total_{axle}'] = float(d.std()) if len(d) else None
    return out


def _axle(d, kind, axle):
    ws = ('FL', 'FR') if axle == 'front' else ('RL', 'RR')
    vals = [d[kind][w] for w in ws]
    return None if any(v is None for v in vals) else float(np.mean(vals))


def _records(statics, item):
    """The stationary records of the default setup and of the setups that vary `item`: alone ('rod_front') or together with the other axle in one file
    (varies = the group, 'camber' / 'toe')."""
    return [r for r in statics if r.get('varies') in (None, item, item.split('_')[0]) and r.get('static')]


def cross_terms(x_own, x_other, y):
    """(b, c) of y = a + b x_own + c x_other by least squares when the design is complete (>= 3 records, the columns independent), else None. With the
    two axles changed together in opposite directions (the plan of setups.plan_setups) 3 records are exact: c is how much THIS axle's measurement moves with the
    OTHER axle's item, which is 0 unless the wheel order or the item mapping is wrong."""
    x_own, x_other, y = (np.asarray(v, float) for v in (x_own, x_other, y))
    ok = np.isfinite(x_own) & np.isfinite(x_other) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    A = np.c_[np.ones(ok.sum()), x_own[ok], x_other[ok]]
    if np.linalg.matrix_rank(A) < 3:
        return None
    coef = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    return float(coef[1]), float(coef[2])


def fit_camber(statics, nominal=.1):
    """Camber per axle against the item value: free slope and intercept, and the intercept with the slope fixed at `nominal` deg per unit (the
    code-backed 0.1 deg per 0.1-deg unit); the sign of the telemetry convention is taken from the free slope. Per-wheel slopes and `cross_slope` show the
    wheel order: a front item must move FL / FR and leave RL / RR alone (`wheel_order_ok`)."""
    out = {}
    for axle in ('front', 'rear'):
        other = 'rear' if axle == 'front' else 'front'
        recs = _records(statics, f'camber_{axle}')
        x = [r['items'][f'camber_{axle}'] for r in recs]
        x_other = [r['items'][f'camber_{other}'] for r in recs]
        y = [None if _axle(r['static'], 'camber_rad', axle) is None else _axle(r['static'], 'camber_rad', axle) * DEG for r in recs]
        slope, icpt, rms, n = fit_line(x, y)
        res = {'n_points': n, 'units': x, 'camber_deg': y, 'slope_deg_per_unit': slope, 'intercept_deg': icpt, 'rms_deg': rms, 'nominal_slope_deg_per_unit': nominal}
        if slope is not None:
            sign = 1. if slope > 0 else -1.
            res['telemetry_sign'] = sign
            ok = [(u, c) for u, c in zip(x, y) if c is not None]
            res['offset_deg_at_nominal_slope'] = float(np.mean([sign * c - nominal * u for u, c in ok]))
            res['slope_ratio_to_nominal'] = abs(slope) / nominal
            ys = [_axle(r['static'], 'camber_rad', other) for r in recs]
            s_other, _, _, _ = fit_line(x, [None if v is None else v * DEG for v in ys])
            res['other_axle_slope_deg_per_unit'] = s_other
            cross = cross_terms(x, x_other, y)
            if cross is not None:
                res['own_slope_two_variable'], res['cross_slope_deg_per_unit'] = cross
                res['wheel_order_ok'] = bool(abs(cross[1]) < .25 * abs(cross[0]))
            else:
                res['wheel_order_ok'] = bool(s_other is None or abs(s_other) < .25 * abs(slope))
            res['per_wheel_slope'] = {}
            for w in (('FL', 'FR') if axle == 'front' else ('RL', 'RR')):
                s_w, _, _, _ = fit_line(x, [None if r['static']['camber_rad'][w] is None else r['static']['camber_rad'][w] * DEG for r in recs])
                res['per_wheel_slope'][w] = s_w
        out[axle] = res
    return out


def fit_toe(statics):
    """Toe-out per wheel [deg] against the item value, per axle. The handedness is fixed by the front axle (its item is 0..100 units of toe-out): if
    the front total falls with the units, the heading difference has the other sign and every toe is flipped. Rear sign = sign of the rear slope."""
    raw = {}
    for axle in ('front', 'rear'):
        recs = _records(statics, f'toe_{axle}')
        x = [r['items'][f'toe_{axle}'] for r in recs]
        y = [None if r['static'].get(f'toe_total_{axle}_rad') is None else r['static'][f'toe_total_{axle}_rad'] * DEG for r in recs]
        raw[axle] = (x, y, fit_line(x, y))
    h = 1.
    if raw['front'][2][0] is not None and raw['front'][2][0] < 0:
        h = -1.
    out = {'handedness': h, 'note': 'handedness -1: the heading difference counts toe-out negative; all toe values below are already flipped' if h < 0 else ''}
    for axle in ('front', 'rear'):
        x, y, (slope, icpt, rms, n) = raw[axle]
        res = {'n_points': n, 'units': x, 'toe_out_total_deg': [None if v is None else h * v for v in y], 'rms_deg': rms}
        if slope is not None:
            s = h * slope
            res.update({'slope_total_deg_per_unit': s, 'deg_per_unit_per_wheel': abs(s) / 2, 'sign': 1. if s > 0 else -1.,
                        'toe_out_per_wheel_at_zero_deg': h * icpt / 2})
        out[axle] = res
    return out


def ride_heights_attitude(cg_m, pitch_rad, k):
    """(front, rear) axle ride height [m] from the CG height and the body pitch (pitch > 0 nose up), by AC's own convention (accar.aero.AcAero.attitude):
    h_cg = cg_ref + ((h_f - ref_f) l_r + (h_r - ref_r) l_f) / L and tan(nose-down pitch) = (h_r - h_f) / L. k: replica constants (car_constants)."""
    if cg_m is None or pitch_rad is None:
        return None, None
    L, lf, lr = k['wheelbase_m'], k['cg_to_front_axle_m'], k['cg_to_rear_axle_m']
    rf, rr = k['ride_height_ref_m']['front'], k['ride_height_ref_m']['rear']
    tan = math.tan(-pitch_rad)
    h_f = (cg_m - k['cg_height_m']) + (rf * lr + rr * lf) / L - lf * tan
    return float(h_f), float(h_f + L * tan)


def fit_rod(statics, k, cfg):
    """Rod item -> ride height per axle. Three estimators of rho [m of ride height per m of rod]: the suspension travel (hub level), the body
    pitch (rake), and the CG height + pitch (the attitude AC's aero reads). Also whether cgHeight moves at all (cg_dynamic)."""
    L = k['wheelbase_m']
    out = {}
    for axle in ('front', 'rear'):
        recs = _records(statics, f'rod_{axle}')
        x = np.array([r['items'][f'rod_{axle}'] for r in recs], float) * 1e-4          # rod length [m]
        trav = [_axle(r['static'], 'travel_m', axle) for r in recs]
        pitch = [r['static']['pitch_rad'] for r in recs]
        cg = [r['static']['cg_height_m'] for r in recs]
        heights = [ride_heights_attitude(c, p, k) for c, p in zip(cg, pitch)]
        res = {'n_points': len(recs), 'rod_m': [float(v) for v in x], 'travel_axle_m': trav, 'pitch_rad': pitch, 'cg_m': cg}
        s_t, _, rms_t, _ = fit_line(x, trav)
        res['rho_travel'] = None if s_t is None else -s_t
        s_p, _, _, _ = fit_line(x, pitch)
        if s_p is not None:
            res['rho_pitch'] = L * s_p if axle == 'front' else -L * s_p
        cg_ok = all(c is not None for c in cg)
        s_c, _, _, _ = fit_line(x, cg) if cg_ok else (None, None, None, None)
        res['cg_per_rod'] = s_c
        res['cg_dynamic'] = bool(s_c is not None and np.ptp(cg) > cfg.min_change)
        idx = 0 if axle == 'front' else 1
        if res['cg_dynamic']:
            s_h, _, _, _ = fit_line(x, [h[idx] for h in heights])
            s_o, _, _, _ = fit_line(x, [h[1 - idx] for h in heights])
            res['rho_attitude'] = s_h
            res['other_axle_per_rod'] = s_o
        res['ride_height_mm'] = [None if h[0] is None else [1e3 * h[0], 1e3 * h[1]] for h in heights]
        pref = res.get('rho_attitude') if res['cg_dynamic'] else res.get('rho_pitch')
        res['rho'] = pref
        res['rho_source'] = 'attitude (CG height + pitch)' if res['cg_dynamic'] else 'pitch (cgHeight did not move)'
        out[axle] = res
    return out


def static_checks(static, k):
    """Checks of the default setup at standstill against the replica: mass and front weight share (from the four loads), CG height, rake and ride heights
    (CG height + pitch), loaded tyre radius, camber and the toe totals. No config parameter changes; a mismatch means a replica number to revisit."""
    if static is None:
        return {}
    loads = static['load_N']
    total = sum(loads[w] for w in WHEELS) if all(loads[w] is not None for w in WHEELS) else None
    out = {}
    if total:
        out['mass_kg'] = total / G
        out['front_weight_share'] = (loads['FL'] + loads['FR']) / total
        out['replica_mass_kg'], out['replica_front_weight_share'] = k['mass_kg'], k['front_weight_share']
    out['cg_height_m'] = static['cg_height_m']
    out['replica_cg_height_m'] = k['cg_height_m']
    out['cg_height_if_file_comment_m'] = 0.4075
    out['rake_mm'] = None if static['pitch_rad'] is None else 1e3 * k['wheelbase_m'] * math.tan(-static['pitch_rad'])
    out['replica_rake_mm'] = 1e3 * (k['ride_height_ref_m']['rear'] - k['ride_height_ref_m']['front'])
    h = ride_heights_attitude(static['cg_height_m'], static['pitch_rad'], k)
    out['ride_height_front_mm'], out['ride_height_rear_mm'] = (None if h[0] is None else 1e3 * h[0]), (None if h[1] is None else 1e3 * h[1])
    out['loaded_radius_front_m'] = _axle(static, 'radius_m', 'front')
    out['loaded_radius_rear_m'] = _axle(static, 'radius_m', 'rear')
    out['camber_deg'] = {a: None if _axle(static, 'camber_rad', a) is None else _axle(static, 'camber_rad', a) * DEG for a in ('front', 'rear')}
    return out


# --- wing runs -------------------------------------------------------------------------------------------------------------------
def steady_window(trace, target_mps, cfg):
    """Indices of the samples of a wing run near the hold speed with small acceleration and all tyres on the track; relaxed (speed +-8 m/s, no
    acceleration limit) if fewer than 10 qualify. Returns (indices, relaxed)."""
    from .fits import local_slope
    t, v = trace.array('t'), trace.array('v')
    a = local_slope(t, v)
    out = trace.array('tyres_out')
    base = np.isfinite(v) & (np.nan_to_num(out, nan=0.) == 0)
    strict = np.flatnonzero(base & (np.abs(v - target_mps) <= cfg.wing_speed_tol_mps) & (np.abs(a) <= cfg.wing_accel_tol_mps2))
    if len(strict) >= 10:
        return strict, False
    return np.flatnonzero(base & (np.abs(v - target_mps) <= 8.)), True


def wing_summary(trace, idx, static_ref, k):
    """Means over the window `idx` of a wing run: speed, tyre loads, downforce (loads minus the static loads of the same setup: front axle, rear axle,
    total), axle compression (travel minus the static travel), ride heights from the attitude, and the camber at speed."""
    if len(idx) == 0:
        return None
    def mean(col):
        a = trace.array(col)[idx]
        a = a[np.isfinite(a)]
        return float(a.mean()) if len(a) else None
    load = {w: mean(f'load_{w}') for w in WHEELS}
    travel = {w: mean(f'travel_{w}') for w in WHEELS}
    cam = {w: mean(f'camber_{w}') for w in WHEELS}
    out = {'n': int(len(idx)), 'speed_mps': mean('v'), 'load_N': load, 'cg_height_m': mean('cg'), 'pitch_rad': mean('pitch')}
    if static_ref and all(v is not None for v in load.values()) and all(static_ref['load_N'][w] is not None for w in WHEELS):
        sl = static_ref['load_N']
        out['downforce_front_N'] = load['FL'] + load['FR'] - sl['FL'] - sl['FR']
        out['downforce_rear_N'] = load['RL'] + load['RR'] - sl['RL'] - sl['RR']
        out['downforce_total_N'] = out['downforce_front_N'] + out['downforce_rear_N']
    for axle, ws in (('front', ('FL', 'FR')), ('rear', ('RL', 'RR'))):
        if all(travel[w] is not None for w in ws):
            out[f'travel_{axle}_m'] = float(np.mean([travel[w] for w in ws]))
            if static_ref and all(static_ref['travel_m'][w] is not None for w in ws):
                out[f'compression_{axle}_m'] = out[f'travel_{axle}_m'] - float(np.mean([static_ref['travel_m'][w] for w in ws]))
        if all(cam[w] is not None for w in ws):
            out[f'camber_{axle}_deg'] = DEG * float(np.mean([cam[w] for w in ws]))
    h = ride_heights_attitude(out['cg_height_m'], out['pitch_rad'], k)
    out['ride_height_front_m'], out['ride_height_rear_m'] = h
    return out


def fit_wing(wings, replica, k):
    """The wing effect: measured against the replica at the hold speed. wings: {wing deg: wing_summary}; replica: {wing deg: replica.hold_speed dict} or None.
    Per wing: downforce front / rear / total [N] and the change of the front ride height against the lowest-wing... against the default (14) run, for the
    measurement and the replica; and the ratios measured / replica of the downforce changes (least squares through the origin)."""
    out = {'wings': []}
    ref = wings.get(min(wings, key=lambda w: abs(w - 14.)))
    for w in sorted(wings):
        s = wings[w]
        row = {'wing_front_deg': w, 'speed_kmh': None if s is None or s['speed_mps'] is None else 3.6 * s['speed_mps'], 'n': None if s is None else s['n']}
        if s is not None:
            for key in ('downforce_front_N', 'downforce_rear_N', 'downforce_total_N', 'compression_front_m', 'compression_rear_m', 'ride_height_front_m', 'ride_height_rear_m', 'camber_front_deg'):
                row[key] = s.get(key)
        if replica and w in replica:
            r = replica[w]
            sl = r['static']['load_N']
            row['replica'] = {'downforce_front_N': r['load_N'][0] + r['load_N'][1] - sl[0] - sl[1], 'downforce_rear_N': r['load_N'][2] + r['load_N'][3] - sl[2] - sl[3],
                              'downforce_total_N': -r['aero_Fz_N'], 'ride_height_front_m': r['ride_height_front_m'], 'ride_height_rear_m': r['ride_height_rear_m']}
        out['wings'].append(row)
    base = next((r for r in out['wings'] if abs(r['wing_front_deg'] - (14. if 14. in wings else min(wings))) < 1e-9), None)
    if base is not None:
        for r in out['wings']:
            for key in ('downforce_front_N', 'downforce_total_N', 'ride_height_front_m'):
                if r.get(key) is not None and base.get(key) is not None:
                    r[f'd_{key}'] = r[key] - base[key]
            if r.get('replica') and base.get('replica'):
                r['replica_d'] = {key: r['replica'][key] - base['replica'][key] for key in ('downforce_front_N', 'downforce_total_N', 'ride_height_front_m')}
    ratios = {}
    for key in ('downforce_front_N', 'downforce_total_N'):
        num = den = 0.
        for r in out['wings']:
            if r.get(f'd_{key}') is not None and r.get('replica_d'):
                num += r[f'd_{key}'] * r['replica_d'][key]
                den += r['replica_d'][key] ** 2
        ratios[key] = num / den if den > 0 else None
    out['change_ratio_measured_over_replica'] = ratios
    if base is not None and base.get('replica'):
        out['default_wing_ratio'] = {key: (base[key] / base['replica'][key]) if base.get(key) and base['replica'][key] else None
                                     for key in ('downforce_front_N', 'downforce_rear_N', 'downforce_total_N')}
    return out
