"""From the measurements in a probe result (runs and stationary blocks) to the fits: brake torque, turbo variant, camber, toe, rod, wing, static checks.

`analyze(result, cfg, replica_ok)` is a pure function of the result dict, so the same code finishes a run on the PC (if the replica is there) and
re-analyses a saved result on the Mac (`--analyze`). The replica is only used through `replica.py`.
"""
import math

import numpy as np

from . import fits, static_fits
from .config import G
from .constants import replica_constants
from .trace import Trace, WHEELS

VARIANTS = ('jad', 'ctrl_turbo0')
TORQUE_CANDIDATES = (3900., 7800., 15600.)
TORQUE_GRID = tuple(float(x) for x in np.geomspace(2000., 24000., 17))


def _arr(trace, col):
    return trace.array(col)


def _runs(result, kind):
    return [r for r in result.get('runs', []) if r['kind'] == kind and r.get('trace') and r['trace']['n'] > 10]


def _wot(trace, cfg):
    t, v, acc, brake = (_arr(trace, c) for c in ('t', 'v', 'acc', 'brake'))
    try:
        return fits.wot_segment(t, v, acc, brake)
    except ValueError:
        return None


def analyze_brake(result, cfg, replica_ok, warnings):
    from . import replica
    runs = []
    for r in _runs(result, 'brake'):
        tr = Trace.from_dict(r['trace'])
        spec = r['spec']
        seg = _wot(tr, cfg)
        v = _arr(tr, 'v')
        runs.append({'t': _arr(tr, 't'), 'v': v, 'brake': _arr(tr, 'brake'), 'pedal': spec['brake_pedal'], 'v_end_mps': spec['brake_end_mps'],
                     'label': r['id'], 'v0_mps': float(v[seg[0]]) if seg else float(v[0]), '_trace': tr})
    if not runs:
        return None
    simulate = None
    if replica_ok:
        def simulate(torque, profile, run):
            return replica.run_accel_brake(torque, run['v0_mps'], v_brake_mps=profile['v_on_mps'], brake_pedal=run['pedal'], v_end_mps=run['v_end_mps'])
    try:
        out = fits.fit_brake(runs, simulate, cfg, candidates=TORQUE_CANDIDATES, grid=TORQUE_GRID if simulate else None)
    except ValueError as exc:
        warnings.append(f'brake fit: {exc}')
        return {'error': str(exc)}
    # ABS heuristic: the largest front slip ratio during the braking of each run
    k = []
    for r, m in zip(runs, out['measured']):
        tr = r['_trace']
        a, b = _profile_idx(m, r, cfg)
        kap = np.nanmax(np.abs(np.stack([_arr(tr, 'kappa_FL')[a:b + 1], _arr(tr, 'kappa_FR')[a:b + 1]])))
        m['front_slip_ratio_max'] = float(kap) if np.isfinite(kap) else None
        k.append(m['front_slip_ratio_max'])
    full = [kk for kk, r in zip(k, runs) if r['pedal'] >= .9 and kk is not None]
    out['abs_suspected'] = bool(full and fits.abs_suspected(max(full), cfg))
    if out['abs_suspected']:
        warnings.append('ABS suspected: no front wheel slipped beyond %.2f in a full brake (an ABS holds the slip ratio near 0.12). The brake-torque fit is not valid '
                        'with ABS on: set ABS off in the game and repeat the brake test.' % cfg.abs_lock_kappa)
    return out


def _profile_idx(m, run, cfg):
    p = fits.brake_profile(run['t'], run['v'], run['brake'], pedal=run['pedal'], v_end_mps=run['v_end_mps'], cfg=cfg)
    return p['i_on'], p['i_end']


def analyze_power(result, cfg, replica_ok, warnings, consts):
    from . import replica
    segments = []
    for r in _runs(result, 'power') + _runs(result, 'brake'):
        tr = Trace.from_dict(r['trace'])
        seg = _wot(tr, cfg)
        if seg is None:
            continue
        a, b = seg
        t, v = _arr(tr, 't')[a:b + 1], _arr(tr, 'v')[a:b + 1]
        if len(t) < 25 or v[-1] - v[0] < 15.:
            warnings.append(f'power: run {r["id"]} has a short full-throttle phase ({len(t)} samples, {v[0] * 3.6:.0f} -> {v[-1] * 3.6:.0f} km/h); not used')
            continue
        segments.append({'id': r['id'], 'kind': r['kind'], 't': t - t[0], 'v': v, 'gear': _arr(tr, 'gear')[a:b + 1] - 1., 'rpm': _arr(tr, 'rpm')[a:b + 1]})
    if not segments:
        return None
    drag_k = .5 * consts['air_density'] * consts['c_d'] * consts['area_m2']
    runs_out, totals = [], {name: [] for name in VARIANTS}
    for s in segments:
        lo = math.floor(s['v'][0] * 3.6 / fits.BIN_KMH) * fits.BIN_KMH
        meas = fits.power_profile(s['t'], s['v'], s['gear'], s['rpm'], lo_kmh=lo)
        item = {'id': s['id'], 'kind': s['kind'], 'measured': meas}
        if replica_ok:
            sims = {}
            for name in VARIANTS:
                a = replica.run_wot(s['v'][0], float(s['t'][-1]) + .1, variant=name)
                sims[name] = fits.power_profile(a['t'], a['v'], a['gear'], a['rpm'], lo_kmh=lo)
            item['fit'] = fits.fit_power(meas, sims, drag_k=drag_k, mass_kg=consts['mass_kg'])
            for row in item['fit']['variants']:
                if row['rms_g'] is not None:
                    totals[row['variant']].append(row['rms_g'] ** 2)
        runs_out.append(item)
    out = {'runs': runs_out, 'replica': bool(replica_ok)}
    scored = {n: float(np.sqrt(np.mean(v))) for n, v in totals.items() if v}
    if scored:
        order = sorted(scored, key=scored.get)
        out['best'] = {'variant': order[0], 'rms_g': scored[order[0]], 'runner_up': order[1] if len(order) > 1 else None,
                       'separation_g': scored[order[1]] - scored[order[0]] if len(order) > 1 else None, 'rms_by_variant_g': scored}
    return out


def analyze_statics(result, cfg, consts, warnings):
    statics = [s for s in result.get('statics', []) if s.get('static')]
    if not statics:
        return None
    out = {'camber': static_fits.fit_camber(statics), 'toe': static_fits.fit_toe(statics), 'rod': static_fits.fit_rod(statics, consts, cfg)}
    default = next((s for s in statics if s.get('varies') is None), statics[0])
    out['checks'] = static_fits.static_checks(default['static'], consts)
    out['n_setups'] = len(statics)
    asked = result.get('setup_items') or ('camber', 'toe', 'rod', 'wing')       # only the groups the test was asked for can be short of points
    for name in ('camber', 'toe'):
        for axle, res in out[name].items():
            if name in asked and isinstance(res, dict) and res.get('n_points', 0) < 3:
                warnings.append(f'{name} {axle}: {res.get("n_points", 0)} setup points (3 expected); the fit is less reliable')
    return out


def analyze_wing(result, cfg, replica_ok, consts, warnings):
    from . import replica
    statics = {s['tag']: s['static'] for s in result.get('statics', []) if s.get('static')}
    default_static = next((s['static'] for s in result.get('statics', []) if s.get('varies') is None and s.get('static')), None)
    wings, replica_by_wing = {}, {}
    target = None
    for r in _runs(result, 'wing'):
        tr = Trace.from_dict(r['trace'])
        w = r['wing_front_deg']
        target = r['spec']['target_mps']
        idx, relaxed = static_fits.steady_window(tr, target, cfg)
        ref = statics.get(r.get('setup_tag')) or default_static
        s = static_fits.wing_summary(tr, idx, ref, consts)
        if s is None:
            warnings.append(f'wing {w:g}: no samples near {target * 3.6:.0f} km/h')
            continue
        s['window_relaxed'] = relaxed
        wings[w] = s
    if not wings:
        return None
    if replica_ok:
        for w, s in wings.items():                       # the replica is held at the speed the car really had in the window (downforce goes with v^2)
            replica_by_wing[w] = replica.hold_speed(w, s['speed_mps'] if s.get('speed_mps') else target)
    out = static_fits.fit_wing(wings, replica_by_wing or None, consts)
    if replica_ok:
        out['offset'] = _wing_offset(wings, target, replica)
    return out


def _wing_offset(wings, target, replica, span=8., step=.5):
    """The angle offset d [deg] that makes AC's own wing law (accar AcAero) at the measured ride heights match the measured front downforce of all wings:
    front downforce(w) = 0.5 rho v^2 CzA_front(w + d, heights). Returns {'offset_deg', 'rms_N', 'gain'} or None if the model is not available."""
    rows = [(w, s) for w, s in wings.items() if s.get('downforce_front_N') is not None and s.get('ride_height_front_m') is not None]
    if len(rows) < 2:
        return None
    rho = 1.2
    best = None
    for d in np.arange(-span, span + 1e-9, step):
        pred, meas = [], []
        for w, s in rows:
            c = replica.aero_cza(s['speed_mps'], s['ride_height_front_m'], s['ride_height_rear_m'], w + d, 16.)
            if c is None:
                return None
            pred.append(.5 * rho * s['speed_mps'] ** 2 * c['front'])
            meas.append(s['downforce_front_N'])
        pred, meas = np.array(pred), np.array(meas)
        gain = float((pred @ meas) / (pred @ pred)) if (pred @ pred) > 0 else None
        rms = float(np.sqrt(np.mean((pred - meas) ** 2)))
        if best is None or rms < best['rms_N']:
            best = {'offset_deg': float(d), 'rms_N': rms, 'gain': gain, 'measured_N': meas.tolist(), 'model_N': pred.tolist(), 'wings_deg': [w for w, _ in rows]}
    return best


def analyze(result, cfg, replica_ok=False):
    """The fits of a probe result: {'brake', 'power', 'statics', 'wing', 'constants'} (a key is None if its test has no data) and a list of warnings."""
    warnings = []
    consts = replica_constants()
    out = {'constants': consts, 'replica_used': bool(replica_ok)}
    out['brake'] = analyze_brake(result, cfg, replica_ok, warnings)
    out['power'] = analyze_power(result, cfg, replica_ok, warnings, consts)
    out['statics'] = analyze_statics(result, cfg, consts, warnings)
    out['wing'] = analyze_wing(result, cfg, replica_ok, consts, warnings)
    return out, warnings
