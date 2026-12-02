"""Fits of the moving tests: braking (peak / mean deceleration vs speed, best brake-torque value) and power (acceleration vs speed, best turbo variant).

Pure numpy on arrays; the replica side is passed in as a function, so the fits are tested on synthetic traces. Speeds m/s unless the name says km/h,
decelerations in g (9.80665 m/s2), times s. A derivative is the slope of a straight line through 5 samples (0.16 s at 25 Hz), the same for the
measurement and for the replica sampled at the same rate.
"""
import math

import numpy as np

from .config import G

SLOPE_WINDOW = 5
BIN_KMH = 20.


def local_slope(t, y, n=SLOPE_WINDOW):
    """d y / d t at every sample: least-squares line through the n samples around it (fewer at the ends)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    h = n // 2
    out = np.full(len(t), np.nan)
    for i in range(len(t)):
        lo, hi = max(0, i - h), min(len(t), i + h + 1)
        if hi - lo < 3:
            continue
        tt, yy = t[lo:hi] - t[lo:hi].mean(), y[lo:hi]
        den = float((tt * tt).sum())
        if den > 0:
            out[i] = float((tt * (yy - yy.mean())).sum() / den)
    return out


def speed_bins(v_mps, a_g, lo_kmh, hi_kmh, width=BIN_KMH, min_count=2):
    """Mean of `a_g` per speed bin [lo, lo + width) ...: {'center_kmh', 'mean_g', 'count'} lists (bins with fewer than min_count samples dropped)."""
    v = np.asarray(v_mps, float) * 3.6
    a = np.asarray(a_g, float)
    edges = np.arange(math.floor(lo_kmh / width) * width, hi_kmh + width, width)
    centers, means, counts = [], [], []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        m = (v >= a0) & (v < a1) & np.isfinite(a)
        if m.sum() >= min_count:
            centers.append(float(a0 + width / 2))
            means.append(float(a[m].mean()))
            counts.append(int(m.sum()))
    return {'center_kmh': centers, 'mean_g': means, 'count': counts}


def compare_bins(measured, simulated):
    """rms and mean (sim - measured) of the bin means over the bins both have [g]; None if they share none."""
    mc, sc = dict(zip(measured['center_kmh'], measured['mean_g'])), dict(zip(simulated['center_kmh'], simulated['mean_g']))
    common = sorted(set(mc) & set(sc))
    if not common:
        return {'rms_g': None, 'bias_g': None, 'n_bins': 0}
    d = np.array([sc[c] - mc[c] for c in common])
    return {'rms_g': float(np.sqrt((d ** 2).mean())), 'bias_g': float(d.mean()), 'n_bins': len(common)}


# --- braking ---------------------------------------------------------------------------------------------------------------------
def brake_profile(t, v, brake, *, pedal, v_end_mps, cfg):
    """The brake phase of one trace: onset (brakeStatus first at or above onset_frac x pedal), end (speed at or below v_end, or the pedal released),
    deceleration [g] from the smoothed speed, and statistics after `brake_settle_s`. Raises ValueError if there is no onset."""
    t, v, brake = (np.asarray(x, float) for x in (t, v, brake))
    thr = cfg.brake_onset_frac * pedal
    idx = np.flatnonzero(brake >= thr)
    if not len(idx):
        raise ValueError('no brake onset in the trace')
    i_on = int(idx[0])
    i_end = len(t) - 1
    for i in range(i_on + 1, len(t)):
        if v[i] <= v_end_mps + .5 or (brake[i] < .5 * thr and i > i_on + 2):
            i_end = i
            break
    a_g = -local_slope(t, v) / G
    i0 = int(np.argmax(t >= t[i_on] + cfg.brake_settle_s))
    i0 = min(max(i0, i_on), i_end)
    sel = slice(i0, i_end + 1)
    span = t[i_end] - t[i0]
    dist = float(((v[i_on + 1:i_end + 1] + v[i_on:i_end]) / 2 * np.diff(t[i_on:i_end + 1])).sum())     # trapezoid rule (np.trapz is gone in numpy 2.x)
    out = {'i_on': i_on, 'i_end': i_end, 't_on_s': float(t[i_on]), 'v_on_mps': float(v[i_on]), 'v_end_mps': float(v[i_end]), 'duration_s': float(t[i_end] - t[i_on]),
           'distance_m': dist, 'peak_g': float(np.nanmax(a_g[sel])) if i_end > i0 else None,
           'mean_g': float((v[i0] - v[i_end]) / span / G) if span > 0 else None,
           'bins': speed_bins(v[sel], a_g[sel], v[i_end] * 3.6, v[i0] * 3.6)}
    out['a_g'] = [float(x) for x in a_g[i_on:i_end + 1]]
    out['v_mps'] = [float(x) for x in v[i_on:i_end + 1]]
    return out


def refine_minimum(x, y):
    """Abscissa of the minimum of a parabola through the lowest grid point and its two neighbours (x increasing); the lowest x if at an end."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i = int(np.nanargmin(y))
    if i == 0 or i == len(x) - 1:
        return float(x[i])
    a, b, c = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    return float(-b / (2 * a)) if a > 0 else float(x[i])


def fit_brake(runs, simulate, cfg, *, candidates=(3900., 7800., 15600.), grid=None):
    """Best brake-torque value for the measured full brakes.

    runs: list of {'t', 'v', 'brake' (arrays), 'pedal', 'v_end_mps', 'label'}; simulate(torque_Nm, profile, run) -> {'t', 'v', 'brake'} arrays of the
    replica brake phase started at the measured brake-onset speed (None = no replica available). Per candidate: rms of the speed-bin deceleration
    differences over all runs, bias (sim - measured), mean / peak decel. `grid`: torques of the continuous scan (parabola in log torque around the minimum)."""
    measured = []
    for r in runs:
        p = brake_profile(r['t'], r['v'], r['brake'], pedal=r['pedal'], v_end_mps=r['v_end_mps'], cfg=cfg)
        measured.append({'label': r.get('label', ''), 'pedal': r['pedal'], **{k: p[k] for k in ('t_on_s', 'v_on_mps', 'v_end_mps', 'duration_s', 'distance_m', 'peak_g', 'mean_g', 'bins')},
                         '_profile': p, '_run': r})
    out = {'measured': [{k: v for k, v in m.items() if not k.startswith('_')} for m in measured], 'candidates': [], 'best': None, 'replica': simulate is not None}
    if simulate is None:
        return out

    def evaluate(torque):
        diffs, rows = [], []
        for m in measured:
            sim = simulate(torque, m['_profile'], m['_run'])
            sp = brake_profile(sim['t'], sim['v'], sim['brake'], pedal=m['pedal'], v_end_mps=m['v_end_mps'], cfg=cfg)
            c = compare_bins(m['bins'], sp['bins'])
            rows.append({'label': m['label'], 'mean_g': sp['mean_g'], 'peak_g': sp['peak_g'], 'distance_m': sp['distance_m'], 'duration_s': sp['duration_s'], **c})
            if c['n_bins']:
                diffs.append(c)
        rms = float(np.sqrt(np.mean([c['rms_g'] ** 2 for c in diffs]))) if diffs else None
        bias = float(np.mean([c['bias_g'] for c in diffs])) if diffs else None
        return {'torque_Nm': float(torque), 'rms_g': rms, 'bias_g': bias, 'runs': rows}

    out['candidates'] = [evaluate(c) for c in candidates]
    scored = [c for c in out['candidates'] if c['rms_g'] is not None]
    if scored:
        order = sorted(scored, key=lambda c: c['rms_g'])
        mean_meas = float(np.mean([m['mean_g'] for m in measured if m['mean_g'] is not None])) if any(m['mean_g'] is not None for m in measured) else None
        out['best'] = {'torque_Nm': order[0]['torque_Nm'], 'rms_g': order[0]['rms_g'], 'bias_g': order[0]['bias_g'],
                       'error_pct_of_mean_decel': (100. * order[0]['rms_g'] / mean_meas) if mean_meas else None,
                       'runner_up_torque_Nm': order[1]['torque_Nm'] if len(order) > 1 else None,
                       'separation_g': (order[1]['rms_g'] - order[0]['rms_g']) if len(order) > 1 else None}
        out['best']['discriminates'] = bool(out['best']['separation_g'] is None or out['best']['separation_g'] >= cfg.discriminate_g)
    if grid is not None:
        scan = [evaluate(x) for x in grid]
        ok = [s for s in scan if s['rms_g'] is not None]
        out['scan'] = [{k: s[k] for k in ('torque_Nm', 'rms_g', 'bias_g')} for s in scan]
        if len(ok) >= 3:
            out['continuous_fit_Nm'] = float(math.exp(refine_minimum(np.log([s['torque_Nm'] for s in ok]), [s['rms_g'] for s in ok])))
    return out


def abs_suspected(kappa_front_max, cfg):
    """True if no front wheel ever slipped beyond cfg.abs_lock_kappa in a full brake: an ABS holds the slip ratio near its limit (F1MODELL electronics.ini
    [ABS] SLIP_RATIO_LIMIT 0.12); with the aid off the wheels lock. A heuristic, not a reading of the aid's state."""
    return kappa_front_max is not None and kappa_front_max <= cfg.abs_lock_kappa


# --- power -----------------------------------------------------------------------------------------------------------------------
def wot_segment(t, v, acc, brake, *, min_acc=.95, max_brake=.05, max_gap=2):
    """(first, last) index of the longest run of samples at full throttle and no brake (the acceleration phase); ValueError if there is none.
    Gaps of up to max_gap samples inside the run are bridged: AC's automatic gearbox cuts the throttle for about one sample (0.04 s) at every
    upshift (probe 29 Nov 2026), which would otherwise split the phase at the first shift."""
    t, v, acc, brake = (np.asarray(x, float) for x in (t, v, acc, brake))
    ok = (acc >= min_acc) & (brake <= max_brake)
    idx = np.flatnonzero(ok)
    if len(idx) < 5:
        raise ValueError('no full-throttle phase in the trace')
    best, a = None, int(idx[0])
    for prev, cur in zip(idx[:-1], idx[1:]):
        if cur - prev - 1 > max_gap or brake[prev + 1:cur].max(initial=0.) > max_brake:
            if best is None or prev - a > best[1] - best[0]:
                best = (a, int(prev))
            a = int(cur)
    if best is None or int(idx[-1]) - a > best[1] - best[0]:
        best = (a, int(idx[-1]))
    return best


def time_to_speeds(t, v, speeds_kmh):
    """{km/h: seconds from the first sample until the speed first reaches it (linear interpolation)}; None if never reached."""
    t, v = np.asarray(t, float), np.asarray(v, float) * 3.6
    out = {}
    for s in speeds_kmh:
        j = np.flatnonzero(v >= s)
        if not len(j):
            out[float(s)] = None
        elif j[0] == 0:
            out[float(s)] = 0.
        else:
            i = j[0]
            out[float(s)] = float(t[i - 1] - t[0] + (s - v[i - 1]) / (v[i] - v[i - 1]) * (t[i] - t[i - 1]))
    return out


def power_profile(t, v, gear=None, rpm=None, *, lo_kmh=100., hi_kmh=340., speeds=(150., 200., 250., 300., 330.)):
    """Acceleration [g] per speed bin of a full-throttle phase, time to speeds, top speed reached; with gear / rpm the speed of each upshift."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    a_g = local_slope(t, v) / G
    out = {'bins': speed_bins(v, a_g, lo_kmh, hi_kmh), 'time_to_kmh': time_to_speeds(t, v, speeds), 'top_kmh': float(v.max() * 3.6), 'duration_s': float(t[-1] - t[0]),
           'v_start_kmh': float(v[0] * 3.6)}
    if gear is not None:
        g = np.asarray(gear, float)
        up = np.flatnonzero(np.diff(g) > 0) + 1
        out['upshifts'] = [{'to_gear': float(g[i]), 'speed_kmh': float(v[i] * 3.6), 'rpm_before': float(np.asarray(rpm, float)[i - 1]) if rpm is not None else None} for i in up]
    return out


def fit_power(measured, variants, *, drag_k=None, mass_kg=None):
    """Best turbo variant. measured / variants[name]: power_profile dicts. Per variant: rms and bias of the acceleration bin means [g] over the shared bins,
    the ratio of the wheel force (m a + drag) measured / replica per bin when `drag_k` (0.5 rho Cd A [kg/m]) and `mass_kg` are given, and time to speeds."""
    rows = []
    for name, prof in variants.items():
        c = compare_bins(measured['bins'], prof['bins'])
        row = {'variant': name, **c, 'top_kmh': prof['top_kmh'], 'time_to_kmh': prof['time_to_kmh']}
        if drag_k is not None and mass_kg:
            mc, sc = dict(zip(measured['bins']['center_kmh'], measured['bins']['mean_g'])), dict(zip(prof['bins']['center_kmh'], prof['bins']['mean_g']))
            ratios = []
            for cen in sorted(set(mc) & set(sc)):
                v = cen / 3.6
                fm, fs = mass_kg * mc[cen] * G + drag_k * v * v, mass_kg * sc[cen] * G + drag_k * v * v
                if fs > 0:
                    ratios.append(fm / fs)
            row['force_ratio'] = float(np.mean(ratios)) if ratios else None
        rows.append(row)
    scored = sorted([r for r in rows if r['rms_g'] is not None], key=lambda r: r['rms_g'])
    best = None
    if scored:
        best = {'variant': scored[0]['variant'], 'rms_g': scored[0]['rms_g'], 'bias_g': scored[0]['bias_g'],
                'runner_up': scored[1]['variant'] if len(scored) > 1 else None,
                'separation_g': (scored[1]['rms_g'] - scored[0]['rms_g']) if len(scored) > 1 else None}
    return {'measured': {k: measured[k] for k in ('time_to_kmh', 'top_kmh', 'duration_s', 'v_start_kmh')}, 'variants': rows, 'best': best}
