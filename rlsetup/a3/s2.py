"""A3 S2: sanity check of the best setups (docs/specs/A3_single_track_final.md §4; report only, PROJECT_CONTEXT §11 #4).

  bound table      per setup and knob: value, bounds, distance to the nearer bound (physical and in p units of
                   [-1, 1]); the applied OCD parameter changes vs the R6b native setup (setup_map.applied_diff) are
                   added by the runner.
  QSS attribution  per knob group, both directions (spec §1): 'add' = QSS(from + group of to) - QSS(from),
                   'remove' = QSS(to) - QSS(to with group back at from). Both are the group's share of
                   QSS(to) - QSS(from) [s]; negative = the group makes the lap faster.
  driven ablation  pert4 with one knob group put back at a reference value, K* = 10k (Ibrahim, S1), seeds 12-14
                   (9 jobs, frozen hashed manifest as S1): (a) camber at native 0/0, (b) front ride height 35 mm and
                   rake 50 mm (= native), (c) aero level and brake bias at lookup02's values. Each pairs by seed with
                   the S1 10k labels of pert4, lookup02 and native (same seeds, 10k snapshots).
Bounds are never changed here (Q6). Times [s]; knob units as ocd_lap.car_setup.KNOB (Hz, N m/rad, m, deg, share).
"""
import math
import numpy as np
from ..a2 import config as C
from ..a2.labels import LABEL_RULE
from . import s1

ROOT = C.OUT_ROOT.resolve() / 'a3_s2'
K_STAR = 10_000                      # Ibrahim, 25 Nov 2026 (spec §0b item (4))
SEEDS = (12, 13, 14)                 # the first three D-3 / R6b benchmark seeds: pert4, lookup02, native all have 10k labels
GROUP, TAG = 'a3s2', 'a3-s2'
CHECK_GROUP, CHECK_TAG = 'a3s2c', 'a3-s2-check'
REFERENCES = ('native', 'lookup02', 'pert4', 'direction_1p40', 'residual_actor')
KNOB_GROUPS = {'camber': ('camber_front_deg', 'camber_rear_deg'),
               'ride_height_rake': ('ride_height_front_m', 'rake_m'),
               'ride_height_front': ('ride_height_front_m',),
               'aero': ('aero_level', 'aero_front_share'),
               'brake_bias': ('brake_bias_front',),
               'springs_arb': ('ride_freq_front_hz', 'ride_freq_rear_hz', 'roll_stiffness_Nm_per_rad',
                               'roll_stiffness_front_share'),
               'toe': ('toe_front_deg', 'toe_rear_deg'),
               'diff': ('lsd_lock_drive', 'lsd_lock_coast')}
# name: (knobs set back, the setup they come from); spec §4 (a)-(c)
ABLATIONS = {'pert4_camber_native': (('camber_front_deg', 'camber_rear_deg'), 'native'),
             'pert4_height_rake_native': (('ride_height_front_m', 'rake_m'), 'native'),
             'pert4_aero_bias_lookup02': (('aero_level', 'brake_bias_front'), 'lookup02')}
SPEC_VALUES = {'pert4_camber_native': {'camber_front_deg': 0., 'camber_rear_deg': 0.},       # as written in §4
               'pert4_height_rake_native': {'ride_height_front_m': 0.035, 'rake_m': 0.05}}
BOUND_TOL = 1e-6                     # p units: a knob this close to +-1 is "at the bound"


def with_knobs(x, from_x, knobs, order):
    """x with `knobs` taken from from_x (physical vectors in `order`)."""
    y = np.array(x, float)
    for k in knobs:
        y[order.index(k)] = float(from_x[order.index(k)])
    return y


def ablation_setups(named, order):
    """{name: physical} of the three ablations; checks (a)/(b) against the values written in §4."""
    out = {}
    for name, (knobs, src) in ABLATIONS.items():
        y = with_knobs(named['pert4'], named[src], knobs, order)
        for k, v in SPEC_VALUES.get(name, {}).items():
            if abs(y[order.index(k)] - v) > 1e-12:
                raise ValueError(f'{name}: {k} = {y[order.index(k)]}, spec §4 says {v}')
        out[name] = y.tolist()
    return out


def ablation_specs(named, order, base, spec_fn, seeds=SEEDS):
    cfg = s1.scored_config(base, K_STAR, (K_STAR,))
    return [spec_fn(GROUP, n, x, seed, True, cfg,
                    {'rule': f'A3 S2 ablation: pert4 with {", ".join(ABLATIONS[n][0])} from {ABLATIONS[n][1]}',
                     'knobs': list(ABLATIONS[n][0]), 'from': ABLATIONS[n][1]}, TAG)
            for n, x in ablation_setups(named, order).items() for seed in seeds]


def check_specs(named, base, spec_fn, seed=SEEDS[0]):
    """One pert4 job fine-tuned for exactly K* steps: its label must equal the S1 10k-snapshot label of the 20k run
    (same seed; the learning rates are constant, so the first 10k steps do not depend on the run length)."""
    cfg = s1.scored_config(base, K_STAR, (K_STAR,))
    return [spec_fn(CHECK_GROUP, 'pert4', named['pert4'], seed, True, cfg,
                    {'rule': 'A3 S2 check: a K*-length job reproduces the 10k snapshot of a 20k job'}, CHECK_TAG)]


def protocol_of(base, protocol, named, order):
    return {'stage': 'A3 S2', 'spec': 'docs/specs/A3_single_track_final.md §4', 'driver': s1.pinned_driver(protocol),
            'label_rule': LABEL_RULE, 'base_config_sha256': s1.sha256_json(base), 'k_star': K_STAR, 'seeds': SEEDS,
            'ablations': {n: {'knobs': list(k), 'from': src, 'values': {kk: named[src][order.index(kk)] for kk in k}}
                          for n, (k, src) in ABLATIONS.items()},
            'pert4_physical': named['pert4']}


# --- report pieces ---------------------------------------------------------------------------------------------------
def bound_table(x, lo, hi, order):
    """Per knob: value, bounds, distance to the nearer bound (physical, p units) and whether it sits on it."""
    x, lo, hi = (np.asarray(v, float) for v in (x, lo, hi))
    p = 2. * (x - lo) / (hi - lo) - 1.
    out = []
    for i, k in enumerate(order):
        dl, dh = x[i] - lo[i], hi[i] - x[i]
        near = 'low' if dl <= dh else 'high'
        dp = 1. - abs(p[i])
        out.append({'knob': k, 'value': float(x[i]), 'low': float(lo[i]), 'high': float(hi[i]), 'p': float(p[i]),
                    'nearer_bound': near, 'distance': float(min(dl, dh)), 'distance_p': float(dp),
                    'at_bound': bool(dp <= BOUND_TOL)})
    return out


def attribution(x_from, x_to, qss_fn, order, groups=KNOB_GROUPS):
    """QSS attribution of QSS(to) - QSS(from) by knob group, both directions [s]. qss_fn(physical) -> QSS lap [s]."""
    q_from, q_to = float(qss_fn(np.asarray(x_from, float))), float(qss_fn(np.asarray(x_to, float)))
    out = {'qss_from_s': q_from, 'qss_to_s': q_to, 'total_s': q_to - q_from, 'groups': {}}
    for g, knobs in groups.items():
        add = float(qss_fn(with_knobs(x_from, x_to, knobs, order))) - q_from
        rem = q_to - float(qss_fn(with_knobs(x_to, x_from, knobs, order)))
        out['groups'][g] = {'knobs': list(knobs), 'add_s': add, 'remove_s': rem,
                            'range_s': [min(add, rem), max(add, rem)],
                            'changed': bool(any(x_from[order.index(k)] != x_to[order.index(k)] for k in knobs))}
    return out


def paired(a, b):
    """{seed: label} a and b, both reliable: mean of a - b over common seeds, sd, n, 95 % two-sided t interval."""
    from scipy.stats import t as student_t
    common = sorted(s for s in set(a) & set(b) if math.isfinite(a[s]) and math.isfinite(b[s]))
    d = [a[s] - b[s] for s in common]
    n = len(d)
    m = float(np.mean(d)) if n else math.nan
    sd = float(np.std(d, ddof=1)) if n > 1 else math.nan
    h = float(student_t.ppf(.975, n - 1) * sd / math.sqrt(n)) if n > 1 else math.nan
    return {'n': n, 'seeds': common, 'mean_s': m, 'sd_s': sd, 'ci95_s': [m - h, m + h], 'diffs_s': d}


def labels_by_seed(rows, setup, step=K_STAR):
    """{seed: mean7 (NaN if unreliable)} of `setup` at `step` from S1-style rows."""
    return {r['seed']: (r['mean7_s'] if r['reliable'] else math.nan) for r in rows
            if r['setup'] == setup and int(r['step']) == step}


def ablation_table(abl_rows, ref_rows, seeds=SEEDS):
    """Per ablation: labels by seed, mean, clean, and paired differences vs pert4, lookup02, native (S1 10k labels).
    'minus_pert4_s' > 0 = putting the group back costs time, i.e. that group carries part of pert4's gain."""
    refs = {n: {s: v for s, v in labels_by_seed(ref_rows, n).items() if s in seeds}
            for n in ('pert4', 'lookup02', 'native')}
    out = {'references': {n: {'labels_s': v, 'mean_s': float(np.nanmean(list(v.values()))) if v else math.nan}
                          for n, v in refs.items()}, 'ablations': {}}
    for name in ABLATIONS:
        lab = labels_by_seed(abl_rows, name)
        cl = [f"{r['n_clean']}/{r['attempts']}" for r in sorted(abl_rows, key=lambda r: r['seed'])
              if r['setup'] == name and int(r['step']) == K_STAR]
        vals = [v for v in lab.values() if math.isfinite(v)]
        out['ablations'][name] = {'labels_s': lab, 'clean': cl, 'n_reliable': len(vals),
                                  'mean_s': float(np.mean(vals)) if vals else math.nan,
                                  'minus_pert4': paired(lab, refs['pert4']),
                                  'minus_lookup02': paired(lab, refs['lookup02']),
                                  'minus_native': paired(lab, refs['native'])}
    return out
