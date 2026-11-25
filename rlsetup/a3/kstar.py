"""K* decision rule of A3 S1 (docs/specs/A3_single_track_final.md §3, pre-registered; Ibrahim confirms, Q1) and the S1
acceptance gate (§2). Pure functions of label rows, so they run on synthetic data.

A row = one (setup, fine-tune seed, snapshot step K): {'setup', 'seed', 'step', 'reliable', 'mean7_s' (NaN if not
reliable), 'n_clean', 'attempts'} from labels.label7 (7 clean stochastic laps in at most 30; seconds).

Rule (spec §3, numbers below):
  label(s, K)      = mean over the seeds of setup s with a reliable label at K of mean7 [s] (lower = faster);
  clean rate(s, K) = sum n_clean / sum attempts over the seeds of s at K (label7 stops at 7 clean, so 7 / attempts
                     for a reliable seed and n_clean / 30 otherwise);
  K_best           = the K of the D-2 grid (5k ... 30k) with the lowest a1_median label ("its best K");
  K passes if (i) label(a1, K) - label(a1, K_best) <= 0.05 s, (ii) clean rate(s, K) >= 0.85 for every D-2 setup,
  (iii) Spearman(setup labels at K, setup labels at K_best) >= 0.8 over the D-2 setups labelled at both;
  K* = the smallest passing K in {10k, 20k} (both pass -> 10k); none passes -> None = stop and report.
Interpretation choices (flagged in the S1 handoff for the architect): K_best is the a1_median argmin over the whole
D-2 grid and is used for both (i) and (iii); the rule is evaluated on D-2 data only (the only data with every K).
Gate (§2 S1 acceptance): at K*, sd over seeds of the native control's mean7 (D-3) <= 0.30 s and its clean rate >= 0.85.
"""
import math
import numpy as np

RULE = ('a3-s1-kstar-v1: K* = min K in {10k, 20k} with (i) a1_median label within 0.05 s of its best K over the D-2 '
        'grid, (ii) clean rate >= 0.85 on every D-2 setup, (iii) Spearman(K, K_best) >= 0.8; none -> stop')
CANDIDATES = (10_000, 20_000)
A1 = 'a1_median_seed0'
TOL_A1_S = 0.05
MIN_CLEAN_RATE = 0.85
MIN_SPEARMAN = 0.8
GATE_SIGMA_S = 0.30
GATE_CLEAN_RATE = 0.85


def _rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):                      # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    """Spearman rank correlation (average ranks for ties); NaN for fewer than 3 points or a constant input."""
    if len(x) < 3:
        return math.nan
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def labels(rows):
    """{setup: {step: label [s] or NaN}} (mean over reliable seeds)."""
    by = {}
    for r in rows:
        by.setdefault(r['setup'], {}).setdefault(int(r['step']), []).append(r)
    return {s: {k: (float(np.mean([r['mean7_s'] for r in rs if r['reliable']]))
                    if any(r['reliable'] for r in rs) else math.nan) for k, rs in d.items()} for s, d in by.items()}


def clean_rates(rows):
    """{setup: {step: sum n_clean / sum attempts}}."""
    by = {}
    for r in rows:
        c = by.setdefault(r['setup'], {}).setdefault(int(r['step']), [0, 0])
        c[0] += int(r['n_clean'])
        c[1] += int(r['attempts'])
    return {s: {k: (c[0] / c[1] if c[1] else math.nan) for k, c in d.items()} for s, d in by.items()}


def decide(rows, candidates=CANDIDATES, a1=A1, tol_a1_s=TOL_A1_S, min_clean_rate=MIN_CLEAN_RATE,
           min_spearman=MIN_SPEARMAN):
    """Apply the K* rule to the D-2 rows. Returns {'k_star' (int or None), 'k_best', 'criteria' {K: {...}}, ...}."""
    lab, cr = labels(rows), clean_rates(rows)
    if a1 not in lab:
        raise ValueError(f'no rows for {a1}')
    setups = sorted(lab)
    grid = sorted({int(r['step']) for r in rows})
    a1_ok = {k: v for k, v in lab[a1].items() if np.isfinite(v)}
    k_best = min(a1_ok, key=lambda k: (a1_ok[k], k)) if a1_ok else None
    crit = {}
    for k in candidates:
        a1_k = lab[a1].get(k, math.nan)
        d_a1 = a1_k - a1_ok[k_best] if k_best is not None and np.isfinite(a1_k) else math.nan
        rates = {s: cr[s].get(k, math.nan) for s in setups}
        both = [s for s in setups if np.isfinite(lab[s].get(k, math.nan)) and k_best is not None
                and np.isfinite(lab[s].get(k_best, math.nan))]
        rho = (1.0 if k == k_best and len(both) >= 3 else
               spearman([lab[s][k] for s in both], [lab[s][k_best] for s in both]) if k_best is not None else math.nan)
        ok_i = bool(np.isfinite(d_a1) and d_a1 <= tol_a1_s)
        ok_ii = bool(all(np.isfinite(v) and v >= min_clean_rate for v in rates.values()))
        ok_iii = bool(np.isfinite(rho) and rho >= min_spearman)
        crit[k] = {'in_grid': k in grid, 'a1_label_s': a1_k, 'a1_minus_best_s': d_a1, 'i_a1_within_tol': ok_i,
                   'clean_rate': rates, 'min_clean_rate': min((v for v in rates.values() if np.isfinite(v)), default=math.nan),
                   'ii_clean_rate': ok_ii, 'spearman_vs_best': rho, 'spearman_n': len(both), 'iii_spearman': ok_iii,
                   'passes': ok_i and ok_ii and ok_iii}
    passing = [k for k in candidates if crit[k]['passes']]
    k_star = min(passing) if passing else None
    return {'rule': RULE, 'k_star': k_star, 'k_best': k_best, 'grid': grid, 'setups': setups, 'passing': passing,
            'criteria': crit, 'labels': lab, 'clean_rates': cr,
            'thresholds': {'tol_a1_s': tol_a1_s, 'min_clean_rate': min_clean_rate, 'min_spearman': min_spearman},
            'decision': (f'K* = {k_star // 1000}k' if k_star is not None else
                         'STOP: neither 10k nor 20k meets (i)-(iii); report to Ibrahim')}


def gate(native_rows, k, max_sigma_s=GATE_SIGMA_S, min_clean_rate=GATE_CLEAN_RATE):
    """S1 acceptance gate at K = k on the native control rows (D-3): sd over seeds (ddof 1) of the reliable mean7 values
    and the pooled clean rate."""
    rs = [r for r in native_rows if int(r['step']) == int(k)]
    vals = [r['mean7_s'] for r in rs if r['reliable']]
    sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else math.nan
    att = sum(int(r['attempts']) for r in rs)
    rate = sum(int(r['n_clean']) for r in rs) / att if att else math.nan
    ok = bool(np.isfinite(sd) and sd <= max_sigma_s and np.isfinite(rate) and rate >= min_clean_rate)
    return {'step': int(k), 'n_seeds': len(rs), 'n_reliable': len(vals), 'mean_s': float(np.mean(vals)) if vals else math.nan,
            'sigma_seed_s': sd, 'clean_rate': rate, 'max_sigma_s': max_sigma_s, 'min_clean_rate': min_clean_rate,
            'passes': ok}
