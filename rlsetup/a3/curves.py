"""A3 S5-curve hooks (docs/specs/A3_single_track_final.md §7.2-§7.4), built from the S3/S4 run states.

  hand-over curve   H(m, r, n) for n in CURVE_BUDGETS by the rule of search.hand_over (in-search information only);
                    n = 48 is the final pick (an S5-final setup with seeds 900-909). QSS-CMA: n = 8 (H(8)) and 16 (pick).
  re-test list      every H(n), n < 48, on the fresh seeds 900-903; a setup within 0.02 (p) of an S5-final setup or
                    of a setup already listed is the same setup (one job set).
  reach rule B      on the fresh seeds of H: (1) reliable: all 4 labelled (4-seed setups) or <= 1 of 10 unlabelled
                    (S5-final setups); (2) mean paired g = label(lookup02) - label(H) >= the bar; (3) the lower end of
                    the two-sided 95 % paired-t interval of g > 0 (df = labelled pairs - 1). g > 0 = H faster.
  N_bar             the smallest n in G_m with B true for every n' >= n in G_m ("reached and stays reached");
                    None = not reached.
Bar: BAR_S = 0.40 s is Ibrahim's provisional value (spec §0 Q2); the value in the hashed S4 manifest is the one used.
"""
import math
import numpy as np
from . import search

CURVE_BUDGETS = (8, 16, 24, 32, 40)
FINAL_N = search.B
G_DRIVEN = (8, 16, 24, 32, 40, 48)
G_QSSCMA = (8, 16)
CURVE_SEEDS = (900, 901, 902, 903)
FINAL_SEEDS = search.S5_SEEDS
BAR_S = 0.40                         # provisional (spec §0 Q2); frozen in the S4 manifest
DELTA_S = 0.15                       # non-inferiority margin vs CMA-ES, provisional (spec §0 Q3)
CLAIM_MIN_REPEATS = 3                # 'fewer driven setups' claim: N_bar lower in >= 3 of 5 repeats (§0b (2))
CURVE_GROUP, CURVE_TAG = 'a3s5c', 'a3-s5-curve'


def handover_curve(evals, final_key, method):
    """[{'n', 'key', 'p', 'physical', 'in_search_mean_s'}] of one run; n = 48 (16 for QSS-CMA) = the final pick."""
    budgets, last = ((8,), 16) if method == 'qsscma' else (CURVE_BUDGETS, FINAL_N)
    out = []
    for n in budgets:
        h = search.hand_over(evals, n)
        out.append({'n': n, 'key': h and h['key'], 'p': h and h['p'], 'physical': h and h['physical'],
                    'in_search_mean_s': h and h['mean_s']})
    st = search.setup_stats(evals)
    f = st.get(final_key)
    out.append({'n': last, 'key': final_key, 'p': f and f['p'], 'physical': f and f['physical'],
                'in_search_mean_s': f and f['mean_s']})
    return out


def retest_setups(curves, s5_final_p, tol=search.DUP_TOL):
    """curves {(method, repeat): handover_curve}; s5_final_p: p of every S5-final setup. Returns (setups to re-test
    on the curve seeds [{'p', 'physical', 'uses'}], mapping {(method, repeat, n): ('final', i) or ('curve', i)})."""
    finals = [np.asarray(p, float) for p in s5_final_p]
    setups, mapping = [], {}
    for (m, r), pts in sorted(curves.items()):
        for pt in pts:
            if pt['p'] is None or pt['n'] == (16 if m == 'qsscma' else FINAL_N):
                continue
            p = np.asarray(pt['p'], float)
            dist_f = [np.linalg.norm(p - f) for f in finals]
            if dist_f and min(dist_f) < tol:
                mapping[(m, r, pt['n'])] = ('final', int(np.argmin(dist_f)))
                continue
            dist_c = [np.linalg.norm(p - np.asarray(s['p'])) for s in setups]
            if dist_c and min(dist_c) < tol:
                i = int(np.argmin(dist_c))
                setups[i]['uses'].append([m, r, pt['n']])
            else:
                i = len(setups)
                setups.append({'p': pt['p'], 'physical': pt['physical'], 'uses': [[m, r, pt['n']]]})
            mapping[(m, r, pt['n'])] = ('curve', i)
    return setups, mapping


def retest_specs(setups, config, spec_fn, seeds=CURVE_SEEDS):
    from ..a2.labels import setup_key
    return [spec_fn(CURVE_GROUP, f"x{setup_key(s['physical'])}", s['physical'], seed, True, config,
                    {'rule': 'A3 S5-curve: fresh re-test of a hand-over setup H(n)'}, CURVE_TAG)
            for s in setups for seed in seeds]


def reach(fresh_h, fresh_ref, bar_s=BAR_S):
    """B for one hand-over setup. fresh_h / fresh_ref: {seed: label [s] or None} on the same fresh seeds
    (4 = curve seeds, 10 = S5-final seeds). Returns {'reached', 'reliable', 'n_pairs', 'mean_g_s', 'ci95_s'}."""
    from scipy.stats import t as student_t
    seeds = sorted(fresh_h)
    n_missing = sum(fresh_h[s] is None for s in seeds)
    allowed = 1 if len(seeds) >= len(FINAL_SEEDS) else 0
    reliable = n_missing <= allowed
    g = [fresh_ref[s] - fresh_h[s] for s in seeds
         if fresh_h[s] is not None and fresh_ref.get(s) is not None]
    n = len(g)
    m = float(np.mean(g)) if n else math.nan
    if n > 1:
        h = float(student_t.ppf(.975, n - 1) * np.std(g, ddof=1) / math.sqrt(n))
        ci = [m - h, m + h]
    else:
        ci = [math.nan, math.nan]
    ok = bool(reliable and n > 1 and m >= bar_s and ci[0] > 0.)
    return {'reached': ok, 'reliable': reliable, 'n_missing': n_missing, 'n_pairs': n, 'mean_g_s': m, 'ci95_s': ci}


def n_bar(reached_by_n, grid):
    """'Reached and stays reached': the smallest n in grid with reached_by_n[n'] true for all n' >= n; None if not."""
    out = None
    for n in sorted(grid, reverse=True):
        if not reached_by_n.get(n, False):
            break
        out = n
    return out
