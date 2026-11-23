"""Round-1 analysis helpers (spec §4, review A9, A10, A15-A17). Pure functions on job results (result.json dicts).

Noise model (A9): sigma_seed = pooled sd of J over the replicated C0 setups (R5 seeds 0-4, aero 0.40 / 0.60 seeds 0-2),
sum((n_i - 1) s_i^2) / sum(n_i - 1); only jobs with a J (status clean5 or partial) enter, and the dof are reported.
Paired differences (A10): d(p, s) = J(p, s) - J(R5 fine-tuned, s); sd_d = pooled sd of the paired differences of the
replicated aero setups (fallback sqrt(2) sigma_seed). 'Beats control' = d < -2 sd_d (clean5 only for the primary
table). Spearman CIs: percentile bootstrap over setups (fixed rng seed).
"""
import math
import numpy as np

BOOT_SEED = 0
N_BOOT = 4000


def pooled_sd(groups):
    """(pooled sd, dof) of lists of values (groups with n < 2 contribute nothing)."""
    num, dof = 0., 0
    for g in groups:
        g = [x for x in g if x is not None and np.isfinite(x)]
        if len(g) >= 2:
            num += (len(g) - 1) * float(np.var(g, ddof=1))
            dof += len(g) - 1
    return (math.sqrt(num / dof) if dof else math.nan), dof


def rankdata(x):
    from scipy.stats import rankdata as r
    return r(x)


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return math.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def spearman_ci(x, y, n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.05):
    """(rho, lo, hi, n): percentile bootstrap over pairs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = spearman(x, y)
    n = len(x)
    if n < 4 or not np.isfinite(rho):
        return rho, math.nan, math.nan, n
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        r = spearman(x[i], y[i])
        if np.isfinite(r):
            bs.append(r)
    lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return rho, float(lo), float(hi), n


def partial_spearman(x, y, z):
    """Spearman partial correlation of x and y given z (Pearson partial correlation of the ranks)."""
    if len(x) < 4:
        return math.nan
    rx, ry, rz = (rankdata(np.asarray(v, float)) for v in (x, y, z))
    r = np.corrcoef(np.vstack([rx, ry, rz]))
    rxy, rxz, ryz = r[0, 1], r[0, 2], r[1, 2]
    den = math.sqrt(max(1e-300, (1 - rxz ** 2) * (1 - ryz ** 2)))
    return float((rxy - rxz * ryz) / den)


def j_or_nan(r):
    j = r.get('J')
    return float(j) if j is not None and r.get('status') in ('clean5', 'partial') else math.nan


def j_of_list(flying):
    return float(np.mean(flying)) if flying else math.nan


def paired_d(results, control):
    """{job: d} with d = J(job) - J(control at the job's seed) (NaN if either is missing)."""
    out = {}
    for r in results:
        c = control.get(r['seed'])
        out[r['job']] = j_or_nan(r) - j_or_nan(c) if c is not None else math.nan
    return out


def selection_effect(r):
    """J_selected - J at the other snapshot (reporting episode), None if not fine-tuned or either J missing."""
    js = r.get('J_by_step') or {}
    if len(js) != 2:
        return None
    k = str(r['kept_step'])
    other = [s for s in js if s != k][0]
    a, b = js[k], js[other]
    if a is None or b is None:
        return None
    return float(a) - float(b)
