"""A3 S4a: offline replay test of the selection aggregator (docs/specs/A3_single_track_final.md §6).

Folds: R5 forward folds k = 2, 3 (A2 R5 rounds: train on rounds < k, score the setups first driven in round k) and the
R6b leave-one-setup-out fold (S1/S2 jobs at K* = 10k; each setup is scored by a critic fitted without it, its QSS row
included). Arms: ensemble.ARMS. Metric per fold: top-3 regret = mean measured label of the arm's 3 best-scored setups
minus the mean of the 3 best measured setups [s] (>= 0, lower = better), then the Spearman of score vs measured label.
Rule (pre-registered): the default (mean - 1 std, 'lcb_1') stays unless an arm has a lower top-3 regret than the
default on both R5 folds and on the R6b fold. If several arms do, the one with the lowest mean regret over the three
folds is taken (ties: higher mean Spearman, then the ARMS order). Only the selection aggregator can change (Q9).
"""
import math
import numpy as np
from .ensemble import ARMS, DEFAULT_ARM

TOP = 3
RULE = ('default lcb_1 (mean - 1 std) unless an arm has lower top-3 regret than lcb_1 on both R5 forward folds and '
        'the R6b LOO fold; several: lowest mean regret, then higher mean Spearman, then ARMS order')


def top_regret(score, measured, k=TOP):
    """Mean measured [s] of the k lowest scores minus the mean of the k lowest measured (ties: first)."""
    score, measured = np.asarray(score, float), np.asarray(measured, float)
    pick = np.argsort(score, kind='stable')[:k]
    best = np.sort(measured)[:k]
    return float(measured[pick].mean() - best.mean())


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(spearmanr(a, b)[0])


def fold_table(scores, measured):
    """scores {arm: (n,)}; measured (n,) [s]. {arm: {'top3_regret_s', 'spearman', 'picks'}}."""
    return {a: {'top3_regret_s': top_regret(s, measured), 'spearman': spearman(s, measured),
                'picks': np.argsort(np.asarray(s, float), kind='stable')[:TOP].tolist()} for a, s in scores.items()}


def decide(folds, arms=ARMS, default=DEFAULT_ARM):
    """folds {name: fold_table}; the rule in the module docstring. Returns {'arm', 'beats_default_everywhere', ...}."""
    names = sorted(folds)
    reg = {a: [folds[f][a]['top3_regret_s'] for f in names] for a in arms}
    rho = {a: [folds[f][a]['spearman'] for f in names] for a in arms}
    better = [a for a in arms if a != default and all(r < d for r, d in zip(reg[a], reg[default]))]
    if better:
        order = {a: i for i, a in enumerate(arms)}
        arm = min(better, key=lambda a: (np.mean(reg[a]), -np.nanmean(rho[a]) if np.isfinite(rho[a]).any() else 0.,
                                         order[a]))
    else:
        arm = default
    return {'arm': arm, 'default': default, 'beats_default_everywhere': better, 'folds': names,
            'mean_regret_s': {a: float(np.mean(v)) for a, v in reg.items()},
            'mean_spearman': {a: float(np.nanmean(v)) if np.isfinite(v).any() else math.nan for a, v in rho.items()},
            'rule': RULE}
