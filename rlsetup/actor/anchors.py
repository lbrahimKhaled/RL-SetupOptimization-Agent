"""Anchors (spec D3, review A2/A3) and the inference projection (D8, A7c).

Pools come from the training half only (A2): the unique setups (p rounded to 1e-8) of the training rows per
(game, layout) cell and per layout across games.
Top set of a query (A3): the top ceil(25 %) of the pool by the arm's own critic score at the query's state, at least 5;
the pool is the query's (game, layout) cell; a cell with fewer than 5 unique setups is replaced by the layout across
games (scored at the query's own g^); if that has fewer than 5, all of it. Uniform-g^ queries (D7) use the layout across
games scored at uniform g^. Queries with the same pool and the same state share one ranking (rows without style).
A layout absent from the training half falls back to the game's pool (counted).
"""
import math
import numpy as np
import torch


def unique_setups(P) -> np.ndarray:
    return np.unique(np.round(np.asarray(P, float), 8), axis=0)


class Pools:
    """Unique training setups per cell 'g|layout', per layout and per game."""

    def __init__(self, P, game, layout):
        P, game, layout = np.asarray(P, float), np.asarray(game), np.asarray(layout, object)
        cell = np.array([f'{g}|{t}' for g, t in zip(game, layout)], object)
        self.cell = {k: unique_setups(P[cell == k]) for k in np.unique(cell)}
        self.layout = {k: unique_setups(P[layout == k]) for k in np.unique(layout)}
        self.game = {int(k): unique_setups(P[game == k]) for k in np.unique(game)}

    def pool(self, game, layout, uniform: bool, top_min: int):
        """(pool (n, 15), source) for one query."""
        if not uniform:
            c = self.cell.get(f'{game}|{layout}')
            if c is not None and len(c) >= top_min:
                return c, 'cell'
        lay = self.layout.get(layout)
        if lay is not None and len(lay):
            return lay, 'layout'
        return self.game[int(game)], 'game'


def top_k(n: int, frac: float, k_min: int) -> int:
    return min(n, max(int(math.ceil(frac * n)), k_min))


def build_topsets(score_fn, S, bmask, game, layout, uniform, pools: Pools, frac=.25, k_min=5):
    """Top sets of queries (rows). score_fn(P (m, 15), S (m, d), bmask (m,)) -> (m,) scores (higher = better).
    Returns (sets (n_sets, K, 15) float32, mask (n_sets, K) bool, idx (n_rows,) int, info)."""
    S = np.asarray(S, np.float32)
    n = len(S)
    keymap, sets, idx, src_count = {}, [], np.empty(n, int), {}
    for i in range(n):
        pool, src = pools.pool(game[i], layout[i], bool(uniform[i]), k_min)
        key = (src, int(game[i]) if src != 'layout' else -1, layout[i], bool(bmask[i]), S[i].tobytes())
        if key not in keymap:
            m = len(pool)
            sc = score_fn(pool, np.repeat(S[i:i + 1], m, 0), np.repeat(bool(bmask[i]), m))
            order = np.argsort(-sc, kind='stable')[:top_k(m, frac, k_min)]
            keymap[key] = len(sets)
            sets.append(pool[order])
            src_count[src] = src_count.get(src, 0) + 1
        idx[i] = keymap[key]
    K = max(len(s) for s in sets)
    arr = np.zeros((len(sets), K, sets[0].shape[1]), np.float32)
    mask = np.zeros((len(sets), K), bool)
    for j, s in enumerate(sets):
        arr[j, :len(s)], mask[j, :len(s)] = s, True
    sizes = mask.sum(1)
    return arr, mask, idx, {'n_sets': len(sets), 'K_max': int(K), 'set_size_median': float(np.median(sizes)),
                            'pool_source_counts': src_count}


def min_sq_dist(pi, sets, mask):
    """BC of the top-set anchor: min over the set of the mean (over knobs) squared distance. pi (b, 15) tensor;
    sets (b, K, 15) tensor; mask (b, K) bool tensor. Returns (b,)."""
    d2 = ((pi[:, None, :] - sets) ** 2).mean(-1)
    d2 = torch.where(mask, d2, torch.full_like(d2, float('inf')))
    return d2.min(1).values


def nearest_in_set(P, sets, mask, idx):
    """(n, 15): for each output, the nearest member of its top set."""
    out = np.empty_like(np.asarray(P, float))
    for i, p in enumerate(np.asarray(P, float)):
        s = sets[idx[i]][mask[idx[i]]]
        out[i] = s[np.argmin(((s - p) ** 2).sum(1))]
    return out


def project(P, sets, mask, idx, feasible_fn, halvings: int = 20):
    """D8 / A7c: an infeasible output is moved along the segment toward the nearest feasible member of its top set by
    bisection (`halvings` steps), always returning the feasible end. Returns (P_proj, infeasible_before (n,) bool,
    moved (n,) L2 distance, anchor_infeasible_skips (n,) int)."""
    P = np.asarray(P, float).copy()
    ok = feasible_fn(P)
    moved, skips = np.zeros(len(P)), np.zeros(len(P), int)
    for i in np.flatnonzero(~ok):
        s = sets[idx[i]][mask[idx[i]]].astype(float)
        order = np.argsort(((s - P[i]) ** 2).sum(1))
        a = None
        for j in order:
            if feasible_fn(s[j:j + 1])[0]:
                a = s[j]
                break
            skips[i] += 1
        if a is None:                                # no feasible member: stay (counted as infeasible after)
            continue
        lo, hi = 0., 1.                              # x(t) = P + t (a - P); feasible at t = 1
        for _ in range(halvings):
            mid = .5 * (lo + hi)
            if feasible_fn((P[i] + mid * (a - P[i]))[None])[0]:
                hi = mid
            else:
                lo = mid
        new = P[i] + hi * (a - P[i])
        moved[i] = float(np.linalg.norm(new - P[i]))
        P[i] = new
    return P, ~ok, moved, skips


__all__ = ['Pools', 'build_topsets', 'min_sq_dist', 'nearest_in_set', 'project', 'top_k', 'unique_setups']
