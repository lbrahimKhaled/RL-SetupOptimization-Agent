"""Actor update in OCD (spec §4, review B11-B14). The state is fixed in A2 (Barcelona, median style, uniform flag), so
the actor is one output vector per (anchor, seed): p (15,) initialised at the A1 delivered median-style output of A1
seed `seed` (spec §4 'start from the A1 actor'), then anchored gradient ascent on the frozen critic (Adam on p,
clamped to [-1, 1] after every step; a tanh parametrisation stalls: the A1 outputs sit on box edges, e.g. front
ride height at its lower bound, where tanh' ~ 0).

Loss per row (B13 with the A1-review A1 calibration, see below; A1 D8 terms from the actor package):
    L = -lam * s(p) + mean_k (p_k - a_k)^2 + kb_w relu(-K_b / K_ref)^2 + lift_w lift penalty,
    lam = alpha * r / (7.5 G)   (A1 review A1 with r in place of D*: at the fixed point |p - a| ~ alpha r)
s(p) = -y_drv_hat(p) [% gap, higher = faster] of twin 0 (or the 3-number baseline score if the B9 gate failed);
G = median |grad_p s| over the anchors and n_tr samples in the trust region around each anchor;
a = the row's own anchor (BC to that anchor only, B13); K_ref = median K_b of the anchors (A1 A7a).
Why not B13's literal 'D4 (score / detached std, times alpha)': measured on the round-2 critic (sd_ref 0.68 %), every
alpha in {0.5, 1, 2.5, 5} ends 2.2-2.4 from its anchor (r = 0.3) and even alpha = 0.005 ends 0.33 away; the A1 review
(A1) found the same for D4 and replaced it by the gradient-norm lam, which is the only form in which B13's 'with r in
place of D*' has a meaning. sd_ref is still computed and logged.
alpha: the largest of ALPHAS whose median pre-projection distance to the nearest anchor is <= r (B13).
Projection (B12): into the ball of radius r around the nearest anchor, then the A1 D8 bisection toward the nearest
feasible anchor (feasibility = setup_map.feasibility on the R5 base: K_b, translator and lift warnings).
Anchors (B11): reliable driven setups (7 clean in <= 30, spec 0b.7), top 25 % by mean y_drv (at least 5); fill-ins:
the next setups by y_drv. Per anchor the best output over seeds by s; dedupe: >= DEDUPE from every kept proposal
and from every measured setup; 12 proposals, then 6 perturbations of the incumbent at radius r chosen by s.
Distances are Euclidean in normalised p (15 knobs).
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch


@dataclass(frozen=True)
class Actor2Config:
    r0: float = 0.3                          # B12 (C4 radius)
    r_bounds: tuple = (0.15, 0.6)            # B12
    r_up: float = 1.5                        # B12 (TuRBO)
    r_down: float = 0.5                      # B12
    alphas: tuple = (0.5, 1., 2.5, 5.)       # B13
    seeds: tuple = (0, 1)                    # B13
    lr: float = 1e-2                         # PLACEHOLDER
    steps: int = 1500                        # PLACEHOLDER
    kb_weight: float = 10.                   # A1 A7a
    lift_weight: float = 10.                 # A1 A7b
    lift_margin_m: float = 0.02              # A1 A7b
    bisect_halvings: int = 20                # A1 A7c
    top_frac: float = 0.25                   # B11
    top_min: int = 5                         # B11
    n_fill: int = 12                         # fill-in setups optimised beyond the anchors (PLACEHOLDER)
    n_proposals: int = 12                    # 0b.6
    n_perturb: int = 6                       # 0b.6
    dedupe: float = 0.1                      # B13
    n_tr: int = 64                           # trust-region samples per anchor for sd_ref (PLACEHOLDER)
    n_perturb_draws: int = 512               # candidate perturbations of the incumbent (PLACEHOLDER)
    rng_seed: int = 20261124


def next_radius(r, improved, cfg=Actor2Config()):
    return float(np.clip(r * (cfg.r_up if improved else cfg.r_down), *cfg.r_bounds))


def ball_project(P, A, r):
    """Rows of P moved into the ball of radius r around their nearest row of A. Returns (P', idx, d_pre)."""
    D = np.linalg.norm(P[:, None, :] - A[None, :, :], axis=-1)
    idx = D.argmin(1)
    d = D[np.arange(len(P)), idx]
    out = P.copy()
    far = d > r
    out[far] = A[idx[far]] + (P[far] - A[idx[far]]) * (r / d[far])[:, None]
    return np.clip(out, -1., 1.), idx, d


def sphere(rng, n, d, r):
    u = rng.normal(size=(n, d))
    return r * u / np.linalg.norm(u, axis=1, keepdims=True)


class Score:
    """s(P) = -y_drv_hat; kind 'mlp' (twin k of TwinCriticOCD) or 'base3' (a + b y_qss_hat(twin 0) + c dist)."""

    def __init__(self, tc, kind='mlp', base3=None, measured=None):
        self.tc, self.kind, self.w = tc, kind, base3
        self.M = None if measured is None else torch.as_tensor(np.asarray(measured), dtype=torch.float32)

    def y(self, P, k=0):
        yq, yd = self.tc(P, k)
        if self.kind == 'mlp':
            return yd
        dist = torch.cdist(P, self.M).min(1).values
        return self.w[0] + self.w[1] * yq + self.w[2] * dist

    def s(self, P, k=0):
        return -self.y(P, k)

    def np(self, P, k=0):
        with torch.no_grad():
            return self.y(torch.as_tensor(np.asarray(P, float), dtype=torch.float32), k).numpy().astype(float)


def grad_norm_median(score, P):
    """G: median over rows of |grad_p s(p)|_2 (twin 0)."""
    x = torch.as_tensor(np.asarray(P, float), dtype=torch.float32).requires_grad_(True)
    score.s(x).sum().backward()
    return float(np.median(np.linalg.norm(x.grad.numpy(), axis=1)))


def lam_of(alpha, r, G):
    return float(alpha * r / (7.5 * G))


def optimise(score, inits, anchors_bc, lam, k_ref, cfg):
    """Batched (rows independent): returns pre-projection P (n, 15)."""
    from . import critic_link
    critic_link.attach()
    from rlsetup.actor.model import penalties
    torch.manual_seed(0)
    p = torch.as_tensor(np.clip(inits, -1., 1.), dtype=torch.float32).requires_grad_(True)
    a = torch.as_tensor(anchors_bc, dtype=torch.float32)
    opt = torch.optim.Adam([p], lr=cfg.lr)
    for _ in range(cfg.steps):
        pk, pl = penalties(p, k_ref, margin_m=cfg.lift_margin_m)
        loss = (-lam * score.s(p) + ((p - a) ** 2).mean(1) + cfg.kb_weight * pk
                + cfg.lift_weight * pl).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            p.clamp_(-1., 1.)
    return p.detach().numpy().astype(float)


def rank_setups(stable):
    """Reliable setups (every seed with a label) sorted by mean y_drv (best first)."""
    return sorted([s for s in stable if s['n_reliable'] > 0 and s['all_reliable']], key=lambda s: s['y_drv'])


def update(score, stable, inits_by_seed, r, feasible_fn, measured_P, incumbent_p, cfg=Actor2Config(), log=print):
    """One actor update. stable: dataset.setup_table rows; inits_by_seed {seed: p (15,)}; feasible_fn(P) -> bool (n,);
    measured_P (m, 15) every driven setup. Returns (proposals, perturbations, info)."""
    from . import critic_link
    critic_link.attach()
    from rlsetup.actor.train import k_ref_of
    from rlsetup.actor.anchors import project
    ranked = rank_setups(stable)
    n_anchor = min(len(ranked), max(cfg.top_min, int(math.ceil(cfg.top_frac * len(ranked)))))
    use = ranked[:min(len(ranked), n_anchor + cfg.n_fill)]
    A = np.array([s['p'] for s in ranked[:n_anchor]], float)
    U = np.array([s['p'] for s in use], float)
    rng = np.random.default_rng(cfg.rng_seed)
    tr = np.clip(np.concatenate([A] + [a + sphere(rng, cfg.n_tr, A.shape[1], 1.) * rng.uniform(0, r, (cfg.n_tr, 1))
                                       for a in A]), -1, 1)
    sd_ref = float(np.std(-score.np(tr))) or 1.
    G = grad_norm_median(score, tr)
    k_ref = float(k_ref_of(A))
    rows = [(j, sd) for j in range(len(use)) for sd in cfg.seeds]
    inits = np.array([inits_by_seed[sd] for _, sd in rows], float)
    bc = np.array([U[j] for j, _ in rows], float)
    per_alpha = {}
    for al in cfg.alphas:
        P = optimise(score, inits, bc, lam_of(al, r, G), k_ref, cfg)
        _, _, d = ball_project(P, U, r)
        per_alpha[al] = (P, float(np.median(d)))
        log(f'alpha {al}: median pre-projection distance {np.median(d):.3f} (r {r:.3f})')
    ok = [al for al in cfg.alphas if per_alpha[al][1] <= r]
    alpha = max(ok) if ok else min(cfg.alphas)
    P_pre = per_alpha[alpha][0]
    P_ball, idx, d_pre = ball_project(P_pre, U, r)
    feas0 = feasible_fn(P_ball)
    P_proj, infeas, moved, skips = project(P_ball, U[None], np.ones((1, len(U)), bool), np.zeros(len(P_ball), int),
                                           feasible_fn, cfg.bisect_halvings)
    feas = feasible_fn(P_proj)
    s0 = -score.np(P_proj, 0)
    s1 = -score.np(P_proj, 1)
    cands = []
    for i, (j, sd) in enumerate(rows):
        cands.append({'anchor_rank': j, 'anchor': use[j]['name'], 'anchor_key': use[j]['setup_key'],
                      'is_fill': j >= n_anchor, 'seed': sd, 'p': P_proj[i].tolist(), 'p_pre': P_pre[i].tolist(),
                      'claim_y_drv': float(-s0[i]), 'claim_y_drv_twin1': float(-s1[i]),
                      'twin_gap': float(abs(s0[i] - s1[i])), 'd_pre_nearest': float(d_pre[i]),
                      'nearest': use[idx[i]]['name'], 'projection_active': bool(d_pre[i] > r),
                      'bisection_moved': float(moved[i]), 'feasible_before_bisection': bool(feas0[i]),
                      'feasible': bool(feas[i]),
                      'd_anchor': float(np.linalg.norm(P_proj[i] - U[j])),
                      'anchor_y_drv': use[j]['y_drv']})
    M = np.asarray(measured_P, float)
    kept = []

    def far(p, others):
        return all(np.linalg.norm(np.asarray(p) - np.asarray(q)) >= cfg.dedupe for q in others)
    for j in range(len(use)):
        best = [c for c in cands if c['anchor_rank'] == j and c['feasible']]
        if not best:
            continue
        c = max(best, key=lambda c: -c['claim_y_drv'])
        if far(c['p'], [k['p'] for k in kept]) and far(c['p'], M):
            kept.append(c)
        if len(kept) == cfg.n_proposals:
            break
    # perturbations of the incumbent at radius r (B14 standing candidate + 0b.6)
    x0 = np.asarray(incumbent_p, float)
    D = np.clip(x0 + sphere(rng, cfg.n_perturb_draws, len(x0), r), -1, 1)
    fz = feasible_fn(D)
    D = D[fz]
    sD = -score.np(D, 0)
    sD1 = -score.np(D, 1)
    pert = []
    for i in np.argsort(-sD, kind='stable'):
        if far(D[i], [k['p'] for k in kept + pert]) and far(D[i], M):
            pert.append({'p': D[i].tolist(), 'claim_y_drv': float(-sD[i]), 'claim_y_drv_twin1': float(-sD1[i]),
                         'twin_gap': float(abs(sD[i] - sD1[i])), 'radius': float(np.linalg.norm(D[i] - x0)),
                         'feasible': True})
        if len(pert) == cfg.n_perturb:
            break
    info = {'alpha': alpha, 'alpha_ok': ok, 'median_d_pre': {str(k): v[1] for k, v in per_alpha.items()},
            'r': r, 'sd_ref': sd_ref, 'G': G, 'lam': lam_of(alpha, r, G), 'k_ref': k_ref, 'n_ranked': len(ranked), 'n_anchor': n_anchor,
            'anchors': [s['name'] for s in ranked[:n_anchor]], 'fill': [s['name'] for s in use[n_anchor:]],
            'n_candidates': len(cands), 'n_feasible': int(feas.sum()),
            'projection_rate': float(np.mean(d_pre > r)), 'bisection_rate': float(np.mean(infeas)),
            'perturb_draws': cfg.n_perturb_draws, 'perturb_feasible': int(fz.sum()), 'candidates': cands,
            'config': asdict(cfg)}
    return kept, pert, info
