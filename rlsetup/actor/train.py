"""One A1 actor training job (spec D1, D3, D5-D8; review A1, A3-A5, A7).

Objective per step (gamma = 0 deterministic policy gradient on a frozen critic + BC anchor, D1):
    L = -lam * mean score(s, pi(s)) + w_bc * mean BC + kb_w * mean relu(-K_b/K_ref)^2 + lift_w * mean lift penalty
- score: Q1 or q_min of the frozen critic (D5) through `TwinScore` (the one scoring path, A4).
- BC: own-row = mean over the 15 knobs of (pi - p_data)^2 (TD3+BC); top-set = min over the row's top set of the same
  (D3, A3); w_bc = 1 (anchored and BC-only arms) or 0 (anchor-free arm).
- lam = alpha * D*_ref / (7.5 G) (A1): G = median over the training rows of |grad_p score(s, p_data)|_2 at own g^;
  7.5 = 15 / 2 from the BC mean; at the fixed point |pi - anchor| ~ alpha D*_ref. lam = 0 for BC-only.
- batch: half the rows at their own g^, the same rows again at uniform g^ (D7 / A5), same lam.
Nothing here updates the critic (its parameters are frozen and not in the optimiser; a test checks bit-identity).
"""
from dataclasses import asdict
import numpy as np
import torch
from .anchors import min_sq_dist
from .config import ActorConfig
from .model import Actor, penalties
from rlsetup.critic.knobs import knob_feasibility
from ocd_lap import aero_map
from .model import lift_cl


def grad_norm_median(score, S, bmask, P, mode, chunk: int = 4096) -> float:
    """G (A1): median over rows of |grad_p score(s, p)|_2."""
    out = []
    for i in range(0, len(P), chunk):
        g = score.grad(P[i:i + chunk], S[i:i + chunk], bmask[i:i + chunk], mode)
        out.append(np.linalg.norm(g, axis=1))
    return float(np.median(np.concatenate(out)))


def lam_of(alpha: float, dstar_ref: float, G: float) -> float:
    """A1: lam = alpha D*_ref / (7.5 G)."""
    return float(alpha * dstar_ref / (7.5 * G)) if alpha > 0 else 0.


def k_ref_of(P, car=None) -> float:
    """A7a: K_ref = median over the training rows of knob_feasibility(p_data) [N m/rad]."""
    return float(np.median(knob_feasibility(np.asarray(P, float)) if car is None else knob_feasibility(np.asarray(P, float), car)))


def box_edge_share(P, low, high, tol: float) -> float:
    w = np.maximum(np.asarray(high) - np.asarray(low), 1e-12)
    return float(((np.asarray(P) - low <= tol * w) | (high - np.asarray(P) <= tol * w)).mean())


def train_actor(score, S_own, S_uni, bmask, P_data, low, high, *, mode='q1', anchor='own', lam=0., bc_weight=1.,
                topsets=None, k_ref=1., cfg: ActorConfig = ActorConfig(), seed: int = 0, dstar_ref: float = 1.,
                steps: int = None, log_steps=None):
    """Train one actor. S_own / S_uni (n, d): the training rows' states at own / uniform g^; bmask (n,) Barcelona rows;
    P_data (n, 15); topsets = (sets (n_sets, K, 15), mask, idx_own (n,), idx_uni (n,)) for anchor 'top'.
    Returns (actor, log)."""
    torch.manual_seed(int(seed))
    steps = cfg.steps if steps is None else int(steps)
    log_steps = tuple(s for s in (log_steps or cfg.log_steps) if s <= steps) or (steps,)
    S_own, S_uni = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in (S_own, S_uni))
    Pd = torch.as_tensor(np.asarray(P_data), dtype=torch.float32)
    bm = np.asarray(bmask, bool)
    n = len(Pd)
    actor = Actor(S_own.shape[1], low, high, cfg.hidden, seed=seed)
    opt = torch.optim.Adam(actor.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(int(seed) + 1)
    if anchor == 'top':
        sets, smask, idx_own, idx_uni = (torch.as_tensor(topsets[0]), torch.as_tensor(topsets[1]),
                                         torch.as_tensor(topsets[2]), torch.as_tensor(topsets[3]))
    half = cfg.batch - int(round(cfg.batch * cfg.uniform_frac))
    log = {'lam': lam, 'bc_weight': bc_weight, 'k_ref': k_ref, 'dstar_ref': dstar_ref, 'mode': mode, 'anchor': anchor,
           'steps': steps, 'cfg': asdict(cfg), 'curve': []}
    for t in range(1, steps + 1):
        b = torch.randint(0, n, (half,), generator=gen)
        S = torch.cat([S_own[b], S_uni[b]])
        bb = np.concatenate([bm[b.numpy()], bm[b.numpy()]])
        pi = actor(S)
        sc = score.score(pi, S, bb, mode)
        loss = -lam * sc.mean() if lam else pi.sum() * 0.
        if bc_weight:
            if anchor == 'own':
                bc = ((pi - torch.cat([Pd[b], Pd[b]])) ** 2).mean(-1)
            else:
                ii = torch.cat([idx_own[b], idx_uni[b]])
                bc = min_sq_dist(pi, sets[ii], smask[ii])
            loss = loss + bc_weight * bc.mean()
        pk, pl = penalties(pi, k_ref, margin_m=cfg.lift_margin_m)
        loss = loss + cfg.kb_weight * pk.mean() + cfg.lift_weight * pl.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if t in log_steps:
            log['curve'].append(dict(step=t, loss=float(loss.detach()), score=float(sc.detach().mean()), **diagnose(
                actor, S_own, bm, Pd.numpy(), low, high, cfg, dstar_ref, k_ref)))
    return actor, log


@torch.no_grad()
def diagnose(actor, S, bmask, P_data, low, high, cfg, dstar_ref, k_ref):
    pi = actor(torch.as_tensor(S)).numpy().astype(float)
    disp = np.linalg.norm(pi - P_data, axis=1)
    kb = knob_feasibility(pi)
    cl = lift_cl(pi, cfg.lift_margin_m)
    return {'disp_median': float(np.median(disp)), 'disp_over_dstar_ref': float(np.median(disp) / dstar_ref),
            'box_edge_share': box_edge_share(pi, low, high, cfg.edge_tol),
            'kb_active': float((kb < 0).mean()), 'lift_active': float((cl > aero_map.CL_MAX).any(1).mean())}


__all__ = ['box_edge_share', 'diagnose', 'grad_norm_median', 'k_ref_of', 'lam_of', 'train_actor']
