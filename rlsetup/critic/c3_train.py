"""C3 training of TD3 twins (spec 0c, C3_review_td3 C3-T1, C3-T5, C3-T7) on top of the C2 pieces.

Two seed streams per fit (C3-T1.1): `init_seeds[k]` initialise twin k; one `data_seed` drives the inner split salt,
the batch order, the guard draws and the action-smoothing noise, shared by both twins. Both twins see the same rows
(no bootstrap). Each twin has its own nuisance module (and later its own Barcelona head, W, scale, b). Loss = sum over
twins of (MSE + nuisance penalty + guard); one weight decay and one stopping epoch per pair, chosen on the summed
inner-validation MSE (C3-T1.3). The guard and the smoothing noise are drawn once per batch and applied to every twin,
so the joint loop equals separate fits with the same data stream (tested).

Action smoothing (C3-T5, "TD3-inspired"): eps ~ N(0, sigma^2) clipped to +-clip, p + eps clipped to [-1, 1], on the
critic's p in the regression term only (nuisance, guard source p, support and validation see clean p); its own
generator, so init, batch order and guard draws are bit-identical with it on and off.
`p_train`: a full-size (n, 15) array that replaces d.p for training (the placebo of C3-R17); test p stays real.
"""
from dataclasses import dataclass, replace
import copy
import numpy as np
import torch
from . import evaluate as _evaluate
from . import train as _train
from .c2_config import C2bConfig
from .c3_models import build_member, style_params, with_style
from .folds import inner_split
from .model import FullCritic
from .nuisance import NuisanceEncoder, NuisanceModule, design_tensors, ridge_backfit
from .train import (Fitted, _t, context, fit_track_scaler, refit_nuisance, refit_nuisance_ft, row_weights, seed_of,
                    style_inputs, style_pca_init, wmean)
from .style_transform import TrackStyleTransform


def set_barcelona(track: str):
    """The Barcelona track key of the B11 head and the 'barcelona' evaluation subset (C3: 0b.2 target layout)."""
    _train.BARCELONA = track
    _evaluate.BARCELONA = track


@dataclass(frozen=True)
class Smoothing:
    sigma: float = .2
    clip: float = .5


def _smooth(p, sm: Smoothing, gen):
    eps = torch.clamp(torch.randn(p.shape, generator=gen) * sm.sigma, -sm.clip, sm.clip)
    return torch.clamp(p + eps, -1., 1.)


def _guard_draw(P, Z, G, low, high, gcfg, gen, n_e_pool=0):
    """One guard draw shared by every twin: (pc, ps, z, g, e_index) on the corrupted rows outside the support, or None."""
    n = P.shape[0]
    idx = torch.randint(0, n, (gcfg.rows,), generator=gen)
    ps, zs, gs = P[idx], Z[idx], G[idx]
    mask = torch.rand(ps.shape, generator=gen) < gcfg.prob
    pc = torch.where(mask, torch.rand(ps.shape, generator=gen) * 2 - 1, ps)
    out = ((pc < low) | (pc > high)).any(dim=1)
    if not out.any():
        return None
    ei = torch.randint(0, n_e_pool, (int(out.sum()),), generator=gen) if n_e_pool else None
    return pc[out], ps[out], zs[out], gs[out], ei


def _guard_term(m, draw, gcfg, e=None):
    pc, ps, z, g, _ = draw
    delta = m.setup_sum(pc, z, g, e) - m.setup_sum(ps, z, g, e)
    return gcfg.weight * ((delta - gcfg.target_pct) ** 2).mean()


def pretrain_twins(d, train_rows, spec: dict, groups=None, cfg: C2bConfig = C2bConfig(), data_seed: int = 0,
                   init_seeds=(1, 2), guard: bool = True, smoke: bool = False, wd_grid=None, smoothing: Smoothing = None,
                   p_train=None, fixed_epochs: int = None, kind: str = 'critic3') -> list:
    """Critic 3 (or critic 2's pretrain, kind 'critic2_pre') as len(init_seeds) jointly trained twins on rows A.
    C2 B8 settings (Adam, batch 256, <= 500 epochs, patience 30, inner validation on 10 % of training cells,
    nuisance trained jointly from the closed-form init, guard on critic 3). `fixed_epochs`: run exactly that many
    epochs and keep the last state (the separability test). Returns a list of `train.Fitted`, one per twin."""
    pc = cfg.pretrain
    train_rows = np.asarray(train_rows)
    P_all = d.p if p_train is None else np.asarray(p_train, float)
    val = inner_split(d.cell_key[train_rows], pc.inner_frac, d.data_hash, f'pre|{data_seed}')
    fit_rows, val_rows = train_rows[~val], train_rows[val]
    if not len(fit_rows):
        raise ValueError('pretrain_twins: no fit rows')
    scaler = fit_track_scaler(d, train_rows)
    enc = NuisanceEncoder(cfg.nuisance).fit(d, fit_rows)
    x_fit, x_val = enc.encode(d, fit_rows), enc.encode(d, val_rows)
    y_fit, y_val = d.gap[fit_rows], d.gap[val_rows]
    w_fit, w_val = row_weights(d, fit_rows), row_weights(d, val_rows)     # C4 sample weights (None = C3, A6)
    b0 = float(np.mean(y_fit)) if w_fit is None else float(np.average(y_fit, weights=w_fit))
    init = ridge_backfit(x_fit, y_fit, w=w_fit, offset=np.full(len(y_fit), b0), iters=cfg.nuisance.backfit_iters,
                         tol=cfg.nuisance.backfit_tol)
    Tw = None if w_fit is None else _t(w_fit)
    Vw = None if w_val is None or not len(w_val) else _t(w_val)
    z_fit, g_fit = context(d, fit_rows, scaler)
    z_val, g_val = context(d, val_rows, scaler)
    low, high = P_all[train_rows].min(axis=0), P_all[train_rows].max(axis=0)
    Tp, Tz, Tg, Ty = _t(P_all[fit_rows]), _t(z_fit), _t(g_fit), _t(y_fit)
    Vp, Vz, Vg, Vy = _t(P_all[val_rows]), _t(z_val), _t(g_val), _t(y_val)
    cat_f, dense_f = design_tensors(x_fit)
    cat_v, dense_v = design_tensors(x_val)
    if fixed_epochs is not None:
        max_epochs, patience = int(fixed_epochs), 10 ** 9
    else:
        max_epochs, patience = (pc.smoke_epochs, pc.smoke_patience) if smoke else (pc.max_epochs, pc.patience)
    use_guard = guard and kind == 'critic3'
    lo_t, hi_t = _t(low), _t(high)
    K = len(init_seeds)
    best = None
    for wd in (pc.weight_decay_grid if wd_grid is None else tuple(wd_grid)):
        models = [build_member(spec, groups, len(d.games), seed=s) for s in init_seeds]
        nuis = [NuisanceModule(x_fit, init) for _ in range(K)]
        groups_opt = []
        for m, nu in zip(models, nuis):
            m.b.fill_(b0)
            if isinstance(m, FullCritic):
                frozen = (m.We, m.W)
            else:
                frozen = (m.W1e, m.W)
            for q in frozen:
                q.requires_grad_(False)
            heads = [q for q in m.parameters() if q.requires_grad and q.numel()]
            groups_opt += [{'params': heads, 'weight_decay': wd}, {'params': list(nu.parameters()), 'weight_decay': 0.}]
        opt = torch.optim.Adam(groups_opt, lr=pc.lr)
        gen = torch.Generator().manual_seed(int(data_seed))
        gen_noise = torch.Generator().manual_seed(seed_of('noise', data_seed))
        n = len(fit_rows)
        best_val, best_state, wait, best_epoch, epoch = np.inf, None, 0, 0, 0
        vals = []
        for epoch in range(1, max_epochs + 1):
            perm = torch.randperm(n, generator=gen)
            for k0 in range(0, n, pc.batch):
                bi = perm[k0:k0 + pc.batch]
                p_in = _smooth(Tp[bi], smoothing, gen_noise) if smoothing is not None else Tp[bi]
                draw = _guard_draw(Tp, Tz, Tg, lo_t, hi_t, cfg.guard, gen) if use_guard else None
                loss = 0.
                for m, nu in zip(models, nuis):
                    pred = m(p_in, Tz[bi], Tg[bi]) + nu({c: v[bi] for c, v in cat_f.items()}, dense_f[bi])
                    loss = loss + wmean((Ty[bi] - pred) ** 2, None if Tw is None else Tw[bi]) + nu.penalty() / n
                    if draw is not None:
                        loss = loss + _guard_term(m, draw, cfg.guard)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                v = [float(wmean((Vy - m(Vp, Vz, Vg) - nu(cat_v, dense_v)) ** 2, Vw)) if len(val_rows) else 0.
                     for m, nu in zip(models, nuis)]
            vals.append(v)
            tot = float(sum(v))
            if fixed_epochs is not None:
                best_val, best_epoch = tot, epoch
                best_state = [(copy.deepcopy(m.state_dict()), copy.deepcopy(nu.state_dict())) for m, nu in zip(models, nuis)]
                continue
            if tot < best_val - 1e-12:
                best_val, wait, best_epoch = tot, 0, epoch
                best_state = [(copy.deepcopy(m.state_dict()), copy.deepcopy(nu.state_dict())) for m, nu in zip(models, nuis)]
            else:
                wait += 1
                if wait >= patience:
                    break
        for (ms, ns), m, nu in zip(best_state, models, nuis):
            m.load_state_dict(ms)
            nu.load_state_dict(ns)
        if best is None or best_val < best[0]:
            best = (best_val, wd, models, nuis, epoch, best_epoch, vals[best_epoch - 1] if vals else [0.] * K)
    best_val, wd, models, nuis, epochs, best_epoch, per_twin = best
    out = []
    W_rows = _t(np.ones(len(fit_rows))) if w_fit is None else _t(w_fit)
    for k, (m, nu) in enumerate(zip(models, nuis)):
        with torch.no_grad():
            if kind == 'critic3':                   # C1-R5 centring (critic 3 only, as C2)
                m.centre_heads(Tp, Tz, Tg, w=W_rows)
            hsd = float(m.setup_sum(Tp, Tz, Tg).std())
        for q in m.parameters():
            q.requires_grad_(False)
        info = {'arch': spec, 'weight_decay': wd, 'inner_val_mse': float(per_twin[k]), 'inner_val_mse_sum': best_val,
                'epochs_run': epochs, 'best_epoch': best_epoch, 'head_sum_sd_pct': hsd, 'n_fit': int(len(fit_rows)),
                'n_inner_val': int(len(val_rows)), 'guard': use_guard, 'smoke': smoke, 'twin': k,
                'init_seed': int(init_seeds[k]), 'data_seed': int(data_seed),
                'smoothing': None if smoothing is None else {'sigma': smoothing.sigma, 'clip': smoothing.clip},
                'placebo': p_train is not None}
        f = Fitted(kind=kind, model=m, nuis=nu, encoder=enc, scaler=scaler, support=(low, high), info=info)
        out.append(refit_nuisance(f, d, train_rows, cfg) if p_train is None else _refit_placebo(f, d, train_rows, P_all, cfg))
    return out


def _refit_placebo(f, d, train_rows, P_all, cfg):
    """`refit_nuisance` with the critic evaluated at the permuted training p (placebo)."""
    d2 = copy.copy(d)
    d2.p = P_all
    return refit_nuisance(f, d2, train_rows, cfg)


def finetune_twins(d, train_rows, bases: list, cfg: C2bConfig = C2bConfig(), data_seed: int = 0, guard: bool = True,
                   smoke: bool = False, l2=None, level=None, s_head=None, mode: str = 'critic1',
                   smoothing: Smoothing = None, fixed_steps: int = None) -> list:
    """B9 (critic 1, bases = critic-3 twins) / B10 (critic 2, bases = critic2_pre twins) jointly for the twins:
    twin k copy-initialised from base twin k ([ARCH] 1; zero e-columns, W from PCA of the training s~), trainable
    (W, e-columns) only, inherited weights frozen; full batch Adam lr 3e-3, <= 2,000 steps, inner validation on 20 %
    of training persons, patience 100, L2 on (W, e-columns) from the grid; summed loss / validation over twins.
    `level` = B23 rung 2 (name, gamma, l2, alpha of m(s~)). `s_head`: the s~ fed to the heads (shuffle ablation)."""
    fc = cfg.finetune
    if level is not None:
        cfg = replace(cfg, nuisance=replace(cfg.nuisance, alpha_style=float(level[3])))
    train_rows = np.asarray(train_rows)
    style_tf = TrackStyleTransform(min_track_cells=5).fit(d.style_raw, d.track_key, train_rows)
    s_real, _ = style_inputs(d, train_rows, style_tf)
    s_h = s_real if s_head is None else np.asarray(s_head, float)
    val = inner_split(d.person[train_rows], fc.inner_frac, d.data_hash, f'ft|{data_seed}')
    fit_rows, val_rows = train_rows[~val], train_rows[val]
    enc = NuisanceEncoder(cfg.nuisance, style=True).fit(d, fit_rows)
    x_fit = enc.encode(d, fit_rows, s_tilde=s_real[~val])
    x_val = enc.encode(d, val_rows, s_tilde=s_real[val])
    scaler = bases[0].scaler
    z_fit, g_fit = context(d, fit_rows, scaler)
    z_val, g_val = context(d, val_rows, scaler)
    Tp, Tz, Tg, Ty, Ts = _t(d.p[fit_rows]), _t(z_fit), _t(g_fit), _t(d.gap[fit_rows]), _t(s_h[~val])
    Vp, Vz, Vg, Vy, Vs = _t(d.p[val_rows]), _t(z_val), _t(g_val), _t(d.gap[val_rows]), _t(s_h[val])
    w_fit, w_val = row_weights(d, fit_rows), row_weights(d, val_rows)     # C4 sample weights (None = C3, A6)
    Tw = None if w_fit is None else _t(w_fit)
    Vw = None if w_val is None or not len(w_val) else _t(w_val)
    cat_f, dense_f = design_tensors(x_fit)
    cat_v, dense_v = design_tensors(x_val)
    W_init = style_pca_init(s_h, fc.n_e)
    grid = (l2,) if l2 is not None else fc.l2_grid
    if level is not None:
        grid = (float(level[2]),)
    if fixed_steps is not None:
        max_steps, patience = int(fixed_steps), 10 ** 9
    else:
        max_steps, patience = (fc.smoke_steps if smoke else fc.max_steps), fc.patience
    low, high = bases[0].support
    lo_t, hi_t = _t(low), _t(high)
    use_guard = guard and bases[0].kind == 'critic3'
    best = None
    for lam in grid:
        models, nuis, e_par = [], [], []
        for b in bases:
            with torch.no_grad():
                j0 = b.model(Tp, Tz, Tg).double().numpy()
            init = ridge_backfit(x_fit, d.gap[fit_rows], w=w_fit, offset=j0, iters=cfg.nuisance.backfit_iters,
                                 tol=cfg.nuisance.backfit_tol)
            m = with_style(b.model, W_init, fc.n_e)
            if level is not None:
                m.e_gate.fill_(float(level[1]))
            for q in m.parameters():
                q.requires_grad_(False)
            ep = style_params(m)
            for q in ep:
                q.requires_grad_(True)
            models.append(m)
            nuis.append(NuisanceModule(x_fit, init))
            e_par.append(ep)
        opt = torch.optim.Adam([q for ep in e_par for q in ep] + [q for nu in nuis for q in nu.parameters()], lr=fc.lr)
        gen = torch.Generator().manual_seed(int(data_seed))
        gen_noise = torch.Generator().manual_seed(seed_of('noise', data_seed))
        best_val, best_state, wait, best_step, step = np.inf, None, 0, 0, 0
        n = len(fit_rows)
        for step in range(1, max_steps + 1):
            p_in = _smooth(Tp, smoothing, gen_noise) if smoothing is not None else Tp
            draw = _guard_draw(Tp, Tz, Tg, lo_t, hi_t, cfg.guard, gen, n_e_pool=n) if use_guard else None
            loss = 0.
            for m, nu, ep in zip(models, nuis, e_par):
                e = m.encode(Ts)
                pred = m(p_in, Tz, Tg, e=e) + nu(cat_f, dense_f)
                loss = loss + wmean((Ty - pred) ** 2, Tw) + nu.penalty() / n + lam * sum((q ** 2).sum() for q in ep)
                if draw is not None:
                    loss = loss + _guard_term(m, draw, cfg.guard, e=e[draw[4]])
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                v = float(sum(wmean((Vy - m(Vp, Vz, Vg, e=m.encode(Vs)) - nu(cat_v, dense_v)) ** 2, Vw)
                              for m, nu in zip(models, nuis))) if len(val_rows) else 0.
            if fixed_steps is not None or v < best_val - 1e-12:
                best_val, wait, best_step = v, 0, step
                best_state = [(copy.deepcopy(m.state_dict()), copy.deepcopy(nu.state_dict())) for m, nu in zip(models, nuis)]
            else:
                wait += 1
                if wait >= patience:
                    break
        for (ms, ns), m, nu in zip(best_state, models, nuis):
            m.load_state_dict(ms)
            nu.load_state_dict(ns)
        if best is None or best_val < best[0]:
            best = (best_val, lam, models, nuis, step, best_step)
    best_val, lam, models, nuis, steps, best_step = best
    out = []
    for k, (m, nu, b) in enumerate(zip(models, nuis, bases)):
        for q in m.parameters():
            q.requires_grad_(False)
        with torch.no_grad():
            e_tr = m.encode(_t(s_h))
            m.e_low.copy_(e_tr.min(0).values)
            m.e_high.copy_(e_tr.max(0).values)
        info = {'mode': mode, 'l2': lam, 'inner_val_mse_sum': best_val, 'steps_run': steps, 'best_step': best_step,
                'n_fit': int(len(fit_rows)), 'n_inner_val': int(len(val_rows)), 'smoke': smoke, 'guard': use_guard,
                'shuffled': s_head is not None, 'twin': k, 'data_seed': int(data_seed),
                'level': None if level is None else {'name': level[0], 'gamma': float(level[1]), 'l2': float(level[2]),
                                                     'alpha_m_s': float(level[3])},
                'e_gate': float(m.e_gate), 'W_norm': float(m.W.norm()),
                'e_cols_norm': float(style_params(m)[1].norm()),
                'smoothing': None if smoothing is None else {'sigma': smoothing.sigma, 'clip': smoothing.clip}}
        f = Fitted(kind=mode, model=m, nuis=nu, encoder=enc, scaler=scaler, style_tf=style_tf, support=b.support,
                   bcn=b.bcn, info=info, prior=b.prior)
        out.append(refit_nuisance_ft(f, d, train_rows, s_h, cfg))
    return out


def predict_twins(fits, d, rows, **kw) -> dict:
    """{'full', 'setup'} = twin means of `train.predict`; plus 'full_k' / 'setup_k' (k, n) per twin."""
    pr = [_train.predict(f, d, rows, **kw) for f in fits]
    return {'full': np.mean([p['full'] for p in pr], 0), 'setup': np.mean([p['setup'] for p in pr], 0),
            'full_k': np.stack([p['full'] for p in pr]), 'setup_k': np.stack([p['setup'] for p in pr]),
            'clipped_frac': float(np.mean([p['clipped_frac'] for p in pr]))}


__all__ = ['Smoothing', 'finetune_twins', 'predict_twins', 'pretrain_twins', 'set_barcelona']
