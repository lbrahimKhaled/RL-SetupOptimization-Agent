"""T3: the segment-response critic (spec 0.5 / section 3 T3, C3-R8, [ARCH] 2-3). Separate from T1 (no shared weights).

Two-tower bilinear model (C3-R8.1), per twin:
- setup tower a = A(p, e, z^, g^) in R^K (K = 16): Linear -> LayerNorm -> SiLU hidden layers, Linear(K);
- segment tower b_{s,f} = B(c_s, z^, g^) in R^K per target family f (f = 0: segment time, 1..6: responses);
- segment time contribution y^_s = <a, b_{s,0}> + mu_s + nuis * m~_s / M~ (lap nuisance apportioned, C3-R8.4);
- J_setup = <a, sum_s b_{s,0}> (independent of the segment count), lap prediction = J_setup + nuisance (B7);
- responses r^_{s,j} = <a, b_{s,j}> (targets standardised per (game, layout, segment) in fold, so their prior is 0).
Targets (C3-R8.2/3): y_s = 100 (t_s - m~_s) / M~, m~_s = in-fold median segment time of the (game, layout), M~ = the
row's B1 group median lap; responses mean / min / max speed, mean throttle, mean brake, mean |steer| (k_game).
Loss (C3-R8.4): L_lap / s2_lap + (1 / K_aux) sum_k L_k / s2_k over the K_aux = 7 segment tasks (masked entries
excluded); s2_lap, s2_time = in-fold nuisance-only residual variances, s2 of a standardised response = 1; the guard
(B12) acts on J_setup. A row whose (game group, layout) has no accepted aligned geometry gets c_s = [pos sin, pos cos,
0, ...] and trains through the lap loss only (C3-R8.5, counted). `aux=False` = lap loss only (the aux-off control).
`use_p=False` = the track-only ablation (p never enters A). Style (critic-1 analogue): zero e-columns + PCA W, the
setup-tower first layer extended (same rule as [ARCH] 1); `finetune_style` trains W and the e-columns only.
"""
from dataclasses import dataclass
import copy
import math
import numpy as np
import torch
from torch import nn
from .c3_config import GATE_GROUPS
from .folds import inner_split
from .model import N_P, N_S, N_Z
from .nuisance import NuisanceEncoder, NuisanceModule, design_tensors, ridge_backfit
from .train import _t, context, fit_track_scaler, seed_of, style_pca_init
from .style_transform import TrackStyleTransform

N_FAM = 7


class SegmentCritic(nn.Module):
    def __init__(self, n_ctx_feat: int = 7, n_g: int = 5, width: int = 64, depth: int = 1, seg_width: int = 32,
                 K: int = 16, n_e: int = 0, n_s: int = N_S, use_p: bool = True, seed: int = 0):
        super().__init__()
        self.cfg = dict(n_ctx_feat=n_ctx_feat, n_g=n_g, width=width, depth=depth, seg_width=seg_width, K=K, use_p=use_p)
        self.n_e, self.n_s, self.K, self.use_p = n_e, n_s, K, use_p
        gen = torch.Generator().manual_seed(int(seed))
        self.a_in = nn.Linear(N_P + N_Z + n_g, width)
        self.a_hid = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.a_ln = nn.ModuleList([nn.LayerNorm(width) for _ in range(depth)])
        self.a_out = nn.Linear(width, K)
        self.b_in = nn.Linear(n_ctx_feat + N_Z + n_g, seg_width)
        self.b_ln = nn.LayerNorm(seg_width)
        self.b_out = nn.Linear(seg_width, N_FAM * K)
        self.W1e = nn.Parameter(torch.zeros(width, n_e))
        self.W = nn.Parameter(torch.zeros(n_e, n_s))
        for name in ('b', ):
            self.register_buffer(name, torch.zeros(()))
        self.register_buffer('scale', torch.ones(()))
        self.register_buffer('e_low', torch.full((n_e,), -math.inf))
        self.register_buffer('e_high', torch.full((n_e,), math.inf))
        self.register_buffer('e_gate', torch.ones(()))
        with torch.no_grad():
            for lin in (self.a_in, *self.a_hid, self.a_out, self.b_in, self.b_out):
                bd = 1. / math.sqrt(lin.in_features)
                lin.weight.uniform_(-bd, bd, generator=gen)
                lin.bias.uniform_(-bd, bd, generator=gen)
            self.a_out.weight.mul_(.1)

    def encode(self, s, clip: bool = False):
        e = s @ self.W.T
        return torch.maximum(torch.minimum(e, self.e_high), self.e_low) if clip else e

    def setup_vec(self, p, z, g, e=None):
        x = torch.cat([p if self.use_p else torch.zeros_like(p), z, g], -1)
        pre = self.a_in(x)
        if self.n_e and e is not None:
            pre = pre + (self.e_gate * e) @ self.W1e.T
        h = nn.functional.silu(self.a_ln[0](pre))
        for i, lin in enumerate(self.a_hid):
            h = nn.functional.silu(self.a_ln[i + 1](lin(h)))
        return self.a_out(h)

    def seg_vecs(self, c, z, g):
        """c (..., S, F), z (..., 5), g (..., n_g) -> (..., S, N_FAM, K)."""
        S = c.shape[-2]
        x = torch.cat([c, z.unsqueeze(-2).expand(*z.shape[:-1], S, z.shape[-1]),
                       g.unsqueeze(-2).expand(*g.shape[:-1], S, g.shape[-1])], -1)
        return self.b_out(nn.functional.silu(self.b_ln(self.b_in(x)))).reshape(*c.shape[:-1], N_FAM, self.K)

    def lap_J(self, a, bsum0):
        return self.scale * (self.b + (a * bsum0).sum(-1))

    def forward(self, p, z, g, c, e=None):
        """J (...,) for rows with segment context c (..., S, F)."""
        return self.lap_J(self.setup_vec(p, z, g, e), self.seg_vecs(c, z, g)[..., 0, :].sum(-2))


@dataclass
class SegData:
    """In-fold segment inputs and targets of a set of rows (index into the build's rows)."""
    ctx: np.ndarray          # (n_ctx, S, F) standardised context per (group, layout) key
    row_ctx: np.ndarray      # (n_rows_all,) context index per data row, -1 none
    has_ctx: np.ndarray      # (n_ctx,) bool: accepted aligned geometry
    y_time: np.ndarray       # (n_rows_all, S) segment-time target, NaN masked / no telemetry
    resp: np.ndarray         # (n_rows_all, S, 6) standardised responses, NaN masked
    share: np.ndarray        # (n_rows_all, S) m~_s / M~ (nuisance apportioning)
    mu: np.ndarray           # (n_rows_all, S) segment prior mu_s
    keys: tuple = ()         # context keys '<gate group>|<layout>' (index of ctx)


def seg_inputs(d, train_rows, n_seg: int = 50) -> SegData:
    """Build the segment tables of every row from the build's lap arrays with in-fold statistics (training rows'
    laps only): m~_s, mu_s and the response standardisation per (game, layout, segment); context features
    standardised over the keys with geometry (pos sin / cos untouched)."""
    L = d.lap
    keys = [str(k) for k in L['ctx_keys']]
    C = L[f'seg{n_seg}_ctx'].astype(float)
    has = np.isfinite(C).all((1, 2))
    Cs = C.copy()
    geo = Cs[has][:, :, 2:]
    mu_c, sd_c = geo.reshape(-1, geo.shape[-1]).mean(0), geo.reshape(-1, geo.shape[-1]).std(0) + 1e-9
    Cs[:, :, 2:] = (Cs[:, :, 2:] - mu_c) / sd_c
    Cs[~has, :, 2:] = 0.
    Cs[~has, :, :2] = C[~has, :, :2] if np.isfinite(C[~has, :, :2]).all() else _pos(n_seg)
    n = d.n
    games = np.array(d.games, object)[d.game]
    row_key = np.array([f'{GATE_GROUPS[g]}|{t}' for g, t in zip(games, d.track_key)], object)
    idx = {k: i for i, k in enumerate(keys)}
    row_ctx = np.array([idx.get(k, -1) for k in row_key], int)
    lap_pos = {int(k): i for i, k in enumerate(L['lap_keys'])}
    T = L[f'seg{n_seg}_time']
    R = L[f'seg{n_seg}_resp']
    y = np.full((n, n_seg), np.nan)
    resp = np.full((n, n_seg, R.shape[-1]), np.nan)
    li = np.array([lap_pos.get(int(k), -1) if k >= 0 else -1 for k in d.exact_lap], int)
    ok = li >= 0
    t_rows = np.full((n, n_seg), np.nan)
    t_rows[ok] = T[li[ok]]
    r_rows = np.full((n, n_seg, R.shape[-1]), np.nan)
    r_rows[ok] = R[li[ok]]
    gl = np.array([f'{g}|{t}' for g, t in zip(games, d.track_key)], object)
    tr = np.asarray(train_rows)
    share, mu = np.full((n, n_seg), np.nan), np.zeros((n, n_seg))
    M = d.label_median_s
    for key in np.unique(gl):
        rows = np.flatnonzero(gl == key)
        trk = np.intersect1d(rows, tr)
        tt = t_rows[trk]
        if not np.isfinite(tt).any():
            share[rows] = 1. / n_seg
            continue
        with np.errstate(all='ignore'):
            m_s = np.nanmedian(tt, axis=0)
        m_s = np.where(np.isfinite(m_s), m_s, np.nanmedian(m_s))
        share[rows] = m_s[None, :] / M[rows, None]
        y[rows] = 100. * (t_rows[rows] - m_s[None, :]) / M[rows, None]
        with np.errstate(all='ignore'):
            mu_s = np.nanmean(y[trk], axis=0)
            rm = np.nanmean(r_rows[trk], axis=0)
            rs = np.nanstd(r_rows[trk], axis=0)
        mu[rows] = np.where(np.isfinite(mu_s), mu_s, 0.)
        rs = np.where(np.isfinite(rs) & (rs > 1e-9), rs, 1.)
        resp[rows] = (r_rows[rows] - np.where(np.isfinite(rm), rm, 0.)) / rs
    return SegData(ctx=Cs, row_ctx=row_ctx, has_ctx=has, y_time=y, resp=resp, share=share, mu=mu, keys=tuple(keys))


def _pos(n):
    ang = 2 * np.pi * (np.arange(n) + .5) / n
    return np.column_stack([np.sin(ang), np.cos(ang)])[None]


@dataclass
class SegFitted:
    model: SegmentCritic
    nuis: NuisanceModule
    encoder: NuisanceEncoder
    scaler: object
    seg: SegData
    style_tf: TrackStyleTransform = None
    support: tuple = None
    info: dict = None


def _ctx_tensor(seg: SegData, rows):
    """(n, S, F) context per row; rows without a key use the position-only context."""
    c = seg.ctx[np.maximum(seg.row_ctx[rows], 0)].copy()
    none = seg.row_ctx[rows] < 0
    if none.any():
        c[none] = 0.
        c[none, :, :2] = _pos(c.shape[1])[0]
    return _t(c)


def fit_segment_twins(d, train_rows, cfg, data_seed: int, init_seeds=(1, 2), width: int = 64, depth: int = 1,
                      aux: bool = True, use_p: bool = True, guard: bool = True, smoke: bool = False, p_train=None,
                      n_seg: int = 50, max_epochs: int = None) -> list:
    """Jointly trained TD3 twins of the style-off T3 on `train_rows` (C3-T1 rules: shared data stream, own nuisance)."""
    pc = cfg.pretrain
    tr = np.asarray(train_rows)
    P_all = d.p if p_train is None else np.asarray(p_train, float)
    seg = seg_inputs(d, tr, n_seg)
    val = inner_split(d.cell_key[tr], pc.inner_frac, d.data_hash, f'seg|{data_seed}')
    fit, vrows = tr[~val], tr[val]
    scaler = fit_track_scaler(d, tr)
    enc = NuisanceEncoder(cfg.nuisance).fit(d, fit)
    x_fit, x_val = enc.encode(d, fit), enc.encode(d, vrows)
    b0 = float(d.gap[fit].mean())
    init = ridge_backfit(x_fit, d.gap[fit], offset=np.full(len(fit), b0), iters=cfg.nuisance.backfit_iters,
                         tol=cfg.nuisance.backfit_tol)
    cat_f, dense_f = design_tensors(x_fit)
    cat_v, dense_v = design_tensors(x_val)
    with torch.no_grad():
        nu0 = NuisanceModule(x_fit, init)(cat_f, dense_f).double().numpy()
    res_lap = d.gap[fit] - b0 - nu0
    s2_lap = float(np.var(res_lap)) or 1.
    tele = np.isfinite(seg.y_time[fit]).any(1) & (seg.row_ctx[fit] >= 0)
    tele &= seg.has_ctx[np.maximum(seg.row_ctx[fit], 0)]
    yres = (seg.y_time[fit] - seg.mu[fit] - nu0[:, None] * seg.share[fit])[tele]
    s2_time = float(np.nanvar(yres)) if np.isfinite(yres).any() else 1.
    z_f, g_f = context(d, fit, scaler)
    z_v, g_v = context(d, vrows, scaler)
    T = dict(p=_t(P_all[fit]), z=_t(z_f), g=_t(g_f), y=_t(d.gap[fit]), c=_ctx_tensor(seg, fit),
             yt=_t(np.nan_to_num(seg.y_time[fit])), mt=_t(np.isfinite(seg.y_time[fit]) & tele[:, None]),
             r=_t(np.nan_to_num(seg.resp[fit])), mr=_t(np.isfinite(seg.resp[fit]) & tele[:, None, None]),
             mu=_t(seg.mu[fit]), sh=_t(np.nan_to_num(seg.share[fit], nan=1. / n_seg)))
    V = dict(p=_t(P_all[vrows]), z=_t(z_v), g=_t(g_v), y=_t(d.gap[vrows]), c=_ctx_tensor(seg, vrows))
    low, high = P_all[tr].min(0), P_all[tr].max(0)
    lo_t, hi_t = _t(low), _t(high)
    ep_max = max_epochs or (pc.smoke_epochs if smoke else pc.max_epochs)
    patience = pc.smoke_patience if smoke else pc.patience
    K = len(init_seeds)
    models = [SegmentCritic(seg.ctx.shape[-1], len(d.games), width, depth, use_p=use_p, seed=s) for s in init_seeds]
    nuis = [NuisanceModule(x_fit, init) for _ in range(K)]
    for m in models:
        m.b.fill_(b0)
        m.W1e.requires_grad_(False)
        m.W.requires_grad_(False)
    opt = torch.optim.Adam([q for m in models for q in m.parameters() if q.requires_grad] +
                           [q for nu in nuis for q in nu.parameters()], lr=pc.lr)
    gen = torch.Generator().manual_seed(int(data_seed))
    n = len(fit)
    tele_idx = torch.as_tensor(np.flatnonzero(tele))
    best, best_state, wait, best_epoch = np.inf, None, 0, 0
    for epoch in range(1, ep_max + 1):
        perm = torch.randperm(n, generator=gen)
        for k0 in range(0, n, pc.batch):
            bi = perm[k0:k0 + pc.batch]
            ti = tele_idx[torch.randint(0, len(tele_idx), (64,), generator=gen)] if (aux and len(tele_idx)) else None
            gd = None
            if guard:
                gi = torch.randint(0, n, (cfg.guard.rows,), generator=gen)
                mask = torch.rand((cfg.guard.rows, N_P), generator=gen) < cfg.guard.prob
                pcor = torch.where(mask, torch.rand((cfg.guard.rows, N_P), generator=gen) * 2 - 1, T['p'][gi])
                out = ((pcor < lo_t) | (pcor > hi_t)).any(1)
                gd = (gi[out], pcor[out]) if out.any() else None
            loss = 0.
            for m, nu in zip(models, nuis):
                bs = m.seg_vecs(T['c'][bi], T['z'][bi], T['g'][bi])
                a = m.setup_vec(T['p'][bi], T['z'][bi], T['g'][bi])
                nb = nu({c: v[bi] for c, v in cat_f.items()}, dense_f[bi])
                pred = m.lap_J(a, bs[..., 0, :].sum(-2)) + nb
                loss = loss + ((T['y'][bi] - pred) ** 2).mean() / s2_lap + nu.penalty() / n
                if ti is not None:
                    bt = m.seg_vecs(T['c'][ti], T['z'][ti], T['g'][ti])
                    at = m.setup_vec(T['p'][ti], T['z'][ti], T['g'][ti])
                    nt = nu({c: v[ti] for c, v in cat_f.items()}, dense_f[ti])
                    ys = (at[:, None, :] * bt[:, :, 0, :]).sum(-1) + T['mu'][ti] + nt[:, None] * T['sh'][ti]
                    mt = T['mt'][ti]
                    lt = (((T['yt'][ti] - ys) ** 2) * mt).sum() / mt.sum().clamp(min=1.) / s2_time
                    rp = (at[:, None, None, :] * bt[:, :, 1:, :]).sum(-1)
                    mr = T['mr'][ti]
                    lr_ = (((T['r'][ti] - rp) ** 2) * mr).sum((0, 1)) / mr.sum((0, 1)).clamp(min=1.)
                    loss = loss + (lt + lr_.sum()) / N_FAM
                if gd is not None:
                    gi_, pcor = gd
                    c_, z_, g_ = T['c'][gi_], T['z'][gi_], T['g'][gi_]
                    bsum = m.seg_vecs(c_, z_, g_)[..., 0, :].sum(-2)
                    delta = (m.setup_vec(pcor, z_, g_) * bsum).sum(-1) - (m.setup_vec(T['p'][gi_], z_, g_) * bsum).sum(-1)
                    loss = loss + cfg.guard.weight * ((delta - cfg.guard.target_pct) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = sum(float(((V['y'] - m(V['p'], V['z'], V['g'], V['c']) - nu(cat_v, dense_v)) ** 2).mean())
                    for m, nu in zip(models, nuis)) if len(vrows) else 0.
        if v < best - 1e-12:
            best, wait, best_epoch = v, 0, epoch
            best_state = [(copy.deepcopy(m.state_dict()), copy.deepcopy(nu.state_dict())) for m, nu in zip(models, nuis)]
        else:
            wait += 1
            if wait >= patience:
                break
    out = []
    for k, ((ms, ns), m, nu) in enumerate(zip(best_state, models, nuis)):
        m.load_state_dict(ms)
        nu.load_state_dict(ns)
        for q in m.parameters():
            q.requires_grad_(False)
        info = {'arch': {'t3': True, 'width': width, 'depth': depth, 'K': m.K, 'aux': aux, 'use_p': use_p, 'n_seg': n_seg},
                'best_epoch': best_epoch, 'epochs_run': epoch, 'inner_val_mse_sum': best, 's2_lap': s2_lap,
                's2_time': s2_time, 'n_fit': int(n), 'n_tele_fit': int(tele.sum()),
                'rows_without_context': int((seg.row_ctx[tr] < 0).sum() + (~seg.has_ctx[np.maximum(seg.row_ctx[tr], 0)]
                                                                         & (seg.row_ctx[tr] >= 0)).sum()),
                'twin': k, 'init_seed': int(init_seeds[k]), 'data_seed': int(data_seed), 'placebo': p_train is not None}
        out.append(_refit(SegFitted(m, nu, enc, scaler, seg, support=(low, high), info=info), d, tr, cfg, P_all))
    return out


def _refit(f: SegFitted, d, rows, cfg, P_all=None):
    """Closed-form nuisance refit on all training rows with the critic frozen (as C2 `refit_nuisance`), so the
    R2 gain / MAE compare with the nuisance-only baseline on the same rows."""
    rows = np.asarray(rows)
    s = _style(f, d, rows) if f.style_tf is not None else None
    enc = NuisanceEncoder(cfg.nuisance, style=s is not None).fit(d, rows)
    x = enc.encode(d, rows, s_tilde=s)
    z, g = context(d, rows, f.scaler)
    P = d.p if P_all is None else P_all
    with torch.no_grad():
        e = f.model.encode(_t(s), clip=True) if s is not None else None
        J = f.model(_t(P[rows]), _t(z), _t(g), _ctx_tensor(f.seg, rows), e=e).double().numpy()
    f.nuis, f.encoder = NuisanceModule(x, ridge_backfit(x, d.gap[rows], offset=J)), enc
    for q in f.nuis.parameters():
        q.requires_grad_(False)
    return f


def predict_segment(fits, d, rows, style: bool = False) -> dict:
    """{'full', 'setup' (twin means), 'setup_k', 'seg_time' (n, S), 'resp' (n, S, 6)} for rows."""
    rows = np.asarray(rows)
    outs = []
    for f in fits:
        z, g = context(d, rows, f.scaler)
        P, Z, G, Cc = _t(d.p[rows]), _t(z), _t(g), _ctx_tensor(f.seg, rows)
        x = f.encoder.encode(d, rows, s_tilde=(_style(f, d, rows) if f.style_tf is not None else None))
        cat, dense = design_tensors(x)
        with torch.no_grad():
            e = f.model.encode(_t(_style(f, d, rows)), clip=True) if f.style_tf is not None else None
            a = f.model.setup_vec(P, Z, G, e)
            bs = f.model.seg_vecs(Cc, Z, G)
            J = f.model.lap_J(a, bs[..., 0, :].sum(-2)).double().numpy()
            nu = f.nuis(cat, dense).double().numpy()
            ys = ((a[:, None, :] * bs[:, :, 0, :]).sum(-1)).double().numpy() + f.seg.mu[rows] + nu[:, None] * np.nan_to_num(f.seg.share[rows])
            rp = (a[:, None, None, :] * bs[:, :, 1:, :]).sum(-1).double().numpy()
        outs.append((J + nu, J, ys, rp))
    return {'full': np.mean([o[0] for o in outs], 0), 'setup': np.mean([o[1] for o in outs], 0),
            'setup_k': np.stack([o[1] for o in outs]), 'seg_time': np.mean([o[2] for o in outs], 0),
            'resp': np.mean([o[3] for o in outs], 0)}


def _style(f, d, rows):
    return f.style_tf.transform(d.style_raw[rows], d.track_key[rows])[0]


def finetune_segment_style(d, train_rows, bases: list, cfg, data_seed: int, smoke: bool = False) -> list:
    """Style-on T3 (critic-1 analogue): copy of each base twin with zero e-columns on the setup tower's first layer and
    W from PCA of the training s~; W and the e-columns trained on the exact rows (lap loss + exact-row nuisance with
    m(s~)), everything inherited frozen; full batch Adam lr 3e-3, inner validation on 20 % of persons, patience 100,
    L2 1e-3 on (W, e-columns) (the middle of the B9 grid; one value to bound cost, deviation)."""
    fc = cfg.finetune
    tr = np.asarray(train_rows)
    style_tf = TrackStyleTransform(min_track_cells=5).fit(d.style_raw, d.track_key, tr)
    s = style_tf.transform(d.style_raw[tr], d.track_key[tr])[0]
    val = inner_split(d.person[tr], fc.inner_frac, d.data_hash, f'segft|{data_seed}')
    fit, vr = tr[~val], tr[val]
    enc = NuisanceEncoder(cfg.nuisance, style=True).fit(d, fit)
    xf, xv = enc.encode(d, fit, s_tilde=s[~val]), enc.encode(d, vr, s_tilde=s[val])
    cf, df = design_tensors(xf)
    cv, dv = design_tensors(xv)
    W_init = style_pca_init(s, fc.n_e)
    out = []
    models, nuis = [], []
    for b in bases:
        m = SegmentCritic(**b.model.cfg, n_e=fc.n_e, seed=0)
        sd = {k: v for k, v in b.model.state_dict().items() if k not in ('W1e', 'W', 'e_low', 'e_high')}
        m.load_state_dict(sd, strict=False)
        with torch.no_grad():
            m.W1e.zero_()
            m.W.copy_(_t(W_init))
        for q in m.parameters():
            q.requires_grad_(False)
        m.W.requires_grad_(True)
        m.W1e.requires_grad_(True)
        z, g = context(d, fit, b.scaler)
        with torch.no_grad():
            j0 = m(_t(d.p[fit]), _t(z), _t(g), _ctx_tensor(b.seg, fit)).double().numpy()
        init = ridge_backfit(xf, d.gap[fit], offset=j0, iters=cfg.nuisance.backfit_iters, tol=cfg.nuisance.backfit_tol)
        models.append(m)
        nuis.append(NuisanceModule(xf, init))
    seg = bases[0].seg
    zf, gf = context(d, fit, bases[0].scaler)
    zv, gv = context(d, vr, bases[0].scaler)
    Tf = (_t(d.p[fit]), _t(zf), _t(gf), _ctx_tensor(seg, fit), _t(s[~val]), _t(d.gap[fit]))
    Tv = (_t(d.p[vr]), _t(zv), _t(gv), _ctx_tensor(seg, vr), _t(s[val]), _t(d.gap[vr]))
    opt = torch.optim.Adam([q for m in models for q in (m.W, m.W1e)] + [q for nu in nuis for q in nu.parameters()], lr=fc.lr)
    best, state, wait, best_step = np.inf, None, 0, 0
    for step in range(1, (fc.smoke_steps if smoke else fc.max_steps) + 1):
        loss = 0.
        for m, nu in zip(models, nuis):
            pred = m(*Tf[:4], e=m.encode(Tf[4])) + nu(cf, df)
            loss = loss + ((Tf[5] - pred) ** 2).mean() + nu.penalty() / len(fit) + 1e-3 * ((m.W ** 2).sum() + (m.W1e ** 2).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            v = sum(float(((Tv[5] - m(*Tv[:4], e=m.encode(Tv[4])) - nu(cv, dv)) ** 2).mean()) for m, nu in zip(models, nuis))
        if v < best - 1e-12:
            best, wait, best_step = v, 0, step
            state = [(copy.deepcopy(m.state_dict()), copy.deepcopy(nu.state_dict())) for m, nu in zip(models, nuis)]
        else:
            wait += 1
            if wait >= fc.patience:
                break
    for (ms, ns), m, nu, b in zip(state, models, nuis, bases):
        m.load_state_dict(ms)
        nu.load_state_dict(ns)
        with torch.no_grad():
            e = m.encode(_t(s))
            m.e_low.copy_(e.min(0).values)
            m.e_high.copy_(e.max(0).values)
        for q in m.parameters():
            q.requires_grad_(False)
        out.append(_refit(SegFitted(m, nu, enc, b.scaler, b.seg, style_tf=style_tf, support=b.support,
                                    info=dict(b.info, style=True, best_step=best_step)), d, tr, cfg))
    return out


class BoundSegment(nn.Module):
    """A SegmentCritic with the segment context of one (game group, layout) bound (C3 section 0c: the TD3 state is
    (s~, z, g); the context is a fixed function of the track, not of the state). forward(p, z, g, e) -> J."""

    def __init__(self, model: SegmentCritic, ctx):
        super().__init__()
        self.model = model
        self.n_e = model.n_e
        self.register_buffer('ctx', torch.as_tensor(np.asarray(ctx), dtype=torch.float32))

    def encode(self, s, clip: bool = False):
        return self.model.encode(s, clip=clip)

    def forward(self, p, z, g, e=None):
        c = self.ctx.expand(*p.shape[:-1], *self.ctx.shape)
        return self.model(p, z, g, c, e=e)


def segment_twin(fits: list, key: str):
    """TD3 critic interface (TwinCritic: forward(state, action) -> (q1, q2), Q1 = twin 0) of fitted T3 twins for the
    (game group, layout) context `key` ('<gate group>|<layout>'); a key without accepted geometry gets the
    position-only context (C3-R8.5). Each member is a deep copy (no shared parameter objects)."""
    from .c3_models import TwinCritic
    seg = fits[0].seg
    keys = list(getattr(seg, 'keys', []))
    i = keys.index(key) if key in keys else -1
    if i >= 0 and seg.has_ctx[i]:
        c = seg.ctx[i]
    else:
        c = np.zeros(seg.ctx.shape[1:])
        c[:, :2] = _pos(c.shape[0])[0]
    return TwinCritic([BoundSegment(copy.deepcopy(f.model), c) for f in fits])


__all__ = ['BoundSegment', 'N_FAM', 'SegData', 'SegFitted', 'SegmentCritic', 'finetune_segment_style',
           'fit_segment_twins', 'predict_segment', 'seg_inputs', 'segment_twin']
