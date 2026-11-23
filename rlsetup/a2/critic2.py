"""Two-head OCD critic (spec §3, review B7-B10). Units: y_qss and y_drv in % gap (positive = slower than R5),
RMSE reported in s via the R5 QSS lap / the R5 control lap.

Model (B7): x = [p (15, [-1, 1]), z(q1(p))] (q1 = C3 critic 1 at the Barcelona target, median style, uniform flag,
z-scored with the training QSS rows' mean / sd; dropped in the 'no q1' arm); body 2 x 64 ReLU shared;
y_qss = head_qss(body); y_drv = y_qss + g(body) ('residual', primary) or g(body) ('free'); g one linear layer with
its own, stronger L2 weight decay. Loss = mean over QSS rows + w_drv * mean over driven rows (per-head means).
'drv_only' = the same MLP trained on driven rows only (no QSS head signal). Full-batch Adam; w_drv and the step count
picked by grouped CV (driven RMSE). Twins (B8): two copies, init seeds 0 / 1, each on its own group bootstrap of the
driven rows (QSS rows shared); twin 0 = Q1 (the actor's score).
CV (B9): 5 folds grouped by setup_key (driven setups dealt round-robin after a seeded shuffle, QSS-only setups
likewise), a held-out setup loses its QSS row as well. Forward CV: train on rounds < k, predict round k.
Baselines: constant; ridge on p; 3-number y_drv = a + b y_qss + c dist (dist = p-distance to the nearest other
reliable measured setup of the training data); GP with ARD on (p, y_qss) (numpy / scipy, type-II ML).
"""
from dataclasses import dataclass, asdict
import copy
import math
from pathlib import Path
import tempfile
import numpy as np
import torch
from torch import nn
from ..runs import replace_file


@dataclass(frozen=True)
class CriticConfig:
    hidden: int = 64                         # B7 / spec §3: 2 x 64
    lr: float = 3e-3                         # PLACEHOLDER
    wd_body: float = 1e-4                    # PLACEHOLDER
    wd_g: float = 1e-2                       # PLACEHOLDER (B7: stronger than the body)
    w_drv_grid: tuple = (1., 3., 10.)        # B7
    steps_grid: tuple = (500, 1000, 2000, 4000)    # PLACEHOLDER (CV picks)
    k_folds: int = 5                         # B9
    n_boot: int = 2000                       # bootstrap CI of the CV metrics
    ridge_alpha: float = 1.                  # PLACEHOLDER
    gp_restarts: int = 3                     # PLACEHOLDER
    seed: int = 0
    qss_r2_gate: float = 0.9                 # B10, applied to the QSS rows outside the space-filling sample (f): see
                                             # cv_report; the (f) rows alone are reported next to it


# --- the game prior as a differentiable feature --------------------------------------------------------------------
class GameQ1:
    """q1(P) of the C3 critic 1 (Barcelona target, median style, uniform flag), torch in -> torch out, frozen."""

    def __init__(self):
        from . import critic_link
        b = critic_link.bundle()
        tgt = critic_link.barcelona_target()
        self.crit = b.critic(tgt, None)
        for p in self.crit.parameters():
            p.requires_grad_(False)
        self.st = b.state(tgt, None, None)

    def __call__(self, P):
        return self.crit.Q1(self.st.expand(P.shape[0], self.st.shape[-1]), P).reshape(-1)


class TwoHead(nn.Module):
    def __init__(self, d_in, hidden, mode, seed):
        super().__init__()
        torch.manual_seed(int(seed))
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.qss = nn.Linear(hidden, 1)
        self.g = nn.Linear(hidden, 1)
        self.mode = mode

    def forward(self, x):
        h = self.body(x)
        yq = self.qss(h)[..., 0]
        g = self.g(h)[..., 0]
        return yq, (yq + g if self.mode == 'residual' else g)


class Features:
    """x = [p, z(q1)] (use_q1) or p; q1 standardised with fixed training stats."""

    def __init__(self, q1_train, use_q1):
        self.use_q1 = use_q1
        self.mu, self.sd = float(np.mean(q1_train)), float(np.std(q1_train) or 1.)

    def np(self, P, q1):
        P = np.asarray(P, float)
        return np.hstack([P, ((np.asarray(q1) - self.mu) / self.sd)[:, None]]) if self.use_q1 else P

    def torch(self, P, game_q1):
        return torch.cat([P, ((game_q1(P) - self.mu) / self.sd)[:, None]], 1) if self.use_q1 else P

    def to_dict(self):
        return {'use_q1': self.use_q1, 'mu': self.mu, 'sd': self.sd}


def fit_mlp(Xq, yq, Xd, yd, mode, w_drv, steps, cfg, seed):
    """Full-batch Adam. Returns {step: state_dict} at the steps in `steps` (sorted)."""
    torch.set_num_threads(1)
    m = TwoHead(Xq.shape[1] if len(Xq) else Xd.shape[1], cfg.hidden, 'free' if mode == 'drv_only' else mode, seed)
    opt = torch.optim.Adam([{'params': list(m.body.parameters()) + list(m.qss.parameters()), 'weight_decay': cfg.wd_body},
                            {'params': m.g.parameters(), 'weight_decay': cfg.wd_g}], lr=cfg.lr)
    Xq, yq, Xd, yd = (torch.as_tensor(np.asarray(a, float), dtype=torch.float32) for a in (Xq, yq, Xd, yd))
    out, steps = {}, sorted(steps)
    for t in range(1, steps[-1] + 1):
        loss = 0.
        if mode != 'drv_only' and len(Xq):
            loss = loss + ((m(Xq)[0] - yq) ** 2).mean()
        if len(Xd):
            loss = loss + w_drv * ((m(Xd)[1] - yd) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if t in steps:
            out[t] = copy.deepcopy(m.state_dict())
    return m, out


def predict(m, state, X):
    m.load_state_dict(state)
    with torch.no_grad():
        yq, yd = m(torch.as_tensor(np.asarray(X, float), dtype=torch.float32))
    return yq.numpy().astype(float), yd.numpy().astype(float)


# --- folds and metrics ----------------------------------------------------------------------------------------------
def folds(drv_keys, qss_keys, k, seed):
    """{setup_key: fold}: driven setups dealt round-robin after a seeded shuffle, then the QSS-only setups."""
    rng = np.random.default_rng(seed)
    d = sorted(set(drv_keys))
    q = sorted(set(qss_keys) - set(d))
    out = {}
    for keys in (d, q):
        keys = [keys[i] for i in rng.permutation(len(keys))]
        out.update({key: i % k for i, key in enumerate(keys)})
    return out


def _metrics(y, yh, scale):
    from scipy.stats import spearmanr
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1. - float(np.sum((y - yh) ** 2)) / ss if ss > 0 else math.nan
    rho = float(spearmanr(y, yh)[0]) if len(y) > 2 and np.std(yh) > 0 else math.nan
    return r2, rho, float(np.sqrt(np.mean((y - yh) ** 2))) * scale


def metrics(y, yh, scale, n_boot=2000, seed=0):
    """{'n', 'r2', 'spearman', 'rmse_s'} with 95 % bootstrap CIs (rows resampled)."""
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    r2, rho, rmse = _metrics(y, yh, scale)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        bs.append(_metrics(y[i], yh[i], scale))
    bs = np.array(bs, float)
    ci = lambda j: [float(np.nanpercentile(bs[:, j], 2.5)), float(np.nanpercentile(bs[:, j], 97.5))]   # noqa: E731
    return {'n': int(len(y)), 'r2': r2, 'r2_ci': ci(0), 'spearman': rho, 'spearman_ci': ci(1), 'rmse_s': rmse,
            'rmse_s_ci': ci(2)}


# --- baselines ------------------------------------------------------------------------------------------------------
def ridge_fit(X, y, alpha):
    X1 = np.hstack([np.ones((len(X), 1)), X])
    R = alpha * np.eye(X1.shape[1])
    R[0, 0] = 0.
    return np.linalg.solve(X1.T @ X1 + R, X1.T @ y)


def ridge_pred(w, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ w


def nearest_dist(P, ref_P, ref_keys=None, own_keys=None):
    """p-distance of each row of P to the nearest row of ref_P (other setup_key than its own, if keys are given)."""
    P, R = np.asarray(P, float), np.asarray(ref_P, float)
    D = np.sqrt(((P[:, None, :] - R[None, :, :]) ** 2).sum(-1))
    if own_keys is not None:
        D[np.asarray(own_keys)[:, None] == np.asarray(ref_keys)[None, :]] = np.inf
    return D.min(1)


def base3_fit(yq, dist, y):
    return np.linalg.lstsq(np.stack([np.ones(len(y)), yq, dist], 1), y, rcond=None)[0]


def base3_pred(w, yq, dist):
    return w[0] + w[1] * np.asarray(yq) + w[2] * np.asarray(dist)


class GP:
    """Zero-mean GP on centred y, RBF kernel with ARD length scales, type-II ML (L-BFGS-B, a few restarts)."""

    def fit(self, X, y, restarts=3, seed=0):
        from scipy.optimize import minimize
        self.X, self.mu = np.asarray(X, float), float(np.mean(y))
        self.y = np.asarray(y, float) - self.mu
        d = self.X.shape[1]
        rng = np.random.default_rng(seed)
        best = None
        for r in range(restarts):
            th0 = np.concatenate([np.log(np.full(d, 1.) * (1. if r == 0 else rng.uniform(.3, 3.))),
                                  [np.log(np.var(self.y) + 1e-6), np.log(.1 * np.var(self.y) + 1e-6)]])
            res = minimize(self._nll, th0, method='L-BFGS-B', bounds=[(-4, 4)] * d + [(-10, 6), (-12, 4)])
            if best is None or res.fun < best.fun:
                best = res
        self.th = best.x
        K = self._k(self.X, self.X) + np.exp(self.th[-1]) * np.eye(len(self.X))
        self.L = np.linalg.cholesky(K + 1e-9 * np.eye(len(K)))
        self.a = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))
        return self

    def _k(self, A, B, th=None):
        th = self.th if th is None else th
        ls = np.exp(th[:A.shape[1]])
        D = (((A[:, None, :] - B[None, :, :]) / ls) ** 2).sum(-1)
        return np.exp(th[A.shape[1]]) * np.exp(-.5 * D)

    def _nll(self, th):
        K = self._k(self.X, self.X, th) + (np.exp(th[-1]) + 1e-9) * np.eye(len(self.X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L.T, np.linalg.solve(L, self.y))
        return float(.5 * self.y @ a + np.log(np.diag(L)).sum())

    def predict(self, X):
        return self.mu + self._k(np.asarray(X, float), self.X) @ self.a


# --- CV of all arms -------------------------------------------------------------------------------------------------
MLP_ARMS = {'residual': ('residual', True), 'free': ('free', True), 'residual_noq1': ('residual', False),
            'drv_only': ('drv_only', True)}


def _arrays(Q, D):
    Pq = np.array([r['p'] for r in Q], float)
    Pd = np.array([r['p'] for r in D], float)
    return (Pq, np.array([r['y_qss'] for r in Q]), np.array([r['q1'] for r in Q]),
            Pd, np.array([r['y_drv'] for r in D]), np.array([r['q1'] for r in D]), np.array([r['y_qss'] for r in D]))


def mlp_cv(Q, D, fold_of, arm, cfg):
    """Held-out predictions per (w_drv, steps): driven head on D, then QSS head on Q and on D."""
    mode, use_q1 = MLP_ARMS[arm]
    Pq, yq, q1q, Pd, yd, q1d, _ = _arrays(Q, D)
    fq = np.array([fold_of[r['setup_key']] for r in Q])
    fd = np.array([fold_of[r['setup_key']] for r in D])
    ws = (1.,) if mode == 'drv_only' else cfg.w_drv_grid
    out = {(w, s): (np.full(len(D), np.nan), np.full(len(Q), np.nan), np.full(len(D), np.nan))
           for w in ws for s in cfg.steps_grid}
    for f in range(cfg.k_folds):
        tq, td = fq != f, fd != f
        feat = Features(q1q[tq], use_q1)
        for w in ws:
            m, snaps = fit_mlp(feat.np(Pq[tq], q1q[tq]), yq[tq], feat.np(Pd[td], q1d[td]), yd[td], mode, w,
                               cfg.steps_grid, cfg, cfg.seed)
            for s, st in snaps.items():
                yqdh, ydh = predict(m, st, feat.np(Pd[~td], q1d[~td]))
                yqh, _ = predict(m, st, feat.np(Pq[~tq], q1q[~tq]))
                out[(w, s)][0][~td] = ydh
                out[(w, s)][1][~tq] = yqh
                out[(w, s)][2][~td] = yqdh
    return out


def baseline_cv(Q, D, fold_of, cfg, fitted_qss=None):
    """Held-out driven predictions. The deployed base3 arm uses out-of-fold QSS-head predictions."""
    _, _, _, Pd, yd, _, yqd = _arrays(Q, D)
    keys = np.array([r['setup_key'] for r in D])
    fd = np.array([fold_of[k] for k in keys])
    out = {k: np.full(len(D), np.nan) for k in ('constant', 'ridge', 'base3', 'gp_ard')}
    if fitted_qss is not None:
        out['base3_deployed'] = np.full(len(D), np.nan)
    for f in range(cfg.k_folds):
        tr, te = fd != f, fd == f
        if not te.any():
            continue
        out['constant'][te] = yd[tr].mean()
        out['ridge'][te] = ridge_pred(ridge_fit(Pd[tr], yd[tr], cfg.ridge_alpha), Pd[te])
        dtr = nearest_dist(Pd[tr], Pd[tr], keys[tr], keys[tr])
        w = base3_fit(yqd[tr], dtr, yd[tr])
        dte = nearest_dist(Pd[te], Pd[tr])
        out['base3'][te] = base3_pred(w, yqd[te], dte)
        if fitted_qss is not None:
            out['base3_deployed'][te] = base3_pred(w, fitted_qss[te], dte)
        sq = float(np.std(yqd[tr]) or 1.)
        gp = GP().fit(np.hstack([Pd[tr], yqd[tr, None] / sq]), yd[tr], cfg.gp_restarts, cfg.seed)
        out['gp_ard'][te] = gp.predict(np.hstack([Pd[te], yqd[te, None] / sq]))
    return out


def cv_report(Q, D, cfg, scale_drv, scale_qss, arms=tuple(MLP_ARMS)):
    """Grouped K-fold CV of every arm. Returns (report dict, chosen (w, steps) per MLP arm)."""
    fold_of = folds([r['setup_key'] for r in D], [r['setup_key'] for r in Q], cfg.k_folds, cfg.seed)
    yd = np.array([r['y_drv'] for r in D])
    yq = np.array([r['y_qss'] for r in Q])
    near = np.array([r.get('part') != 'f' for r in Q])       # B10 gate scope: all but the space-filling sample (f)
    rep, chosen = {'n_qss_rows': len(Q), 'n_drv_rows': len(D), 'n_drv_setups': len({r['setup_key'] for r in D}),
                   'k_folds': cfg.k_folds, 'arms': {}}, {}
    fitted_qss = None
    for arm in arms:
        pr = mlp_cv(Q, D, fold_of, arm, cfg)
        grid = {f'w{w:g}_s{s}': float(np.sqrt(np.mean((pr[(w, s)][0] - yd) ** 2))) * scale_drv for (w, s) in pr}
        (w, s) = min(pr, key=lambda k: np.mean((pr[k][0] - yd) ** 2))
        chosen[arm] = (w, s)
        e = {'chosen': {'w_drv': w, 'steps': s}, 'grid_rmse_drv_s': grid,
             'drv': metrics(yd, pr[(w, s)][0], scale_drv, cfg.n_boot, cfg.seed)}
        if MLP_ARMS[arm][0] != 'drv_only':
            e['qss'] = metrics(yq, pr[(w, s)][1], scale_qss, cfg.n_boot, cfg.seed)
            e['qss_actor_region'] = metrics(yq[near], pr[(w, s)][1][near], scale_qss, cfg.n_boot, cfg.seed)
            e['qss_space_fill'] = metrics(yq[~near], pr[(w, s)][1][~near], scale_qss, cfg.n_boot, cfg.seed)
        if arm == 'residual':
            fitted_qss = pr[(w, s)][2]
        rep['arms'][arm] = e
    for name, yh in baseline_cv(Q, D, fold_of, cfg, fitted_qss).items():
        rep['arms'][name] = {'drv': metrics(yd, yh, scale_drv, cfg.n_boot, cfg.seed)}
    rep['note'] = ('w_drv and steps are picked on the same CV folds that report the metrics (slightly optimistic for '
                   'the MLP arms)')
    return rep, chosen


# --- final twins --------------------------------------------------------------------------------------------------
class TwinCriticOCD:
    """Fitted twins; score(P) torch -> (yq, yd) of twin k, differentiable through q1."""

    def __init__(self, models, feat, mode, game_q1=None):
        self.models, self.feat, self.mode = models, feat, mode
        self.game_q1 = game_q1 or (GameQ1() if feat.use_q1 else None)

    def __call__(self, P, k=0):
        return self.models[k](self.feat.torch(P, self.game_q1))

    def predict_np(self, P, k=0):
        with torch.no_grad():
            yq, yd = self(torch.as_tensor(np.asarray(P, float), dtype=torch.float32), k)
        return yq.numpy().astype(float), yd.numpy().astype(float)


def fit_twins(Q, D, arm, w_drv, steps, cfg, n_twins=2):
    """Twin t: init seed t, group bootstrap (by setup_key, rng seed t) of the driven rows; QSS rows shared (B8)."""
    mode, use_q1 = MLP_ARMS[arm]
    Pq, yq, q1q, Pd, yd, q1d, _ = _arrays(Q, D)
    feat = Features(q1q, use_q1)
    keys = np.array([r['setup_key'] for r in D])
    uk = sorted(set(keys))
    models, info = [], []
    for t in range(n_twins):
        rng = np.random.default_rng(t)
        pick = rng.choice(len(uk), len(uk), replace=True)
        idx = np.concatenate([np.flatnonzero(keys == uk[j]) for j in pick])
        m, snaps = fit_mlp(feat.np(Pq, q1q), yq, feat.np(Pd[idx], q1d[idx]), yd[idx], mode, w_drv, (steps,), cfg, t)
        m.load_state_dict(snaps[steps])
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
        info.append({'twin': t, 'init_seed': t, 'bootstrap_seed': t, 'n_drv_rows': int(len(idx)),
                     'n_drv_setups_unique': int(len(set(pick)))})
    return TwinCriticOCD(models, feat, mode), info


def save(path, tc, meta):
    path = Path(path)
    payload = {'states': [m.state_dict() for m in tc.models], 'feat': tc.feat.to_dict(), 'mode': tc.mode,
               'meta': meta}
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            torch.save(payload, tmp)
        replace_file(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def config_dict(cfg):
    return asdict(cfg)
