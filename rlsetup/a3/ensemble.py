"""A3 critic (docs/specs/A3_single_track_final.md §6): the A2 residual two-head (rlsetup.a2.critic2: shared 2 x 64 body
-> QSS head; driven = QSS head + residual g), inputs p (15) and the z-scored game q1, as an ensemble of M = 5. Member m
has its own init seed and its own group bootstrap (by setup_key) of the driven rows; QSS rows are shared (A2 B8).
With no driven rows the residual head is set to 0, so the driven prediction equals the QSS head.

Units: y_qss = 100 (QSS lap - QSS_ref) / QSS_ref, y_drv = 100 (label - C) / C [% gap, + = slower]; q = -y (higher =
better). TD3 interface (C3 §0c): forward(state, action) -> (q1, q2) = members 0 and 1, Q1(state, action), and
members(state, action) -> (n, 5). The state is constant in A3 (Barcelona, median style, uniform g^) and is ignored.

Selection arms (S4a; all return a lap-like score, lower = better):
  q1 (member 0), qmin (twin min of members 0/1 on q), mean (ensemble mean), lcb_k (mean - k std on q, k 0.5 / 1 / 2),
  nearest (label of the nearest measured setup in p), local_ridge (the A2 local actor model: kernel ridge on
  (p - incumbent) / 0.15, linear or RBF picked by leave-one-out RMSE; scripts/a2_local_actor.py).
"""
from dataclasses import dataclass, asdict
import numpy as np
import torch
from ..a2 import critic2

M = 5
LCB_K = {'lcb_0.5': 0.5, 'lcb_1': 1.0, 'lcb_2': 2.0}
ARMS = ('q1', 'qmin', 'mean', 'lcb_0.5', 'lcb_1', 'lcb_2', 'nearest', 'local_ridge')
DEFAULT_ARM = 'lcb_1'
LOCAL_RADIUS, LOCAL_RIDGE = .15, .10        # scripts/a2_local_actor.py RADIUS, RIDGE


@dataclass(frozen=True)
class EnsembleConfig:
    """Training settings of one member (critic2.CriticConfig fields) + the A3 choices."""
    w_drv: float = 1.0          # PLACEHOLDER: A2 round-2 and round-3 CV both chose w_drv = 1
    steps: int = 4000           # PLACEHOLDER: A2 round-3 CV choice (round 2: 2000)
    hidden: int = 64
    lr: float = 3e-3
    wd_body: float = 1e-4
    wd_g: float = 1e-2
    n_members: int = M


def member_seeds(repeat, n=M):
    """Init / bootstrap seeds of the members in repeat r: 10 r + m (r = 0: 0..4, members 0/1 = the A2 twins)."""
    return [10 * int(repeat) + m for m in range(n)]


class EnsembleCritic:
    def __init__(self, models, feat, game_q1=None):
        self.models, self.feat = models, feat
        self.game_q1 = game_q1 or (critic2.GameQ1() if feat.use_q1 else None)

    # torch, differentiable in P
    def y(self, P, m):
        return self.models[m](self.feat.torch(P, self.game_q1))

    def forward(self, state, action):
        return -self.y(action, 0)[1], -self.y(action, 1)[1]

    __call__ = forward

    def Q1(self, state, action):
        return -self.y(action, 0)[1]

    def members(self, state, action):
        return torch.stack([-self.y(action, m)[1] for m in range(len(self.models))], -1)

    # numpy
    def y_np(self, P):
        """(y_drv (M, n), y_qss (M, n)) [%]."""
        with torch.no_grad():
            Pt = torch.as_tensor(np.asarray(P, float), dtype=torch.float32)
            out = [self.y(Pt, m) for m in range(len(self.models))]
        return (np.stack([o[1].numpy() for o in out]).astype(float), np.stack([o[0].numpy() for o in out]).astype(float))


def fit_ensemble(Q, D, cfg=EnsembleConfig(), seeds=None, game_q1=None):
    """Q: QSS rows {'p', 'y_qss', 'q1', 'setup_key'}; D: reliable driven rows {'p', 'y_drv', 'q1', 'setup_key'}.
    Returns (EnsembleCritic, info)."""
    seeds = member_seeds(0, cfg.n_members) if seeds is None else list(seeds)
    ccfg = critic2.CriticConfig(hidden=cfg.hidden, lr=cfg.lr, wd_body=cfg.wd_body, wd_g=cfg.wd_g)
    Pq = np.array([r['p'] for r in Q], float)
    yq = np.array([r['y_qss'] for r in Q], float)
    q1q = np.array([r['q1'] for r in Q], float)
    Pd = np.array([r['p'] for r in D], float).reshape(-1, Pq.shape[1])
    yd = np.array([r['y_drv'] for r in D], float)
    q1d = np.array([r['q1'] for r in D], float)
    feat = critic2.Features(q1q, True)
    keys = np.array([r['setup_key'] for r in D])
    uk = sorted(set(keys))
    models, info = [], []
    for s in seeds:
        if len(uk):
            pick = np.random.default_rng(s).choice(len(uk), len(uk), replace=True)
            idx = np.concatenate([np.flatnonzero(keys == uk[j]) for j in pick])
        else:
            pick, idx = np.zeros(0, int), np.zeros(0, int)
        m, snaps = critic2.fit_mlp(feat.np(Pq, q1q), yq, feat.np(Pd[idx], q1d[idx]) if len(idx) else
                                   np.zeros((0, Pq.shape[1] + 1)), yd[idx], 'residual', cfg.w_drv, (cfg.steps,), ccfg, s)
        m.load_state_dict(snaps[cfg.steps])
        if not len(idx):                                   # no driven rows: residual fixed at 0
            with torch.no_grad():
                m.g.weight.zero_()
                m.g.bias.zero_()
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models.append(m)
        info.append({'seed': s, 'n_drv_rows': int(len(idx)), 'n_drv_setups_unique': int(len(set(pick.tolist())))})
    return EnsembleCritic(models, feat, game_q1), {'members': info, 'n_qss': len(Q), 'n_drv': len(D),
                                                   'config': asdict(cfg)}


# --- arms ---------------------------------------------------------------------------------------------------------
def kernel_ridge(x, y, test, kind):
    """scripts/a2_local_actor.py fit_predict for 'linear' / 'rbf' / 'constant'."""
    mean = y.mean()
    if kind == 'constant':
        return np.full(len(test), mean)
    if kind == 'linear':
        K, Ks = x @ x.T, test @ x.T
    else:
        K = np.exp(-.5 * ((x[:, None] - x[None]) ** 2).sum(2))
        Ks = np.exp(-.5 * ((test[:, None] - x[None]) ** 2).sum(2))
    w = np.linalg.solve(K + LOCAL_RIDGE * np.eye(len(y)), y - mean)
    return mean + Ks @ w


def local_ridge_kind(x, y):
    """The A2 rule: the lower leave-one-out RMSE of linear / RBF among those beating the constant with rho > 0."""
    from scipy.stats import spearmanr
    res = {}
    for kind in ('linear', 'rbf', 'constant'):
        pr = np.array([kernel_ridge(x[np.arange(len(y)) != i], y[np.arange(len(y)) != i], x[i:i + 1], kind)[0]
                       for i in range(len(y))])
        rho = float(spearmanr(y, pr)[0]) if kind != 'constant' and np.ptp(pr) > 0 and np.ptp(y) > 0 else None
        res[kind] = (float(np.sqrt(np.mean((y - pr) ** 2))), rho)
    ok = [k for k in ('linear', 'rbf') if (res[k][1] or 0) > 0 and res[k][0] < res['constant'][0]]
    return (min(ok, key=lambda k: res[k][0]) if ok else 'constant'), res


def setup_means(D):
    """[(p, mean y_drv)] per setup_key of the driven rows (first-seen order)."""
    by = {}
    for r in D:
        by.setdefault(r['setup_key'], (r['p'], []))[1].append(r['y_drv'])
    return [(np.asarray(p, float), float(np.mean(v))) for p, v in by.values()]


def arm_scores(arm, critic, P, D):
    """Lap-like score (lower = better) of candidates P (n, 15) under `arm`; D = the training driven rows."""
    P = np.asarray(P, float)
    if arm in ('nearest', 'local_ridge'):
        sm = setup_means(D)
        X = np.array([p for p, _ in sm])
        y = np.array([v for _, v in sm])
        if arm == 'nearest':
            return y[np.linalg.norm(P[:, None] - X[None], axis=2).argmin(1)]
        inc = X[np.argmin(y)]
        x = (X - inc) / LOCAL_RADIUS
        kind, _ = local_ridge_kind(x, y)
        return kernel_ridge(x, y, (P - inc) / LOCAL_RADIUS, kind)
    yd, _ = critic.y_np(P)
    if arm == 'q1':
        return yd[0]
    if arm == 'qmin':
        return np.maximum(yd[0], yd[1])
    if arm == 'mean':
        return yd.mean(0)
    if arm in LCB_K:
        return yd.mean(0) + LCB_K[arm] * yd.std(0)
    raise ValueError(f'unknown arm {arm}')


def claims(critic, P):
    """Per candidate: Q1 claim, ensemble mean / std (on y [%]) and LCB_1 (lap-like)."""
    yd, _ = critic.y_np(P)
    return {'y_q1': yd[0], 'y_mean': yd.mean(0), 'y_std': yd.std(0), 'lcb_1': yd.mean(0) + yd.std(0)}
