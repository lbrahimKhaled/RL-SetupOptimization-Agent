"""GP for TuRBO-1 (spec §5 TuRBO row): ARD Matern-5/2, constant mean, y standardised per refit, noise variance fixed
at sigma_seed^2 (scaled by the y standardisation), length scales and signal variance fitted by type-II ML (L-BFGS-B,
`restarts` starts), predictive mean / variance and joint posterior samples.

Separate from `rlsetup.a2.critic2.GP` (RBF, zero mean, learned noise), which stays unchanged for the A2 results.
Inputs p in [-1, 1]^d; y = lap time [s]; predictions in s. The constant mean is profiled out (GLS estimate given the
kernel). Bounds follow the TuRBO-1 reference code scaled from [0, 1] to [-1, 1] boxes (length scale 0.005-2 -> 0.01-4,
output scale 0.05-20); PLACEHOLDER until the web-research item spec §11.1 confirms them.
"""
import math
import numpy as np

LS_BOUNDS = (0.01, 4.0)          # PLACEHOLDER (spec §11.1)
SF2_BOUNDS = (0.05, 20.0)        # PLACEHOLDER (spec §11.1)
LS_INIT = 1.0                    # TuRBO's 0.5 on [0, 1] -> 1.0 on [-1, 1]
JITTER = 1e-8


def matern52(A, B, ls, sf2):
    """sf2 (1 + sqrt5 r + 5/3 r^2) exp(-sqrt5 r), r = ||(a - b) / ls||."""
    D = np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) / ls) ** 2, 0.).sum(-1))
    s = math.sqrt(5.) * D
    return sf2 * (1. + s + s * s / 3.) * np.exp(-s)


class MaternGP:
    def __init__(self, restarts=5, seed=0, ls_bounds=LS_BOUNDS, sf2_bounds=SF2_BOUNDS):
        self.restarts, self.seed = int(restarts), int(seed)
        self.ls_bounds, self.sf2_bounds = ls_bounds, sf2_bounds

    # -- fit -----------------------------------------------------------------------------------------------------
    def fit(self, X, y, noise_var_s2):
        """X (n, d), y (n,) [s], noise_var_s2 = sigma_seed^2 [s^2] (fixed, not fitted)."""
        from scipy.optimize import minimize
        self.X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = self.X.shape
        self.y_mean = float(np.mean(y))
        sd = float(np.std(y)) if n > 1 else 0.
        self.y_sd = sd if sd > 1e-12 else 1.
        self.ys = (y - self.y_mean) / self.y_sd
        self.noise = float(noise_var_s2) / self.y_sd ** 2
        rng = np.random.default_rng(self.seed)
        lo = np.log([self.ls_bounds[0]] * d + [self.sf2_bounds[0]])
        hi = np.log([self.ls_bounds[1]] * d + [self.sf2_bounds[1]])
        best = None
        for r in range(self.restarts):
            th0 = (np.log(np.r_[np.full(d, LS_INIT), 1.]) if r == 0 else rng.uniform(lo, hi))
            res = minimize(self._nll, th0, method='L-BFGS-B', bounds=list(zip(lo, hi)))
            if best is None or res.fun < best.fun:
                best = res
        self.theta = best.x
        self.nll = float(best.fun)
        self._factor()
        return self

    @property
    def lengthscales(self):
        return np.exp(self.theta[:-1])

    @property
    def signal_var(self):
        return float(np.exp(self.theta[-1]))

    def _K(self, th):
        n = len(self.X)
        return matern52(self.X, self.X, np.exp(th[:-1]), np.exp(th[-1])) + (self.noise + JITTER) * np.eye(n)

    def _gls(self, L):
        one = np.ones(len(self.X))
        a1 = np.linalg.solve(L.T, np.linalg.solve(L, one))
        ay = np.linalg.solve(L.T, np.linalg.solve(L, self.ys))
        return float(one @ ay / (one @ a1))

    def _nll(self, th):
        try:
            L = np.linalg.cholesky(self._K(th))
        except np.linalg.LinAlgError:
            return 1e10
        m = self._gls(L)
        r = self.ys - m
        a = np.linalg.solve(L.T, np.linalg.solve(L, r))
        return float(.5 * r @ a + np.log(np.diag(L)).sum() + .5 * len(r) * math.log(2 * math.pi))

    def _factor(self):
        self.L = np.linalg.cholesky(self._K(self.theta))
        self.m = self._gls(self.L)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.ys - self.m))

    # -- predict ---------------------------------------------------------------------------------------------------
    def _cross(self, Xs):
        return matern52(np.asarray(Xs, float), self.X, self.lengthscales, self.signal_var)

    def predict(self, Xs):
        """(mean [s], latent variance [s^2]) at Xs (m, d); the noise is not added."""
        Ks = self._cross(Xs)
        mu = self.m + Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(self.signal_var - (v * v).sum(0), 0.)
        return self.y_mean + self.y_sd * mu, self.y_sd ** 2 * var

    def sample(self, Xs, n_samples, rng):
        """(n_samples, m) joint draws of the latent function at Xs [s]."""
        Xs = np.asarray(Xs, float)
        Ks = self._cross(Xs)
        mu = self.m + Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        C = matern52(Xs, Xs, self.lengthscales, self.signal_var) - v.T @ v
        C = .5 * (C + C.T)
        jit = 1e-10 * max(self.signal_var, 1.)
        for _ in range(8):
            try:
                Lc = np.linalg.cholesky(C + jit * np.eye(len(C)))
                break
            except np.linalg.LinAlgError:
                jit *= 10.
        else:
            w, U = np.linalg.eigh(C)
            Lc = U * np.sqrt(np.maximum(w, 0.))
        z = rng.standard_normal((len(C), int(n_samples)))
        f = mu[:, None] + Lc @ z
        return (self.y_mean + self.y_sd * f).T
