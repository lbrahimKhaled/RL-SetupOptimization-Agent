"""The one scoring path for actor training and evaluation (review A4): q_k(s, p) = -J_k with
J_k = model_k(p, z^, g^, e = encode(s~, clip=True)) + [track is Barcelona] * head_k(p), the semantics of
`critic_c3_td3._Jtorch` / `Scorer` and of `C3Bundle.critic(track)` (tested equal to 1e-6). The Barcelona head is bound
per row (a batch mixes tracks). Critic parameters are frozen (requires_grad False) and never handed to an optimiser.

score(p, S, bmask, mode): S = states (n, 9 + 5 + n_g) in STATE_ORDER, bmask (n,) bool, mode 'q1' (twin 0, what TD3's
actor follows) or 'qmin' (min of the twins)."""
import numpy as np
import torch
from rlsetup.critic.model import FullCritic, N_S, N_Z


class TwinScore:
    def __init__(self, models, heads, n_s: int = N_S, n_z: int = N_Z):
        if len(models) != 2:
            raise ValueError('TD3 twins: two members')
        self.models, self.heads, self.n_s, self.n_z = list(models), list(heads), n_s, n_z
        for m in self.models + [h for h in self.heads if h is not None]:
            m.eval()
            for q in m.parameters():
                q.requires_grad_(False)

    @classmethod
    def from_fits(cls, fits):
        """From two `critic.train.Fitted` (critic 1 / critic 3 / placebo of a C3 TD3-test fit file)."""
        return cls([f.model for f in fits], [getattr(f, 'bcn', None) for f in fits])

    @classmethod
    def from_bundle(cls, b):
        """From a loaded `C3Bundle` (critic 1 / critic 3; not T3)."""
        if b.t3:
            raise ValueError('A1 scores C3 critic 1 / critic 3 bundles, not T3')
        return cls(b.models, b.heads)

    def parameters(self):
        for m in self.models + [h for h in self.heads if h is not None]:
            yield from m.parameters()

    def J(self, k, p, S, bmask):
        s, z, g = S[..., :self.n_s], S[..., self.n_s:self.n_s + self.n_z], S[..., self.n_s + self.n_z:]
        m = self.models[k]
        e = m.encode(s, clip=True) if getattr(m, 'n_e', 0) and (not isinstance(m, FullCritic) or m.use_e) else None
        J = m(p, z, g, e=e)
        h = self.heads[k]
        if h is not None:
            bm = torch.as_tensor(np.asarray(bmask, bool))
            if bm.any():
                J = J + torch.where(bm, h(p), torch.zeros_like(J))
        return J

    def score(self, p, S, bmask, mode='q1'):
        if mode == 'q1':
            return -self.J(0, p, S, bmask)
        if mode == 'qmin':
            return torch.minimum(-self.J(0, p, S, bmask), -self.J(1, p, S, bmask))
        raise ValueError(mode)

    def value(self, P, S, bmask, mode='q1') -> np.ndarray:
        with torch.no_grad():
            return self.score(_t(P), _t(S), bmask, mode).double().numpy()

    def grad(self, P, S, bmask, mode='q1') -> np.ndarray:
        p = _t(P).clone().requires_grad_(True)
        self.score(p, _t(S), bmask, mode).sum().backward()
        return p.grad.numpy().astype(float)


def _t(x):
    return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32)


__all__ = ['TwinScore']
