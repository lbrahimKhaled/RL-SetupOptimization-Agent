"""C3 critics (spec 0c, C3_review_td3 C3-T1..T4, C3-R7, C3-R8, [ARCH] 1). Pure torch, CPU. J = % lap-time gap
(lower = better), q = -J. Every member takes p (..., 15) normalised knobs in KNOB_ORDER (hard rule, section 0.2),
z^ (..., 5), g^ (..., n_g) and optionally e = W s~ (..., n_e); the member API is the C2 one (`forward(p, z, g, s=None,
clip_e=False, e=None)`, `setup_sum`, `encode`, `centre_heads`, `inherited`, buffers b / scale / e_low / e_high /
e_gate), so the C2 training, prediction and nuisance code runs on them unchanged.

- `FusedCritic` (T1, TD3 layout): x = [p, z, g] (+ e-columns W1e on the first layer only) -> hidden layers ->
  Linear(1). Hidden layer = Linear -> [LayerNorm] -> act (act = SiLU or ReLU). `reinject=True` concatenates p again
  after the first hidden activation (the TD3-paper critic, Appendix C: (s + a, 400), (a + 400, 300), (300, 1)).
  init 'c2': PyTorch-default bounds for hidden layers, final weight N(0, final_std), bias 0 (the R7 grid);
  init 'torch': PyTorch default on every layer (the TD3 reference points, C3-T3.3).
- `DeepGroupCritic` (T2): the C2 group heads with width x depth, each head an MLP on [p_g, z, g] (+ e-columns),
  Linear -> LayerNorm -> SiLU per hidden layer (C3-R7.1); J = scale (b + sum_g h_g).
- `from_critic3(c3, W_init, n_e)` on both: critic 1 = an exact copy of critic 3 with zero e-columns on the first
  linear layer only and W from PCA ([ARCH] 1): critic 1 == critic 3 at initialisation for every s~.
- `TwinCritic`: the TD3 critic interface over two independently initialised members (C3-T2):
  `forward(state, action) -> (q1, q2)`, `Q1(state, action)`, `q_min`; state = [s~ (9), z^ (5), g^ (n_g)]
  (`STATE_ORDER`); members without e-columns ignore s~ (dq/ds~ = 0).
"""
import copy
import math
import numpy as np
import torch
from torch import nn
from .model import FullCritic, GroupCritic, N_P, N_S, N_Z

STATE_ORDER = ('s_tilde', 'z_hat', 'g_hat')
ACTS = {'silu': nn.functional.silu, 'relu': nn.functional.relu}


def _init_linear(lin: nn.Linear, gen, final_std=None):
    """PyTorch's nn.Linear default (kaiming-uniform a = sqrt(5) == U(-1/sqrt(fan_in), 1/sqrt(fan_in))), from `gen`;
    `final_std` given: weight N(0, final_std), bias 0 (C1 [ARCH] small final layer)."""
    with torch.no_grad():
        if final_std is not None:
            lin.weight.normal_(0., final_std, generator=gen)
            lin.bias.zero_()
            return
        bound = 1. / math.sqrt(lin.in_features)
        lin.weight.uniform_(-bound, bound, generator=gen)
        lin.bias.uniform_(-bound, bound, generator=gen)


class _Buffers(nn.Module):
    def _buffers_init(self, n_e: int):
        self.register_buffer('b', torch.zeros(()))
        self.register_buffer('scale', torch.ones(()))
        self.register_buffer('e_low', torch.full((n_e,), -math.inf))
        self.register_buffer('e_high', torch.full((n_e,), math.inf))
        self.register_buffer('e_gate', torch.ones(()))

    def encode(self, s, clip: bool = False):
        e = s @ self.W.T
        return torch.maximum(torch.minimum(e, self.e_high), self.e_low) if clip else e

    def forward(self, p, z, g, s=None, clip_e: bool = False, e=None):
        if e is None and self.n_e and s is not None:
            e = self.encode(s, clip_e)
        return self.scale * (self.b + self.setup_sum(p, z, g, e))


class FusedCritic(_Buffers):
    def __init__(self, widths=(64, 64), act: str = 'silu', layernorm: bool = True, reinject: bool = False,
                 init: str = 'c2', n_e: int = 0, n_z: int = N_Z, n_g: int = 2, n_s: int = N_S,
                 final_std: float = 1e-3, seed: int = 0):
        super().__init__()
        self.cfg = dict(widths=tuple(int(w) for w in widths), act=act, layernorm=bool(layernorm), reinject=bool(reinject),
                        init=init, n_z=n_z, n_g=n_g, n_s=n_s, final_std=final_std)
        self.widths, self.act, self.reinject, self.n_e, self.n_s = self.cfg['widths'], act, bool(reinject), n_e, n_s
        n_in = N_P + n_z + n_g
        self.lins = nn.ModuleList()
        for i, w in enumerate(self.widths):
            fan = n_in if i == 0 else self.widths[i - 1] + (N_P if (reinject and i == 1) else 0)
            self.lins.append(nn.Linear(fan, w))
        self.norms = nn.ModuleList([nn.LayerNorm(w) if layernorm else nn.Identity() for w in self.widths])
        self.out = nn.Linear(self.widths[-1], 1)
        self.W1e = nn.Parameter(torch.zeros(self.widths[0], n_e))
        self.W = nn.Parameter(torch.zeros(n_e, n_s))
        self._buffers_init(n_e)
        gen = torch.Generator().manual_seed(int(seed))
        for lin in self.lins:
            _init_linear(lin, gen)
        _init_linear(self.out, gen, None if init == 'torch' else final_std)

    def setup_sum(self, p, z, g, e=None):
        f = ACTS[self.act]
        pre = self.lins[0](torch.cat([p, z, g], -1))
        if self.n_e and e is not None:
            pre = pre + (self.e_gate * e) @ self.W1e.T
        h = f(self.norms[0](pre))
        for i in range(1, len(self.lins)):
            if self.reinject and i == 1:
                h = torch.cat([h, p], -1)
            h = f(self.norms[i](self.lins[i](h)))
        return self.out(h).squeeze(-1)

    def inherited(self):
        return [q for n, q in self.named_parameters() if n not in ('W1e', 'W')]

    def centre_heads(self, p, z, g, e=None, w=None):
        with torch.no_grad():
            h = self.setup_sum(p, z, g, e)
            m = h.mean() if w is None else (h * w).sum() / w.sum()
            self.out.bias.sub_(m)
            self.b.add_(m)

    @classmethod
    def from_critic3(cls, c3: 'FusedCritic', W_init, n_e: int = 2) -> 'FusedCritic':
        c1 = cls(**{k: v for k, v in c3.cfg.items()}, n_e=n_e, seed=0)
        c1.n_s = np.asarray(W_init).shape[1]
        sd = {k: v for k, v in c3.state_dict().items() if k not in ('W1e', 'W', 'e_low', 'e_high')}
        c1.load_state_dict(sd, strict=False)
        with torch.no_grad():
            c1.W1e.zero_()
            c1.W.copy_(torch.as_tensor(np.asarray(W_init), dtype=c1.W.dtype))
        return c1

    def n_params(self, exclude_ln: bool = True) -> int:
        """Parameters of the J network (no W, W1e); LayerNorm affine excluded by default (C3-T4.4)."""
        return int(sum(q.numel() for n, q in self.named_parameters()
                       if n not in ('W', 'W1e') and not (exclude_ln and n.startswith('norms.'))))


class DeepGroupCritic(_Buffers):
    """Group heads of width x depth, computed for all heads at once (stacked weights, block-masked first layer as the C2
    GroupCritic). Head g: x_g = [p_g, z, g] -> depth x (Linear -> LayerNorm(own affine) -> act) -> Linear(1)."""

    def __init__(self, groups, width: int = 16, depth: int = 1, layernorm: bool = True, act: str = 'silu', n_e: int = 0,
                 n_z: int = N_Z, n_g: int = 2, n_s: int = N_S, final_std: float = 1e-3, seed: int = 0):
        super().__init__()
        self.groups = tuple(tuple(int(j) for j in g) for g in groups)
        self.cfg = dict(width=int(width), depth=int(depth), layernorm=bool(layernorm), act=act, n_z=n_z, n_g=n_g, n_s=n_s,
                        final_std=final_std)
        G, H, D = len(self.groups), int(width), int(depth)
        self.G, self.H, self.depth, self.act, self.n_e, self.n_s, self.layernorm = G, H, D, act, n_e, n_s, bool(layernorm)
        mask = torch.zeros(G, 1, N_P)
        for gi, g in enumerate(self.groups):
            mask[gi, 0, list(g)] = 1.
        self.register_buffer('mask', mask)
        self.W0p, self.W0z = nn.Parameter(torch.zeros(G, H, N_P)), nn.Parameter(torch.zeros(G, H, n_z))
        self.W0g, self.b0 = nn.Parameter(torch.zeros(G, H, n_g)), nn.Parameter(torch.zeros(G, H))
        self.Wh, self.bh = nn.Parameter(torch.zeros(max(D - 1, 0), G, H, H)), nn.Parameter(torch.zeros(max(D - 1, 0), G, H))
        self.ln_w, self.ln_b = nn.Parameter(torch.ones(D, G, H)), nn.Parameter(torch.zeros(D, G, H))
        if not layernorm:
            self.ln_w.requires_grad_(False)
            self.ln_b.requires_grad_(False)
        self.wo, self.bo = nn.Parameter(torch.zeros(G, H)), nn.Parameter(torch.zeros(G))
        self.W1e = nn.Parameter(torch.zeros(G, H, n_e))
        self.W = nn.Parameter(torch.zeros(n_e, n_s))
        self._buffers_init(n_e)
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for gi, g in enumerate(self.groups):       # nn.Linear default bounds per head and layer
                b = 1. / math.sqrt(len(g) + n_z + n_g)
                for t in (self.W0p, self.W0z, self.W0g, self.b0):
                    t.data[gi].uniform_(-b, b, generator=gen)
                for i in range(D - 1):
                    b = 1. / math.sqrt(H)
                    self.Wh.data[i, gi].uniform_(-b, b, generator=gen)
                    self.bh.data[i, gi].uniform_(-b, b, generator=gen)
                self.wo.data[gi].normal_(0., final_std, generator=gen)
            self.W0p.mul_(self.mask)

    def _norm(self, x, i):
        if not self.layernorm:
            return x
        x = nn.functional.layer_norm(x, (self.H,))
        return x * self.ln_w[i] + self.ln_b[i]

    def heads(self, p, z, g, e=None):
        f = ACTS[self.act]
        G, H = self.G, self.H
        pre = (p @ (self.W0p * self.mask).reshape(G * H, N_P).T + z @ self.W0z.reshape(G * H, -1).T
               + g @ self.W0g.reshape(G * H, -1).T).reshape(*p.shape[:-1], G, H) + self.b0
        if self.n_e and e is not None:
            pre = pre + ((self.e_gate * e) @ self.W1e.reshape(G * H, self.n_e).T).reshape(*p.shape[:-1], G, H)
        h = f(self._norm(pre, 0))
        for i in range(self.depth - 1):
            h = f(self._norm(torch.einsum('...gw,gvw->...gv', h, self.Wh[i]) + self.bh[i], i + 1))
        return (h * self.wo).sum(-1) + self.bo

    def setup_sum(self, p, z, g, e=None):
        return self.heads(p, z, g, e).sum(-1)

    def inherited(self):
        return [q for n, q in self.named_parameters() if n not in ('W1e', 'W')]

    def centre_heads(self, p, z, g, e=None, w=None):
        with torch.no_grad():
            h = self.heads(p, z, g, e)
            m = h.mean(0) if w is None else (h * w[:, None]).sum(0) / w.sum()
            self.bo.sub_(m)
            self.b.add_(m.sum())

    @classmethod
    def from_critic3(cls, c3: 'DeepGroupCritic', W_init, n_e: int = 2) -> 'DeepGroupCritic':
        c1 = cls(c3.groups, **c3.cfg, n_e=n_e, seed=0)
        sd = {k: v for k, v in c3.state_dict().items() if k not in ('W1e', 'W', 'e_low', 'e_high')}
        c1.load_state_dict(sd, strict=False)
        with torch.no_grad():
            c1.W1e.zero_()
            c1.W.copy_(torch.as_tensor(np.asarray(W_init), dtype=c1.W.dtype))
        return c1

    def n_params(self, exclude_ln: bool = True) -> int:
        n = int(self.mask.sum()) * self.H + self.W0z.numel() + self.W0g.numel() + self.b0.numel() + self.Wh.numel() \
            + self.bh.numel() + self.wo.numel() + self.bo.numel()
        return n if exclude_ln else n + (self.ln_w.numel() + self.ln_b.numel() if self.layernorm else 0)


def group_n_params(m: GroupCritic) -> int:
    """C2 GroupCritic J-network parameters (masked-out W1p entries not counted)."""
    return int(m.mask.sum() + m.W1z.numel() + m.W1g.numel() + m.b1.numel() + m.w2.numel() + m.b2.numel())


def n_params(m) -> int:
    if isinstance(m, GroupCritic):
        return group_n_params(m)
    if isinstance(m, FullCritic):
        return int(sum(q.numel() for n, q in m.named_parameters() if n not in ('W', 'We')))
    return m.n_params()


# ---------------------------------------------------------------------------------------------------
# member construction from a spec (training, bundles)
# ---------------------------------------------------------------------------------------------------
def build_member(spec: dict, groups=None, n_g: int = 2, n_e: int = 0, seed: int = 0):
    """spec['arch'] in {'group_c2', 'full_c2', 'fused', 'group_deep'}; the other keys are the class arguments."""
    a = spec['arch']
    if a == 'group_c2':
        return GroupCritic(groups, spec.get('hidden', 16), n_e=n_e, n_g=n_g, final_std=spec.get('final_std', 1e-3), seed=seed)
    if a == 'full_c2':
        return FullCritic(spec.get('hidden', 32), n_e=spec.get('n_e2', 2), n_g=n_g, final_std=spec.get('final_std', 1e-3),
                          seed=seed)
    if a == 'fused':
        return FusedCritic(spec['widths'], spec.get('act', 'silu'), spec.get('layernorm', True), spec.get('reinject', False),
                           spec.get('init', 'c2'), n_e=n_e, n_g=n_g, final_std=spec.get('final_std', 1e-3), seed=seed)
    if a == 'group_deep':
        return DeepGroupCritic(groups, spec['width'], spec['depth'], spec.get('layernorm', True), spec.get('act', 'silu'),
                               n_e=n_e, n_g=n_g, final_std=spec.get('final_std', 1e-3), seed=seed)
    raise ValueError(f'unknown arch {a!r}')


def with_style(base, W_init, n_e: int = 2):
    """Critic-1 initialisation of any member ([ARCH] 1 / B9 / B10): the style path added at zero."""
    if isinstance(base, GroupCritic):
        return GroupCritic.from_critic3(base, W_init, n_e)
    if isinstance(base, FullCritic):
        m = copy.deepcopy(base)
        with torch.no_grad():
            m.W.copy_(torch.as_tensor(np.asarray(W_init), dtype=m.W.dtype))
            m.We.zero_()
        m.use_e = True
        return m
    return type(base).from_critic3(base, W_init, n_e)


def style_params(m):
    """The trainable style path of a critic-1 / critic-2 member: (W, e-columns)."""
    return [m.W, m.We] if isinstance(m, FullCritic) else [m.W, m.W1e]


# ---------------------------------------------------------------------------------------------------
# TD3 critic interface (0c.1, C3-T2)
# ---------------------------------------------------------------------------------------------------
class TwinCritic(nn.Module):
    """Two members, no shared parameter. state = [s~ (n_s), z^ (5), g^ (n_g)] (STATE_ORDER), action = p (15).
    `extra[k](p, state)` (optional): per-twin additive terms of J that belong to the saved critic (Barcelona head,
    prior), each a callable returning (...,)."""

    def __init__(self, members, n_s: int = N_S, n_z: int = N_Z, extra=None):
        super().__init__()
        if len(members) != 2:
            raise ValueError('TD3 twins: exactly two members')
        ids0 = {id(q) for q in members[0].parameters()}
        if any(id(q) in ids0 for q in members[1].parameters()):
            raise ValueError('TD3 twins must not share parameters (C3-T1.2)')
        self.members = nn.ModuleList(members)
        self.n_s, self.n_z = n_s, n_z
        self.extra = extra or [None, None]

    def split_state(self, state):
        return state[..., :self.n_s], state[..., self.n_s:self.n_s + self.n_z], state[..., self.n_s + self.n_z:]

    def _J(self, k, state, action):
        if action.shape[-1] != N_P:
            raise ValueError(f'action must be (..., {N_P}) knobs in KNOB_ORDER')
        s, z, g = self.split_state(state)
        m = self.members[k]
        e = m.encode(s, clip=True) * 1. if getattr(m, 'n_e', 0) and (not isinstance(m, FullCritic) or m.use_e) else None
        J = m(action, z, g, e=e)
        if self.extra[k] is not None:
            J = J + self.extra[k](action, state)
        return J

    def forward(self, state, action):
        return -self._J(0, state, action), -self._J(1, state, action)

    def Q1(self, state, action):
        return -self._J(0, state, action)

    def q_min(self, state, action):
        q1, q2 = self.forward(state, action)
        return torch.minimum(q1, q2)


__all__ = ['ACTS', 'DeepGroupCritic', 'FusedCritic', 'STATE_ORDER', 'TwinCritic', 'build_member', 'group_n_params',
           'n_params', 'style_params', 'with_style']
