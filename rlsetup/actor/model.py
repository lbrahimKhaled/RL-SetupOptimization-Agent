"""A1 actor network and the setup feasibility it must respect (spec D6, D8; review A4, A7).

Actor: state [s~ (9), z^ (5), g^ (n_g)] exactly as the critic sees it (A4: no extra scaling) -> MLP 2 x 256 ReLU ->
tanh -> affine into the training support box [low, high] (normalised knob units, KNOB_ORDER). Output p (..., 15).

Feasibility (normalised p in, SI out):
- K_b = min bar roll rate [N m/rad] (`critic.knobs.knob_feasibility`); feasible iff >= 0.
- Lift: OCD clamps each axle's lift coefficient at `ocd_lap.aero_map.CL_MAX`; `lift_warnings` warns when the static
  coefficient or the one 2 cm lower reaches it. `lift_cl` is the same formula, differentiable, built from the public
  `aero_coefficients` and module constants (imported, never copied); `lift_warn` calls `lift_warnings` itself and is
  the authority at inference (A7c).
"""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from ocd_lap import aero_map
from ocd_lap.car_setup import KNOB, Setup
from rlsetup.critic.config import CarConfig, KNOB_ORDER
from rlsetup.critic.knobs import denormalise, knob_feasibility, knob_index

N_P = len(KNOB_ORDER)


class Actor(nn.Module):
    def __init__(self, n_in: int, low, high, hidden=(256, 256), seed: int = 0):
        super().__init__()
        torch.manual_seed(int(seed))                 # PyTorch default init under a fixed seed (D6)
        layers, w = [], n_in
        for h in hidden:
            layers += [nn.Linear(w, h), nn.ReLU()]
            w = h
        layers.append(nn.Linear(w, N_P))
        self.net = nn.Sequential(*layers)
        self.register_buffer('low', torch.as_tensor(np.asarray(low, float), dtype=torch.float32))
        self.register_buffer('high', torch.as_tensor(np.asarray(high, float), dtype=torch.float32))
        self.n_in = int(n_in)

    def forward(self, state):
        u = torch.tanh(self.net(state))
        return self.low + (u + 1.) * .5 * (self.high - self.low)


def _knob(p, name):
    return p[..., knob_index(name)]


def lift_cl(p, margin_m: float = 0.02):
    """(..., 2) lift coefficients (front, rear) at the static ride height minus `margin_m` (the `lift_warnings` check),
    from normalised p; torch in -> torch out (differentiable), numpy in -> numpy out."""
    x = denormalise(p)
    st = SimpleNamespace(aero_level=_knob(x, 'aero_level'), aero_front_share=_knob(x, 'aero_front_share'))
    cza_f, cza_r, _ = aero_map.aero_coefficients(st)
    h_f = _knob(x, 'ride_height_front_m')
    h_r = h_f + _knob(x, 'rake_m')
    s = aero_map.SENSITIVITY_PER_M
    c_f = cza_f * (1 + s * (aero_map.H_REF_FRONT_M - (h_f - margin_m)))
    c_r = cza_r * (1 + s * (aero_map.H_REF_REAR_M - (h_r - margin_m)))
    return torch.stack([c_f, c_r], -1) if torch.is_tensor(p) else np.stack([c_f, c_r], -1)


def penalties(p, k_ref: float, car: CarConfig = CarConfig(), margin_m: float = 0.02):
    """(K_b penalty (...,), lift penalty (...,)): relu(-K_b / K_ref)^2 and sum over axles of
    relu((c_l - CL_MAX) / CL_MAX)^2 (A7a, A7b). Torch, differentiable."""
    kb = knob_feasibility(p, car)
    pen_kb = torch.relu(-kb / k_ref) ** 2
    cl = lift_cl(p, margin_m)
    pen_lift = (torch.relu((cl - aero_map.CL_MAX) / aero_map.CL_MAX) ** 2).sum(-1)
    return pen_kb, pen_lift


def to_setup(p_row) -> Setup:
    """One normalised p (15,) -> `ocd_lap.car_setup.Setup` with the 15 knobs in OCD units (others at defaults);
    values clipped to the OCD bounds against float rounding at +-1."""
    x = denormalise(np.asarray(p_row, float))
    kw = {k: float(np.clip(v, KNOB[k].low, KNOB[k].high)) for k, v in zip(KNOB_ORDER, x)}
    return Setup(**kw)


def lift_warn(P) -> np.ndarray:
    """(n,) bool: `ocd_lap.aero_map.lift_warnings` fires for the setup (the authority, A7c)."""
    P = np.atleast_2d(np.asarray(P, float))
    return np.array([bool(aero_map.lift_warnings(to_setup(p))) for p in P])


def feasible(P, car: CarConfig = CarConfig()) -> np.ndarray:
    """(n,) bool: K_b >= 0 and no lift warning (gate iii counts both, A7d)."""
    P = np.atleast_2d(np.asarray(P, float))
    return (knob_feasibility(P, car) >= 0) & ~lift_warn(P)


__all__ = ['Actor', 'N_P', 'feasible', 'lift_cl', 'lift_warn', 'penalties', 'to_setup']
