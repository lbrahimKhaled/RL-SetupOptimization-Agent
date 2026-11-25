"""A1 constants. Every number cites its spec item (A1_setup_actor.md D1-D9, A1_review.md A1-A12)."""
from dataclasses import dataclass, field

ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)        # A1: displacement target alpha * D*_ref
ANCHORS = ('own', 'top')                    # D3 (a) own-row TD3+BC, (b) top-set nearest
SCORES = ('q1', 'qmin')                     # D5: Q1 primary, q_min arm
CRITICS = ('c1', 'c3', 'pl')                # L1: real critic 1 (delivered), real critic 3, placebo critic 3


@dataclass(frozen=True)
class ActorConfig:
    hidden: tuple = (256, 256)              # D6: TD3 code 256-256 ReLU, no LayerNorm
    lr: float = 3e-4                        # D6: TD3+BC / ReBRAC actor lr
    batch: int = 256                        # D6; D7: half own g^, half uniform g^ copies of the same rows
    steps: int = 20_000                     # D6 / A10 (cut to 10k only if a job exceeds 120 s)
    uniform_frac: float = 0.5               # D7 / A5
    top_frac: float = 0.25                  # D3 / A3: top ceil(25 %) of the unique A setups of the cell
    top_min: int = 5                        # A3: at least 5 (pool the layout across games below 5)
    kb_weight: float = 10.                  # D8 / A7a: weight on relu(-K_b / K_ref)^2
    lift_weight: float = 10.                # A7b: weight on relu((c_l - CL_MAX) / CL_MAX)^2 per axle
    lift_margin_m: float = 0.02             # A7b: lift_warnings checks the static height and 2 cm lower
    edge_tol: float = 0.02                  # spec 3: share of knobs within 2 % of a box edge (of the box width)
    bisect_halvings: int = 20               # A7c
    log_steps: tuple = (5_000, 10_000, 20_000)     # A10 convergence log
    grad_clip: float = None                 # D6: none (TD3 code)


@dataclass(frozen=True)
class ArmSpec:
    """One offline-test arm. kind: 'anchored' (anchor x alpha x score), 'bc_only' (lambda = 0, top-set),
    'free' (anchor-free ascent, BC weight 0; lambda at alpha_free)."""
    kind: str
    anchor: str = 'top'
    alpha: float = 1.
    score: str = 'q1'

    @property
    def name(self) -> str:
        if self.kind == 'anchored':
            return f'{self.anchor}_a{self.alpha:g}_{self.score}'
        if self.kind == 'bc_only':
            return 'bconly_top'
        return f'free_{self.score}'


ALPHA_FREE = 1.0                            # anchor-free arm: lambda at alpha = 1 (only its size vs the penalties matters)


def arms() -> list:
    """The 23 arms of spec 3 with A1's alpha grid: 20 anchored + BC-only top-set + anchor-free Q1 / q_min."""
    out = [ArmSpec('anchored', a, al, s) for a in ANCHORS for al in ALPHAS for s in SCORES]
    out += [ArmSpec('bc_only', 'top', 0., 'q1'), ArmSpec('free', 'none', ALPHA_FREE, 'q1'),
            ArmSpec('free', 'none', ALPHA_FREE, 'qmin')]
    return out


SELECTION = {
    'rule': 'A1 spec 3 with A8/A9 and L1: on SEL contexts an arm (critic-1 actor) is eligible iff (i) the same arm '
            'trained on the real critic 3 beats it trained on the placebo critic 3 (paired CI low > 0); (ii) it beats '
            'the distance-matched straight random control (paired CI low > 0); (iii) >= 95 % of its outputs are '
            'feasible (K_b >= 0 and no lift warning) before projection; (iv) median distance to the unique B setups '
            'of the cell / D* <= 1; (v) uniform-g primary point > 0 and > the same arm\'s uniform-g placebo point. '
            'Winner = highest primary among eligible anchored arms; ties (CI of the difference on SEL includes 0) -> '
            'smaller alpha, then Q1, then top-set. Anchor-free and lambda = 0 arms are references; lambda = 0 top-set '
            '(critic 1) is the fallback. Winner numbers recomputed on REP; confirmed iff (i) and (ii) hold on REP.',
    'feasible_share_min': 0.95,
    'median_dist_over_dstar_max': 1.0,
}

__all__ = ['ALPHAS', 'ALPHA_FREE', 'ANCHORS', 'ActorConfig', 'ArmSpec', 'CRITICS', 'SCORES', 'SELECTION', 'arms']
