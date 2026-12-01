"""A3 RL setup agent (docs/specs/A3_single_track_final.md §6): the driven search method 'rl' with the same budget,
seeds, shared batch 1, confirmation batch and resumable state as the S3 baselines (search.py, scripts/a3_search.py),
plus the zero-driven guess Z_RL.

Per method batch b = 2..5 (begin_batch), fully automatic:
  1. QSS sweeps +-0.1 around the run's top-3 reliable setups (free; feasible, new points only).
  2. Refit the 5-member ensemble critic (ensemble.fit_ensemble; member seeds 10 r + m) on the QSS rows (A3 QSS batch +
     all sweeps + every driven setup's QSS lap) and the reliable driven labels.
  3. Actor update: anchors = the top max(3, ceil(0.25 n)) reliable setups by mean label (H(n) first); per anchor a
     residual head on the frozen A1 encoder (output = anchor + delta, |delta| <= r), trained on
     L = -lam Q1(p) + mean_k (p_k - a_k)^2, lam = alpha r / (7.5 G) (A1 D4 / A1-review calibration with r in place of
     D*, alpha = 1; G = median |grad_p Q1| at the anchors). Q1 = member 0 (TD3 alignment, Q9). Outputs projected into
     the trust ball around H(n); outputs closer than 0.1 to an earlier one are dropped.
  4. Candidates = actor outputs + N_PERTURB feasible points uniform in the ball around H(n).
  5. Ranked by the S4a selection arm (default mean - 1 std). Queue: the actor output at the H(n) anchor, then up to 3
     more actor outputs by score, then the perturbations by score. search.assemble_batch takes the first 8 driveable
     distinct points (repairs bisect toward H(n); duplicates < 0.02 are skipped).
Ball: r0 0.35; after the batch r x1.5 if its best reliable label beats H(n)'s mean label by more than sigma_seed,
else x0.5; kept in [0.1, 0.7]. Batch 6 = the common confirmation rule. After batch 6 the production output (one actor
forward pass at the final pick, projected and repaired) is logged for S5.
Units: p in [-1, 1]^15; labels [s]; critic y in % gap (ensemble.py); r in p units (Euclidean).

A3-fix (spec "A3-fix", Ibrahim 30 Nov 2026): the methods 'rlfix' (actor) and 'rlfix_noactor' = `variant_config` presets of
the same agent; method 'rl' and every RLConfig default stay the S4b behaviour. Changes, each a config field:
  radius_ref        success test of the radius against the ensemble-mean lap at the incumbent (critic_mean) instead of
                    the incumbent's best-of-noisy label (h_label);
  redrive_after     the incumbent H(n) is driven once more (fresh seed = its evaluation index) in batch b + 1;
  r0, r_bounds, min_dist_driven, knob_scale
                    reach: larger and wider ball, no proposal within min_dist_driven of a driven setup, per-knob
                    semi-axes of the ball (an ellipsoid with RMS scale 1);
  actor_feasible_filter
                    infeasible actor outputs are dropped like infeasible perturbations (no repair toward H);
  slot_fill         'diverse': the actor slots hold max-min-distance points among the best-scored ball samples.
Scaled ball: |(p - H) / knob_scale| <= r. Every point stays inside [-1, 1] (clip), as before.
"""
from dataclasses import dataclass, asdict, replace
import math
import numpy as np
import torch
from torch import nn
from . import search, ensemble, qss3


RL_METHODS = ('rl', 'rlfix', 'rlfix_noactor')     # runner names (scripts/a3_search.py --methods)
RADIUS_REFS, SLOT_FILLS = ('h_label', 'critic_mean'), ('actor', 'diverse')
REDRIVE_TOKEN = -1                                 # token of the forced re-drive of the incumbent in a batch
N_KNOBS = 15


@dataclass(frozen=True)
class RLConfig:
    r0: float = 0.35                 # spec §6 / §5 step scale
    r_bounds: tuple = (0.1, 0.7)
    r_up: float = 1.5
    r_down: float = 0.5
    top_frac: float = 0.25
    top_min: int = 3
    alpha: float = 1.0
    actor_lr: float = 0.025          # PLACEHOLDER: scripts/a2_local_actor.py
    actor_steps: int = 250           # PLACEHOLDER: scripts/a2_local_actor.py
    actor_dedupe: float = 0.1
    n_actor_max: int = 4
    n_perturb: int = 256
    n_sweep_top: int = 3
    arm: str = ensemble.DEFAULT_ARM  # replaced by the S4a decision in the S4 manifest
    # A3-fix fields; the defaults are the S4b behaviour
    radius_ref: str = 'h_label'      # 'h_label' (best-of-noisy label of H) | 'critic_mean' (ensemble mean lap at H)
    redrive_after: tuple = ()        # batches after which H(n) is re-driven in the next batch, e.g. (2, 4)
    min_dist_driven: float = 0.0     # p units; new proposals at least this far from every driven setup (0 = off)
    knob_scale: tuple = None         # 15 per-knob semi-axes of the ball, RMS 1 (None = isotropic)
    actor_feasible_filter: bool = False   # drop infeasible actor outputs (False: repaired toward H as in S4b)
    slot_fill: str = 'actor'         # 'actor' | 'diverse' (max-min points among the best-scored ball samples)
    diverse_pool: int = 64           # PLACEHOLDER: ball samples (best by critic score) the diverse slots choose from

    def __post_init__(self):
        if self.radius_ref not in RADIUS_REFS or self.slot_fill not in SLOT_FILLS:
            raise ValueError(f'unknown radius_ref {self.radius_ref} / slot_fill {self.slot_fill}')
        if not self.r_bounds[0] <= self.r0 <= self.r_bounds[1]:
            raise ValueError(f'r0 {self.r0} outside r_bounds {self.r_bounds}')
        if self.knob_scale is not None and (len(self.knob_scale) != N_KNOBS or min(self.knob_scale) <= 0):
            raise ValueError('knob_scale needs 15 positive values')
        if any(int(b) not in range(1, search.CONFIRM_BATCH - 1) for b in self.redrive_after):
            raise ValueError(f'redrive_after {self.redrive_after}: batches after which a method batch follows (1-4)')


def pct(x, ref):
    return 100. * (x - ref) / ref


def ball_project(p, centre, r, scale=None):
    """(p moved into the ball of radius r around centre and clipped to [-1, 1], whether it moved). With `scale` (15
    per-knob semi-axes) the ball is |(p - centre) / scale| <= r and the move is radial in those coordinates."""
    p, c = np.asarray(p, float), np.asarray(centre, float)
    d = float(np.linalg.norm(p - c if scale is None else (p - c) / np.asarray(scale, float)))
    if d > r:
        return np.clip(c + (p - c) * (r / d), -1., 1.), True
    return np.clip(p, -1., 1.), False


def ball_sample(rng, centre, r, n, scale=None):
    """n points uniform in the 15-D ball of radius r around centre (semi-axes r * scale), clipped to [-1, 1]."""
    d = len(centre)
    u = rng.standard_normal((n, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    rad = r * rng.uniform(0., 1., (n, 1)) ** (1. / d)
    step = rad * u if scale is None else rad * u * np.asarray(scale, float)
    return np.clip(np.asarray(centre, float) + step, -1., 1.)


def next_radius(r, improved, cfg):
    return float(np.clip(r * (cfg.r_up if improved else cfg.r_down), *cfg.r_bounds))


def critic_ref_s(critic, p, control_s):
    """(ensemble-mean lap [s], member sd [s]) at setup p: y [% of the control lap] -> control * (1 + y / 100). A denoised
    reference for the incumbent: shrunk toward the QSS-informed surface, not the best of its noisy labels."""
    yd, _ = critic.y_np(np.asarray(p, float)[None])
    return float(control_s * (1. + yd.mean() / 100.)), float(yd.std() * control_s / 100.)


def diverse_points(P, score, k, pool):
    """Indices of k points chosen greedily by max-min distance among the `pool` best-scored rows of P (score: lower =
    better). The first is the best-scored; each next maximises its distance to those already chosen (ties: better
    score). Deterministic."""
    P = np.asarray(P, float)
    order = list(np.argsort(np.asarray(score, float), kind='stable')[:max(int(pool), 1)])
    sel = [order.pop(0)]
    while order and len(sel) < k:
        dmin = [min(float(np.linalg.norm(P[i] - P[j])) for j in sel) for i in order]
        sel.append(order.pop(int(np.argmax(dmin))))
    return [int(i) for i in sel]


# Per-knob ball semi-axes of A3-fix (PLACEHOLDER, from the pooled ridge fit of label on p over the 713 reliable S4b
# labels, bootstrap by setup; spec "A3-fix"): |z| >= 2 -> STRONG; 1 <= |z| < 2 -> MID; |z| < 1, and lsd_lock_coast (no OCD
# effect) -> WEAK. Only magnitudes are used (no direction prior). Normalised to RMS 1 so that r keeps its meaning.
TIER_STRONG, TIER_MID, TIER_WEAK = 1.0, 0.7, 0.4
KNOB_TIERS = {
    'aero_level': TIER_STRONG, 'ride_height_front_m': TIER_STRONG, 'roll_stiffness_front_share': TIER_STRONG,
    'brake_bias_front': TIER_STRONG, 'rake_m': TIER_STRONG, 'aero_front_share': TIER_STRONG,
    'lsd_lock_drive': TIER_STRONG, 'roll_stiffness_Nm_per_rad': TIER_STRONG,
    'camber_rear_deg': TIER_MID, 'toe_front_deg': TIER_MID, 'ride_freq_rear_hz': TIER_MID, 'ride_freq_front_hz': TIER_MID,
    'camber_front_deg': TIER_WEAK, 'toe_rear_deg': TIER_WEAK, 'lsd_lock_coast': TIER_WEAK}
FIX_CHANGES = dict(r0=0.5, r_bounds=(0.25, 1.0), radius_ref='critic_mean', redrive_after=(2, 4), min_dist_driven=0.15,
                   actor_feasible_filter=True)


def knob_scale(order, tiers=KNOB_TIERS):
    """The 15 semi-axes (RMS 1) for the knob names `order` (critic KNOB_ORDER)."""
    s = np.array([tiers[k] for k in order], float)
    return tuple(float(x) for x in s / np.sqrt(np.mean(s ** 2)))


def variant_config(name, base=None):
    """RLConfig of the runner method `name`: 'rl' = base (S4b behaviour), 'rlfix' = A3-fix with the actor slots,
    'rlfix_noactor' = A3-fix with the actor slots replaced by diverse far points."""
    base = RLConfig() if base is None else base
    if name == 'rl':
        return base
    if name not in RL_METHODS:
        raise ValueError(f'unknown RL variant {name}')
    from ..a2 import critic_link
    cfg = replace(base, **FIX_CHANGES, knob_scale=knob_scale(critic_link.knob_order()),
                  slot_fill='actor' if name == 'rlfix' else 'diverse')
    if not cfg.r_bounds[0] > cfg.actor_dedupe:
        raise ValueError('the radius floor must stay above the actor dedupe threshold')
    return cfg


# --- actor ---------------------------------------------------------------------------------------------------------
class ResidualActor(nn.Module):
    """Trainable 15-knob head on the frozen A1 encoder (scripts/a2_local_actor.py ResidualActor, radius = r)."""

    def __init__(self, encoder, anchor, width, radius, scale=None):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.head = nn.Linear(width, len(anchor), dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('anchor', torch.as_tensor(np.asarray(anchor, float), dtype=torch.float64))
        self.radius = float(radius)
        self.scale = None if scale is None else torch.as_tensor(np.asarray(scale, float), dtype=torch.float64)

    def forward(self, state):
        with torch.no_grad():
            f = self.encoder(state).double()
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1.)
        delta = self.radius * torch.tanh(self.head(f))
        scale = (self.radius / delta.norm(dim=-1, keepdim=True).clamp_min(1e-10)).clamp(max=1.)
        delta = delta * scale
        if self.scale is not None:                          # ellipsoid: |delta / knob_scale| <= radius
            delta = delta * self.scale
        return (self.anchor + delta).clamp(-1., 1.)


def load_a1(spec):
    """(A1 encoder, width, Barcelona median state (1, d)) from the A1 delivery pinned by sha256 (A2 local actor)."""
    from ..actor.bundle import ActorBundle
    from ..critic.c3_bundle import C3Bundle
    from ..provenance import sha256_file
    from ..a2 import critic_link
    from ..a2.paths import localize
    here = {k: localize(spec[k]) for k in ('path', 'critic_path')}      # the stored paths, found on this machine
    for key, sha in (('path', 'sha256'), ('critic_path', 'critic_sha256')):
        if sha256_file(here[key]) != spec[sha]:
            raise ValueError(f'A1 source digest mismatch for {key}')
    b = ActorBundle.load(here['path'])
    b.check_critic(here['critic_path'])
    crit = C3Bundle.load(here['critic_path'], require_td3_q=True)
    state = crit.state(track=critic_link.barcelona_target(), style=None, source=None).reshape(1, -1)
    return b.actor.net[:-1], b.actor.net[-1].in_features, torch.as_tensor(np.asarray(state), dtype=torch.float32)


def grad_q1(critic, P):
    x = torch.as_tensor(np.asarray(P, float), dtype=torch.float32).requires_grad_(True)
    critic.Q1(None, x).sum().backward()
    return x.grad.numpy().astype(float)


def train_actor(critic, encoder, width, state, anchor, r, lam, cfg, seed):
    """One residual head at `anchor`; returns (output p (15,), log)."""
    torch.manual_seed(int(seed))
    m = ResidualActor(encoder, anchor, width, r, cfg.knob_scale)
    opt = torch.optim.Adam(m.head.parameters(), lr=cfg.actor_lr)
    a = m.anchor
    for _ in range(cfg.actor_steps):
        p = m(state)
        q1 = critic.Q1(None, p.float())
        loss = (-lam * q1.double() + ((p - a) ** 2).mean(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = m(state)[0].numpy().astype(float)
    return p, {'d_anchor': float(np.linalg.norm(p - np.asarray(anchor))), 'lam': lam}


def actor_outputs(critic, a1, anchors, r, cfg, seed):
    """Per anchor (p list) the trained head's output; lam from G = median |grad Q1| at the anchors."""
    encoder, width, state = a1
    g = grad_q1(critic, anchors)
    G = float(np.median(np.linalg.norm(g if cfg.knob_scale is None else g * np.asarray(cfg.knob_scale), axis=1)))
    lam = cfg.alpha * r / (7.5 * G) if G > 0 else 0.
    out = [train_actor(critic, encoder, width, state, a, r, lam, cfg, seed + i) for i, a in enumerate(anchors)]
    return [p for p, _ in out], {'G': G, 'lam': lam, 'd_anchor': [x['d_anchor'] for _, x in out]}


# --- the method ----------------------------------------------------------------------------------------------------
class Runtime:
    """Per-process helpers bound after (un)pickling: feasible_fn(p) -> bool, qss_fn([p]) -> [lap or None],
    q1_fn(P (n, 15)) -> (n,) game q1 (critic_link.query), a1 = load_a1(spec), qss_ref [s], control [s];
    game_q1 = the differentiable q1 feature of the critic (None: critic2.GameQ1, the same C3 critic as q1_fn)."""

    def __init__(self, feasible_fn, qss_fn, q1_fn, a1, qss_ref_s, control_s, game_q1=None):
        self.feasible_fn, self.qss_fn, self.q1_fn, self.a1 = feasible_fn, qss_fn, q1_fn, a1
        self.qss_ref_s, self.control_s = float(qss_ref_s), float(control_s)
        self.game_q1 = game_q1


class RLAgent:
    name = 'rl'

    def __init__(self, repeat, sigma_seed_s, qss_rows, cfg=RLConfig(), ens_cfg=ensemble.EnsembleConfig()):
        self.repeat, self.sigma_seed = int(repeat), float(sigma_seed_s)
        self.cfg, self.ens_cfg = cfg, ens_cfg
        self.qss_rows = list(qss_rows)
        self.sweep_rows = []
        self.r = cfg.r0
        self.rng = np.random.default_rng(search.optimiser_seed(repeat))
        self.log, self.queue, self.qi, self.production = [], [], 0, None
        self._rt = None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._rt = None

    def bind(self, runtime):
        self._rt = runtime
        return self

    # data ------------------------------------------------------------------------------------------------------
    def _add_sweeps(self, evals):
        top = search.ranked_reliable(evals)[:self.cfg.n_sweep_top]
        have = np.array([r['p'] for r in self.qss_rows + self.sweep_rows], float)
        cand = [p for p in qss3.sweep_ps([t['p'] for t in top])
                if not (len(have) and np.min(np.linalg.norm(have - p, axis=1)) < 1e-9)]
        cand = [p for p in cand if self._rt.feasible_fn(p)]
        if not cand:
            return 0
        laps = self._rt.qss_fn(cand)
        q1 = self._rt.q1_fn(np.array(cand))
        new = [{'p': p.tolist(), 'qss_s': lap, 'q1': float(q), 'setup_key': f'sweep{len(self.sweep_rows) + i}'}
               for i, (p, lap, q) in enumerate(zip(cand, laps, q1)) if lap is not None]
        self.sweep_rows += qss3.rows(new, self._rt.qss_ref_s)
        return len(new)

    def training_rows(self, evals):
        rel = [e for e in evals if e['label_s'] is not None]
        q1 = self._rt.q1_fn(np.array([e['p'] for e in evals])) if evals else []
        q1_of = {e['key']: float(q) for e, q in zip(evals, q1)}
        D = [{'p': e['p'], 'y_drv': pct(e['label_s'], self._rt.control_s), 'q1': q1_of[e['key']],
              'setup_key': e['key']} for e in rel]
        Q = list(self.qss_rows) + list(self.sweep_rows)
        seen = {r['setup_key'] for r in Q}
        for e in evals:
            if e['key'] not in seen and e.get('qss_s') is not None:
                Q += qss3.rows([{'p': e['p'], 'qss_s': e['qss_s'], 'q1': q1_of[e['key']], 'setup_key': e['key']}],
                               self._rt.qss_ref_s)
                seen.add(e['key'])
        return Q, D

    def fit(self, evals):
        Q, D = self.training_rows(evals)
        critic, info = ensemble.fit_ensemble(Q, D, self.ens_cfg, ensemble.member_seeds(self.repeat),
                                             game_q1=self._rt.game_q1)
        return critic, D, info

    # batches ---------------------------------------------------------------------------------------------------
    redrive = None                                  # {'p', 'physical'} of the incumbent when this batch re-drives it

    @property
    def dup_tol(self):
        """Distance below which a proposal counts as an already driven setup (search.assemble_batch dup_tol)."""
        return max(search.DUP_TOL, self.cfg.min_dist_driven)

    def forced(self):
        """Points driven first in the batch without a duplicate check (assemble_batch `forced`): the incumbent re-drive."""
        return [] if self.redrive is None else [{'token': REDRIVE_TOKEN, 'p': self.redrive['p'],
                                                 'physical': self.redrive['physical']}]

    def begin_batch(self, b, evals, incumbent_p):
        cfg, n = self.cfg, len(evals)
        h = search.hand_over(evals, n)
        self.centre, self.h_label, self.h_key = np.asarray(h['p'], float), h['mean_s'], h['key']
        self.h_labels = [float(x) for x in h['labels']]
        self.redrive = ({'p': [float(x) for x in h['p']], 'physical': [float(x) for x in h['physical']]}
                        if (b - 1) in cfg.redrive_after else None)
        n_sweep = self._add_sweeps(evals)
        critic, D, finfo = self.fit(evals)
        if cfg.radius_ref == 'critic_mean':
            self.h_ref_s, h_ref_sd = critic_ref_s(critic, self.centre, self._rt.control_s)
        else:
            self.h_ref_s, h_ref_sd = self.h_label, None
        M = np.array([e['p'] for e in evals])

        def far(p):                                  # min_dist_driven from every driven setup (0 = no filter)
            return cfg.min_dist_driven <= 0. or float(np.min(np.linalg.norm(M - p, axis=1))) >= cfg.min_dist_driven
        acts, ainfo, n_anchor, dropped = [], None, 0, {'infeasible': 0, 'near_driven': 0, 'dedupe': 0}
        if cfg.slot_fill == 'actor':
            ranked = search.ranked_reliable(evals)
            n_anchor = max(cfg.top_min, int(math.ceil(cfg.top_frac * len(ranked))))
            anchors = [np.asarray(s['p'], float) for s in ranked[:n_anchor]]
            outs, ainfo = actor_outputs(critic, self._rt.a1, anchors, self.r, cfg, seed=1000 * self.repeat + 10 * b)
            for i, p in enumerate(outs):
                q, moved = ball_project(p, self.centre, self.r, cfg.knob_scale)
                if cfg.actor_feasible_filter and not self._rt.feasible_fn(q):
                    dropped['infeasible'] += 1
                elif not far(q):
                    dropped['near_driven'] += 1
                elif not all(np.linalg.norm(q - a['p']) >= cfg.actor_dedupe for a in acts):
                    dropped['dedupe'] += 1
                else:
                    acts.append({'p': q, 'kind': 'actor', 'anchor_rank': i, 'anchor_key': ranked[i]['key'],
                                 'projected': moved, 'p_actor': p.tolist()})
        pert = [p for p in ball_sample(self.rng, self.centre, self.r, cfg.n_perturb, cfg.knob_scale)
                if self._rt.feasible_fn(p)]
        n_feasible = len(pert)
        pert = [{'p': p, 'kind': 'perturbation', 'projected': False} for p in pert if far(p)]
        allc = acts + pert
        P = np.array([c['p'] for c in allc]).reshape(-1, N_KNOBS)
        score = ensemble.arm_scores(cfg.arm, critic, P, D) if allc else []       # no candidate left: propose() falls back
        cl = ensemble.claims(critic, P) if allc else None
        for i, c in enumerate(allc):
            c.update(score=float(score[i]), y_q1=float(cl['y_q1'][i]), y_mean=float(cl['y_mean'][i]),
                     y_std=float(cl['y_std'][i]), lcb_1=float(cl['lcb_1'][i]),
                     d_nearest=float(np.min(np.linalg.norm(M - c['p'], axis=1))), p=np.asarray(c['p']).tolist())
        if cfg.slot_fill == 'diverse':
            idx = diverse_points(np.array([c['p'] for c in pert]), [c['score'] for c in pert], cfg.n_actor_max,
                                 cfg.diverse_pool) if pert else []
            for rank, i in enumerate(idx):
                pert[i].update(kind='diverse', diverse_rank=rank)
            slots = [pert[i] for i in idx]
            rest = sorted([c for c in pert if c['kind'] == 'perturbation'], key=lambda c: c['score'])
            self.queue, self.qi = slots + rest, 0
        else:
            slots = acts
            head = [a for a in acts if a['anchor_rank'] == 0]
            rest = sorted([a for a in acts if a['anchor_rank'] != 0], key=lambda c: c['score'])[
                   :cfg.n_actor_max - len(head)]
            self.queue, self.qi = head + rest + sorted(pert, key=lambda c: c['score']), 0
        head = [a for a in acts if a['anchor_rank'] == 0]
        self.log.append({'batch': b, 'r': self.r, 'h_key': self.h_key, 'h_label_s': self.h_label,
                         'h_n_labels': len(self.h_labels), 'h_ref_s': self.h_ref_s, 'h_ref_sd_s': h_ref_sd,
                         'radius_ref': cfg.radius_ref, 'redrive': self.redrive is not None,
                         'n_sweep_new': n_sweep, 'n_qss_rows': len(self.qss_rows) + len(self.sweep_rows),
                         'n_drv_rows': len(D), 'critic': finfo, 'actor': ainfo, 'n_anchor': n_anchor,
                         'actor_outputs': [{k: v for k, v in a.items()} for a in acts],
                         'actor_dropped': dropped, 'slot_fill': cfg.slot_fill,
                         'diverse': [{k: v for k, v in c.items()} for c in slots if c['kind'] == 'diverse'],
                         'actor_at_h': head[0]['p'] if head else None,
                         'n_perturb_feasible': n_feasible, 'n_perturb_far': len(pert), 'arm': cfg.arm})

    def propose(self, k):
        out = []
        while len(out) < k:
            i = self._next()
            if i is None:                                  # queue used up (all duplicates): fresh perturbations
                extra = [{'p': p.tolist(), 'kind': 'perturbation_extra', 'projected': False}
                         for p in ball_sample(self.rng, self.centre, self.r, self.cfg.n_perturb, self.cfg.knob_scale)]
                self.queue += extra
                continue
            out.append((i, np.asarray(self.queue[i]['p'], float)))
        return out

    def _next(self):
        if self.qi >= len(self.queue):
            return None
        self.qi += 1
        return self.qi - 1

    def observe(self, b, accepted, labels):
        """Radius update from the batch's new points (the re-drive of the incumbent, token REDRIVE_TOKEN, is not one):
        improved = best new label < reference - sigma_seed, reference = h_ref_s (critic mean at H or H's label)."""
        pairs = list(zip(accepted, labels))
        fin = [x for a, x in pairs if x is not None and not a.get('redrive')]
        red = [x for a, x in pairs if a.get('redrive')]
        improved = bool(fin) and min(fin) < self.h_ref_s - self.sigma_seed
        improved_old = bool(fin) and min(fin) < self.h_label - self.sigma_seed
        r_old, self.r = self.r, next_radius(self.r, improved, self.cfg)
        k = len(self.h_labels)
        self.log[-1].update(improved=improved, improved_vs_h_label=improved_old, r_after=self.r,
                            best_label_s=min(fin) if fin else None,
                            redrive_label_s=red[0] if red else None,
                            h_mean_after_s=(float(np.mean(self.h_labels + red)) if red and red[0] is not None
                                            and None not in self.h_labels else None),
                            picked=[{**{kk: v for kk, v in self.queue[a['token']].items() if kk != 'p'},
                                     'token': a['token'], 'repaired': a['repaired'], 'label_s': lab}
                                    if not a.get('redrive') else
                                    {'kind': 'redrive', 'token': a['token'], 'repaired': False, 'label_s': lab,
                                     'n_prior_labels': k}
                                    for a, lab in pairs])
        self.qi, self.queue = 0, []
        self.log[-1]['r_before'] = r_old

    def confirmation_extra(self):
        return None

    def finish(self, evals, final_key):
        """Production output: refit on all labels, one actor forward pass at the final pick, projected into the
        current ball around it and repaired toward it. None for the variant without an actor."""
        st = search.setup_stats(evals)
        if final_key not in st or self.cfg.slot_fill != 'actor':
            self.production = None
            return None
        anchor = np.asarray(st[final_key]['p'], float)
        critic, D, _ = self.fit(evals)
        outs, ainfo = actor_outputs(critic, self._rt.a1, [anchor], self.r, self.cfg, seed=1000 * self.repeat + 99)
        q, moved = ball_project(outs[0], anchor, self.r, self.cfg.knob_scale)
        q, rep = search.repair(q, anchor, self._rt.feasible_fn)
        self.production = {'p': q.tolist(), 'anchor_key': final_key, 'projected': moved, **rep, 'actor': ainfo,
                           'r': self.r}
        return self.production


def zero_guess(qss_rows, anchor_p, runtime, cfg=RLConfig(), ens_cfg=ensemble.EnsembleConfig()):
    """Z_RL (spec §6): critic on the A3 QSS batch only (no driven rows: residual 0), member seeds of r = 0; actor at
    the a1_median anchor with r0; one forward pass, projection into the r0 ball, repair toward the anchor."""
    critic, info = ensemble.fit_ensemble(list(qss_rows), [], ens_cfg, ensemble.member_seeds(0),
                                         game_q1=runtime.game_q1)
    anchor = np.asarray(anchor_p, float)
    outs, ainfo = actor_outputs(critic, runtime.a1, [anchor], cfg.r0, cfg, seed=0)
    q, moved = ball_project(outs[0], anchor, cfg.r0, cfg.knob_scale)
    q, rep = search.repair(q, anchor, runtime.feasible_fn)
    cl = ensemble.claims(critic, q[None])
    return {'p': q.tolist(), 'p_actor': outs[0].tolist(), 'projected': moved, **rep, 'actor': ainfo,
            'critic': info, 'claim_y_mean': float(cl['y_mean'][0]), 'claim_y_std': float(cl['y_std'][0]),
            'config': asdict(cfg)}
