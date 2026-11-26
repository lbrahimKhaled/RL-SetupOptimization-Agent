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
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch
from torch import nn
from . import search, ensemble, qss3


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


def pct(x, ref):
    return 100. * (x - ref) / ref


def ball_project(p, centre, r):
    """(p moved into the ball of radius r around centre and clipped to [-1, 1], whether it moved)."""
    p, c = np.asarray(p, float), np.asarray(centre, float)
    d = float(np.linalg.norm(p - c))
    if d > r:
        return np.clip(c + (p - c) * (r / d), -1., 1.), True
    return np.clip(p, -1., 1.), False


def ball_sample(rng, centre, r, n):
    """n points uniform in the 15-D ball of radius r around centre, clipped to [-1, 1]."""
    d = len(centre)
    u = rng.standard_normal((n, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    rad = r * rng.uniform(0., 1., (n, 1)) ** (1. / d)
    return np.clip(np.asarray(centre, float) + rad * u, -1., 1.)


def next_radius(r, improved, cfg):
    return float(np.clip(r * (cfg.r_up if improved else cfg.r_down), *cfg.r_bounds))


# --- actor ---------------------------------------------------------------------------------------------------------
class ResidualActor(nn.Module):
    """Trainable 15-knob head on the frozen A1 encoder (scripts/a2_local_actor.py ResidualActor, radius = r)."""

    def __init__(self, encoder, anchor, width, radius):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.head = nn.Linear(width, len(anchor), dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('anchor', torch.as_tensor(np.asarray(anchor, float), dtype=torch.float64))
        self.radius = float(radius)

    def forward(self, state):
        with torch.no_grad():
            f = self.encoder(state).double()
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1.)
        delta = self.radius * torch.tanh(self.head(f))
        scale = (self.radius / delta.norm(dim=-1, keepdim=True).clamp_min(1e-10)).clamp(max=1.)
        return (self.anchor + delta * scale).clamp(-1., 1.)


def load_a1(spec):
    """(A1 encoder, width, Barcelona median state (1, d)) from the A1 delivery pinned by sha256 (A2 local actor)."""
    from ..actor.bundle import ActorBundle
    from ..critic.c3_bundle import C3Bundle
    from ..provenance import sha256_file
    from ..a2 import critic_link
    for key, sha in (('path', 'sha256'), ('critic_path', 'critic_sha256')):
        if sha256_file(spec[key]) != spec[sha]:
            raise ValueError(f'A1 source digest mismatch for {key}')
    b = ActorBundle.load(spec['path'])
    b.check_critic(spec['critic_path'])
    crit = C3Bundle.load(spec['critic_path'], require_td3_q=True)
    state = crit.state(track=critic_link.barcelona_target(), style=None, source=None).reshape(1, -1)
    return b.actor.net[:-1], b.actor.net[-1].in_features, torch.as_tensor(np.asarray(state), dtype=torch.float32)


def grad_q1(critic, P):
    x = torch.as_tensor(np.asarray(P, float), dtype=torch.float32).requires_grad_(True)
    critic.Q1(None, x).sum().backward()
    return x.grad.numpy().astype(float)


def train_actor(critic, encoder, width, state, anchor, r, lam, cfg, seed):
    """One residual head at `anchor`; returns (output p (15,), log)."""
    torch.manual_seed(int(seed))
    m = ResidualActor(encoder, anchor, width, r)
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
    G = float(np.median(np.linalg.norm(grad_q1(critic, anchors), axis=1)))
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
    def begin_batch(self, b, evals, incumbent_p):
        cfg, n = self.cfg, len(evals)
        h = search.hand_over(evals, n)
        self.centre, self.h_label, self.h_key = np.asarray(h['p'], float), h['mean_s'], h['key']
        n_sweep = self._add_sweeps(evals)
        critic, D, finfo = self.fit(evals)
        ranked = search.ranked_reliable(evals)
        n_anchor = max(cfg.top_min, int(math.ceil(cfg.top_frac * len(ranked))))
        anchors = [np.asarray(s['p'], float) for s in ranked[:n_anchor]]
        outs, ainfo = actor_outputs(critic, self._rt.a1, anchors, self.r, cfg, seed=1000 * self.repeat + 10 * b)
        acts = []
        for i, p in enumerate(outs):
            q, moved = ball_project(p, self.centre, self.r)
            if all(np.linalg.norm(q - a['p']) >= cfg.actor_dedupe for a in acts):
                acts.append({'p': q, 'kind': 'actor', 'anchor_rank': i, 'anchor_key': ranked[i]['key'],
                             'projected': moved, 'p_actor': p.tolist()})
        pert = [p for p in ball_sample(self.rng, self.centre, self.r, cfg.n_perturb) if self._rt.feasible_fn(p)]
        pert = [{'p': p, 'kind': 'perturbation', 'projected': False} for p in pert]
        allc = acts + pert
        P = np.array([c['p'] for c in allc])
        score = ensemble.arm_scores(cfg.arm, critic, P, D)
        cl = ensemble.claims(critic, P)
        M = np.array([e['p'] for e in evals])
        for i, c in enumerate(allc):
            c.update(score=float(score[i]), y_q1=float(cl['y_q1'][i]), y_mean=float(cl['y_mean'][i]),
                     y_std=float(cl['y_std'][i]), lcb_1=float(cl['lcb_1'][i]),
                     d_nearest=float(np.min(np.linalg.norm(M - c['p'], axis=1))), p=np.asarray(c['p']).tolist())
        head = [a for a in acts if a['anchor_rank'] == 0]
        rest = sorted([a for a in acts if a['anchor_rank'] != 0], key=lambda c: c['score'])[:cfg.n_actor_max - len(head)]
        self.queue, self.qi = head + rest + sorted(pert, key=lambda c: c['score']), 0
        self.log.append({'batch': b, 'r': self.r, 'h_key': self.h_key, 'h_label_s': self.h_label,
                         'n_sweep_new': n_sweep, 'n_qss_rows': len(self.qss_rows) + len(self.sweep_rows),
                         'n_drv_rows': len(D), 'critic': finfo, 'actor': ainfo, 'n_anchor': len(anchors),
                         'actor_outputs': [{k: v for k, v in a.items()} for a in acts],
                         'actor_at_h': head[0]['p'] if head else None,
                         'n_perturb_feasible': len(pert), 'arm': cfg.arm})

    def propose(self, k):
        out = []
        while len(out) < k:
            i = self._next()
            if i is None:                                  # queue used up (all duplicates): fresh perturbations
                extra = [{'p': p.tolist(), 'kind': 'perturbation_extra', 'projected': False}
                         for p in ball_sample(self.rng, self.centre, self.r, self.cfg.n_perturb)]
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
        fin = [x for x in labels if x is not None]
        improved = bool(fin) and min(fin) < self.h_label - self.sigma_seed
        r_old, self.r = self.r, next_radius(self.r, improved, self.cfg)
        self.log[-1].update(improved=improved, r_after=self.r, best_label_s=min(fin) if fin else None,
                            picked=[{**{k: v for k, v in self.queue[a['token']].items() if k != 'p'},
                                     'token': a['token'], 'repaired': a['repaired'], 'label_s': lab}
                                    for a, lab in zip(accepted, labels)])
        self.qi, self.queue = 0, []
        self.log[-1]['r_before'] = r_old

    def confirmation_extra(self):
        return None

    def finish(self, evals, final_key):
        """Production output: refit on all labels, one actor forward pass at the final pick, projected into the
        current ball around it and repaired toward it."""
        st = search.setup_stats(evals)
        if final_key not in st:
            self.production = None
            return None
        anchor = np.asarray(st[final_key]['p'], float)
        critic, D, _ = self.fit(evals)
        outs, ainfo = actor_outputs(critic, self._rt.a1, [anchor], self.r, self.cfg, seed=1000 * self.repeat + 99)
        q, moved = ball_project(outs[0], anchor, self.r)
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
    q, moved = ball_project(outs[0], anchor, cfg.r0)
    q, rep = search.repair(q, anchor, runtime.feasible_fn)
    cl = ensemble.claims(critic, q[None])
    return {'p': q.tolist(), 'p_actor': outs[0].tolist(), 'projected': moved, **rep, 'actor': ainfo,
            'critic': info, 'claim_y_mean': float(cl['y_mean'][0]), 'claim_y_std': float(cl['y_std'][0]),
            'config': asdict(cfg)}
