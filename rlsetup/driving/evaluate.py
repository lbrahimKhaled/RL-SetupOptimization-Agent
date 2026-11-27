"""Evaluation of a driving policy (D2 spec §6): flying laps, probe episodes, Q vs Monte Carlo,
lap metrics.

Conventions
  - Inference runs under torch.set_num_threads(1) (restored afterwards). Deterministic action =
    tanh(mean). A stochastic lap seeds torch with `seed` and restores the global torch RNG
    afterwards, so evaluation never shifts the training RNG stream. Eval transitions never
    enter a replay buffer (separate envs).
  - Lap index of a decision = line crossings recorded at the END of that decision (0 = run-in
    before the first crossing, 1 = lap 1, 2 = lap 2 (the flying lap), eval_laps + 1 = the
    decision that completes the last lap).
  - Edge margin [m] = (1 - |track_position|) w(s) / 2 - car half width (1.0 m), w(s) = track
    width of the grid cross-section; negative = the car's side is over the edge (approximate:
    uses the centre position, ignores yaw).
  - Progress jump (R1 §2.3, projection exploits on Track.path): a decision whose Track.path
    progress exceeds 2 x speed x dt + 1 m (speed = max of the speeds at its start and end) or is
    below -1 m.
  - Front lock: min(kappa_FL, kappa_FR) < -0.12 (longitudinal slip ratio, telemetry).
    Spin upshift: the gear went up during a decision whose end state has max |rear slip| > 0.12.
  - Soft Monte-Carlo returns from decision k (alpha = current entropy coeff.), both logged
    (QA D2 M1, lead decision: log both):
        per-step ('mc', SAC objective):
          MC_k   = sum_{j>=0} gamma^j r_{k+j} - alpha sum_{j>=1} gamma^j log pi(a_{k+j} | s_{k+j})
        n-step-consistent ('mc_nstep', n = model.n_steps):
          MC^n_k = sum_{j>=0} gamma^j r_{k+j} - alpha sum_{m>=1} gamma^{mn} log pi(a_{k+mn} | s_{k+mn})
    MC^n is the fixed point, along the trajectory, of SB3 2.9.0's n-step critic target
    (NStepReplayBuffer + SAC.train: y = sum_{j<n} gamma^j r_{k+j} + gamma^n (Q(s_{k+n}, a') -
    alpha log pi(a' | s_{k+n}))), which adds the entropy bonus only every n-th decision; so with
    n = 3 the critic learns ~1/3 of the per-step entropy bonus and Q - MC (per-step) is biased
    by about alpha E[log pi] (gamma/(1-gamma) - gamma^n/(1-gamma^n)). Compare Q with MC^n for
    over/underestimation; MC is the SAC-objective reference. Both are truncated at the episode
    end (a completed evaluation lap is NOT a terminal state of the training MDP, hence the >= 600
    decisions-left rule: gamma^600 = 0.008).
  - R2 (corner bonus on, docs/specs/R2_review.md R2-6, R2-9.5): the critic learns r + w b
    (buffers.py), so Q vs MC uses r + w b per decision, w = model.bonus_weight; det_return stays
    bonus-free and det_bonus_sum is logged beside it; lap2_corners per unit {v_exit, v_qss_exit,
    rho, bonus, kind} and lap2_bonus_sum; stochastic laps add fail_s (final s of a failed lap)
    and sto_corners per unit {passes (exit crossings), crashes (terminal failures inside the
    unit's window)}.
  - R4 (docs/specs/R4_review.md req 6; speed potential and / or corner entry / exit terms on): the
    trace adds g_v and shaping_v (only when the env reports them); lap2_entry_exit per unit {rho_in,
    g_in, kind_in, bonus_in, rho_out, g_out, kind_out, bonus_out, taken_back, brake_onset_m (s of the
    first decision with brake pedal >= EvalConfig.brake_pedal between the previous unit's exit and
    the first apex, minus the entry s; + = later than the QSS braking point), v_min_m_s (apex v_min
    in the window)}; lap2_r4 {entry_sum, exit_sum, taken_back, terms_sum, mean_g, shaping_v_sum,
    shaping_e_sum, front_lock_fraction, straights {S<k>: (exit of U<k> -> entry of U<k+1>) mean_g,
    full_throttle_share (throttle pedal >= EvalConfig.full_throttle_pedal), brake_share, top_speed}};
    sto_corners passes count exits only.
  - R6 (docs/specs/R6_throttle_remap.md §3; every run with lap2_r4): pedals use the run's throttle map
    (EnvConfig.throttle_remap); per straight also full_throttle_share_99 (throttle pedal >= 0.99), time_s (time
    spent on the straight: from the end of the decision before its first decision on the straight to the end of
    its last one, summed over the lap's runs on it), qss_time_s (integral of ds / v_qss over the same Track.path
    span, corner-table speed, 1 m midpoint rule) and time_lost_s = time_s - qss_time_s; lap2_r4 adds
    straights_time_s / straights_qss_time_s / straights_time_lost_s (sums) and throttle_action_share_above_sat
    (share of the lap's decisions with throttle ACTION > throttle_sat_action = the remap's a_sat, 0.85 without
    a remap).
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import time
import numpy as np
import torch as th

TRACE_KEYS = ('s', 'x', 'y', 'speed', 'e', 'gear', 'slip_rl', 'slip_rr', 'track_position',
              'track_width', 'reward', 'lap_index', 'time_s', 'shaping', 'progress_m', 'corner_bonus')
OPTIONAL_TRACE_KEYS = ('g_v', 'shaping_v', 'line_penalty')   # R4 / corner line penalty: only when the env reports them


@contextmanager
def torch_threads(n):
    old = th.get_num_threads()
    th.set_num_threads(n)
    try:
        yield
    finally:
        th.set_num_threads(old)


@contextmanager
def torch_seed(seed):
    """th.manual_seed(seed) inside; the global torch RNG state is restored afterwards."""
    state = th.get_rng_state()
    th.manual_seed(int(seed))
    try:
        yield
    finally:
        th.set_rng_state(state)


def actor_of(policy):
    """SB3 Actor of a model / SACPolicy / Actor."""
    while hasattr(policy, 'actor'):
        policy = policy.actor
    return policy


def critic_of(policy):
    return policy.critic if hasattr(policy, 'critic') else policy.policy.critic


def act(actor, obs, deterministic):
    """(action (3,) float32, log pi(action|obs) or None for deterministic)."""
    o = th.as_tensor(np.asarray(obs, np.float32)[None], device=actor.device)
    with th.no_grad():
        mean, log_std, _ = actor.get_action_dist_params(o)
        if deterministic:
            return th.tanh(mean).cpu().numpy()[0].astype(np.float32), None
        a, logp = actor.action_dist.log_prob_from_params(mean, log_std)
    return a.cpu().numpy()[0].astype(np.float32), float(logp[0])


@dataclass
class LapReport:
    clean: bool                    # all eval laps timed, no failure / truncation
    lap_times_s: list
    laps: list                     # env info 'laps': per-lap time / cost components
    termination: str | None
    truncation: str | None
    decisions: int
    episode_return: float
    trace: dict                    # per-decision arrays (TRACE_KEYS + actions, kappa, Fz)
    obs: np.ndarray = field(repr=False, default=None)    # (T + 1, obs_dim) incl. reset obs
    logp: np.ndarray = field(repr=False, default=None)   # (T,) log pi of the taken actions (stochastic)
    corner_events: list = field(default_factory=list)    # R2: env corner_events + 'lap_index', 'decision'

    def lap_time(self, k):
        """Time of lap k (1-based) or None."""
        return self.lap_times_s[k - 1] if len(self.lap_times_s) >= k else None

    @property
    def lap1_s(self):
        return self.lap_time(1)

    @property
    def lap2_s(self):
        return self.lap_time(2)


def flying_lap(policy, env, *, deterministic, seed, setup=None, threads=1):
    """Run one evaluation episode of `env` (DrivingEnv; evaluation mode is forced) with the
    actor of `policy`. `seed`: env reset seed and, for stochastic laps, the torch seed."""
    actor = actor_of(policy)
    e = env.unwrapped
    options = {'evaluation': True}
    if setup is not None:
        options['setup'] = setup
    rec = {k: [] for k in TRACE_KEYS}
    actions, kappa, fz, logps, events = [], [], [], [], []
    with torch_threads(threads), (torch_seed(seed) if not deterministic else _null()):
        obs, _ = env.reset(seed=int(seed), options=options)
        observations = [obs]
        total = 0.
        while True:
            a, logp = act(actor, obs, deterministic)
            obs, r, term, trunc, info = env.step(a)
            observations.append(obs)
            total += r
            st = e.state
            tel = info.get('telemetry')
            rec['s'].append(info['s_track'])
            rec['x'].append(st['x'])
            rec['y'].append(st['y'])
            rec['speed'].append(info['speed'])
            rec['e'].append(info['e_ref'])
            rec['gear'].append(info['gear'])
            rec['slip_rl'].append(st['slip_rl'])
            rec['slip_rr'].append(st['slip_rr'])
            rec['track_position'].append(info.get('track_position', math.nan))
            rec['track_width'].append(info.get('track_width_m', math.nan))
            rec['reward'].append(r)
            rec['lap_index'].append(len(info['line_crossings_s']))
            rec['time_s'].append(info['time_s'])
            rec['shaping'].append(info.get('shaping', 0.))
            rec['progress_m'].append(info['progress_m'])
            rec['corner_bonus'].append(info.get('corner_bonus', 0.))
            for k in OPTIONAL_TRACE_KEYS:
                if k in info:
                    rec.setdefault(k, []).append(info[k])
            for ev in info.get('corner_events', ()):
                events.append(dict(ev, lap_index=len(info['line_crossings_s']), decision=len(actions)))
            actions.append(a)
            kappa.append([tel[f'kappa_{w}'] for w in ('FL', 'FR', 'RL', 'RR')] if tel else [math.nan] * 4)
            fz.append([tel[f'Fz_{w}_N'] for w in ('FL', 'FR', 'RL', 'RR')] if tel else [math.nan] * 4)
            logps.append(math.nan if logp is None else logp)
            if term or trunc:
                break
    trace = {k: np.asarray(v, dtype=np.int64 if k in ('gear', 'lap_index') else np.float64) for k, v in rec.items()}
    trace.update(actions=np.asarray(actions, np.float32), kappa=np.asarray(kappa), Fz=np.asarray(fz))
    laps = [dict(l) for l in info['laps']]
    times = [l['lap_time_s'] for l in laps]
    clean = info['termination'] == 'lap_complete' and len(times) == e.cfg.eval_laps
    return LapReport(clean, times, laps, info['termination'], info['truncation'], len(actions), total,
                     trace, np.asarray(observations, np.float32), np.asarray(logps), events)


@contextmanager
def _null():
    yield


# --- metric helpers -----------------------------------------------------------------------------
def edge_margin(track_position, width_m, half_width_m=1.):
    """(1 - |track_position|) w / 2 - half_width [m] (elementwise)."""
    return (1. - np.abs(track_position)) * np.asarray(width_m) / 2. - half_width_m


def front_lock_fraction(kappa_fl, kappa_fr, threshold=-.12):
    k = np.minimum(np.asarray(kappa_fl), np.asarray(kappa_fr))
    return float(np.mean(k < threshold)) if k.size else math.nan


def spin_upshifts(gear, max_rear_slip, threshold=.12):
    """Number of decisions k >= 1 with gear[k] > gear[k-1] and max |rear slip|[k] > threshold."""
    g = np.asarray(gear)
    up = np.diff(g) > 0
    return int(np.sum(up & (np.asarray(max_rear_slip)[1:] > threshold)))


def progress_jumps(progress_m, time_s, speed):
    """Boolean per decision: Track.path progress of the decision > 2 v dt + 1 m or < -1 m, with
    v = max(speed at its start, at its end); decision 0 starts at the hand-over (progress 0,
    time 0, start speed = its end speed). NaN speeds (non-finite state) never count."""
    p, t, v = (np.asarray(x, dtype=float) for x in (progress_m, time_s, speed))
    if p.size == 0:
        return np.zeros(0, bool)
    dp, dt = np.diff(p, prepend=0.), np.diff(t, prepend=0.)
    vmax = np.maximum(v, np.r_[v[0], v[:-1]])
    return (dp > 2. * vmax * dt + 1.) | (dp < -1.)


def lap_metrics(rep, cfg, lap=2):
    """Metrics of lap `lap` of a LapReport (None where the lap was not reached). cost = legacy
    lap cost (time + smoothness + tracking), cost_r1 = time; shaping_sum = sum of the shaping F
    over the lap's decisions (0 in ref_tracking)."""
    tr = rep.trace
    m = tr['lap_index'] == lap
    out = {'lap': lap, 'decisions': int(m.sum())}
    if lap <= len(rep.laps):
        l = rep.laps[lap - 1]
        out.update({k: float(l[k]) for k in ('lap_time_s', 'time', 'smoothness', 'tracking', 'cost')})
        out['cost_r1'] = float(l.get('cost_r1', l['time']))
        out['smoothness_share'] = float(l['smoothness'] / l['cost']) if l['cost'] else math.nan
    if not m.any():
        return out
    e = np.abs(tr['e'][m])
    slip = np.maximum(np.abs(tr['slip_rl']), np.abs(tr['slip_rr']))
    # the decision before the lap supplies the previous gear of its first decision
    idx = np.flatnonzero(m)                     # contiguous: the lap index never decreases
    lo, hi = max(idx[0] - 1, 0), idx[-1] + 1
    out.update(mean_abs_e=float(np.nanmean(e)), max_abs_e=float(np.nanmax(e)),
               min_edge_margin_m=float(np.nanmin(edge_margin(tr['track_position'][m], tr['track_width'][m],
                                                             cfg.car_half_width_m))),
               front_lock_fraction=front_lock_fraction(tr['kappa'][m, 0], tr['kappa'][m, 1], cfg.front_lock_kappa),
               spin_upshifts=spin_upshifts(tr['gear'][lo:hi], slip[lo:hi], cfg.spin_slip),
               share_abs_e_gt_1m=float(np.mean(e > 1.)), share_abs_e_gt_3m=float(np.mean(e > 3.)))
    if 'shaping' in tr:
        out['shaping_sum'] = float(np.sum(tr['shaping'][m]))
    if 'progress_m' in tr:
        out['progress_jumps'] = int(np.sum(progress_jumps(tr['progress_m'], tr['time_s'], tr['speed'])[m]))
    return out


def soft_mc_returns(rewards, logp, gamma, alpha, n_steps=1):
    """MC_k for every k (module docstring): n_steps = 1 per-step soft MC, n_steps = n the
    n-step-consistent soft MC (entropy at offsets n, 2n, ... only). Rewards and log pi past the
    last decision count as 0. Computed as G_k - alpha E_k with G_k = r_k + gamma G_{k+1} and
    E_k = gamma^n (log pi_{k+n} + E_{k+n}) (E_k = 0 for k + n > T - 1)."""
    r = np.asarray(rewards, dtype=float)
    lp = np.asarray(logp, dtype=float)
    n = int(n_steps)
    if n < 1:
        raise ValueError(f'n_steps must be >= 1, got {n_steps}')
    T = len(r)
    g = np.empty_like(r)
    acc = 0.
    for k in range(T - 1, -1, -1):
        acc = r[k] + gamma * acc
        g[k] = acc
    ent = np.zeros_like(r)
    gn = gamma ** n
    for k in range(T - 1 - n, -1, -1):
        ent[k] = gn * (lp[k + n] + ent[k + n])
    return g - alpha * ent


def mc_indices(n, failed, stride=100, min_left=600):
    """Decisions k = 0, stride, 2 stride, ... with >= min_left decisions left (k .. n-1 counts
    n - k), or all of them if the episode ended in a failure."""
    ks = np.arange(0, n, stride)
    return ks if failed else ks[n - ks >= min_left]


def q_values(critic, obs, actions):
    """(Q_min, Q_mean) arrays for batches of (obs, action)."""
    with th.no_grad():
        dev = getattr(critic, 'device', None)
        qs = th.cat(critic(th.as_tensor(np.asarray(obs, np.float32), device=dev),
                           th.as_tensor(np.asarray(actions, np.float32), device=dev)), dim=1).cpu()
    return qs.min(1).values.numpy().astype(float), qs.mean(1).numpy().astype(float)


def q_vs_mc(critic, obs, actions, rewards, logp, *, gamma, alpha, failed, stride=100, min_left=600, n_steps=1):
    """Pairs (Q(s_k, a_k), MC_k, MC^n_k) for one episode; obs[k] / actions[k] / rewards[k] /
    logp[k] per decision k; n_steps = the critic's n-step horizon (model.n_steps). Returns dict
    of arrays (empty if no k qualifies): k, q_min, q_mean, mc (per-step), mc_nstep, n_steps."""
    ks = mc_indices(len(rewards), failed, stride, min_left)
    if len(ks) == 0:
        z = np.zeros(0)
        return {'k': ks, 'q_min': z, 'q_mean': z, 'mc': z, 'mc_nstep': z, 'n_steps': int(n_steps)}
    mc = soft_mc_returns(rewards, logp, gamma, alpha)[ks]
    mcn = soft_mc_returns(rewards, logp, gamma, alpha, n_steps)[ks]
    q_min, q_mean = q_values(critic, np.asarray(obs)[ks], np.asarray(actions)[ks])
    return {'k': ks, 'q_min': q_min, 'q_mean': q_mean, 'mc': mc, 'mc_nstep': mcn, 'n_steps': int(n_steps)}


def summarize_q_mc(pairs):
    """Mean differences and ratios over a list of q_vs_mc results, against the per-step soft MC
    (keys without suffix) and the n-step-consistent soft MC (suffix '_nstep')."""
    cat = lambda key: np.concatenate([p[key] for p in pairs]) if pairs else np.zeros(0)
    q_min, q_mean, mc = cat('q_min'), cat('q_mean'), cat('mc')
    if mc.size == 0:
        return {'n': 0}
    mcn = cat('mc_nstep')
    ratio = lambda q, m: float(q.mean() / m.mean()) if m.mean() != 0 else math.nan
    return {'n': int(mc.size), 'n_steps': int(pairs[0]['n_steps']),
            'mc_mean': float(mc.mean()), 'q_min_mean': float(q_min.mean()),
            'q_mean_mean': float(q_mean.mean()), 'q_min_minus_mc': float((q_min - mc).mean()),
            'q_mean_minus_mc': float((q_mean - mc).mean()), 'q_min_ratio': ratio(q_min, mc),
            'q_mean_ratio': ratio(q_mean, mc),
            'mc_nstep_mean': float(mcn.mean()), 'q_min_minus_mc_nstep': float((q_min - mcn).mean()),
            'q_mean_minus_mc_nstep': float((q_mean - mcn).mean()), 'q_min_ratio_nstep': ratio(q_min, mcn),
            'q_mean_ratio_nstep': ratio(q_mean, mcn)}


# --- probe ---------------------------------------------------------------------------------------
@dataclass
class ProbeReport:
    progress_m: list
    causes: list
    mean_progress_m: float
    wall_s: float


def make_probe_starts(env, gcfg):
    """CollapseGuard start set: s_k = k L / n + offset on Track.path, reset seed seed_base + k;
    a start whose settle raises is shifted by start_shift_m (up to max_start_shifts times)."""
    L = float(env.unwrapped.track.length)
    starts = []
    for k in range(gcfg.n_starts):
        s = k * L / gcfg.n_starts + gcfg.start_offset_m
        for shift in range(gcfg.max_start_shifts + 1):
            try:
                env.reset(seed=gcfg.seed_base + k, options={'start_s': s % L})
                break
            except RuntimeError:
                s += gcfg.start_shift_m
        else:
            raise RuntimeError(f'probe start {k}: no settle-able start found')
        starts.append({'k': k, 's': float(s % L), 'seed': gcfg.seed_base + k, 'shifts': shift})
    return starts


def probe(policy, env, starts, *, threads=1):
    """Deterministic probe episodes (env: training mode, max_episode_s = probe length) from
    `starts`; progress = Track.path distance driven [m]."""
    t0 = time.perf_counter()
    actor = actor_of(policy)
    progress, causes = [], []
    with torch_threads(threads):
        for st in starts:
            obs, _ = env.reset(seed=st['seed'], options={'start_s': st['s']})
            while True:
                a, _ = act(actor, obs, True)
                obs, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            progress.append(float(info['progress_m']))
            causes.append(info['termination'] or info['truncation'])
    return ProbeReport(progress, causes, float(np.mean(progress)), time.perf_counter() - t0)


# --- full evaluation (DrivingEvalCallback) -------------------------------------------------------
def save_lap_npz(rep, path):
    tr = rep.trace
    np.savez_compressed(path, **{k: tr[k] for k in tr}, lap_times_s=np.asarray(rep.lap_times_s),
                        clean=rep.clean, termination=str(rep.termination))


def lap_corners(rep, table, lap=2):
    """R2: {unit name: {v_exit, v_qss_exit, rho, bonus, kind}} of the exit crossings in lap `lap`
    and their bonus sum."""
    out = {}
    for ev in rep.corner_events:
        if ev['lap_index'] == lap:
            out[table.units[ev['unit']]['name']] = {k: ev[k] for k in ('v_exit', 'v_qss_exit', 'rho', 'bonus', 'kind')}
    return out, float(sum(v['bonus'] for v in out.values()))


def _in_span(s, a, b, length):
    """s (array) inside [a, b] on a lap of `length` (the span may wrap through 0)."""
    return (np.asarray(s, dtype=float) - a) % length <= (b - a) % length


def _pedals(actions, pedal_deadzone, throttle_remap=None):
    """(throttle, brake) pedals in [0, 1] of env actions (demo_driver.action_to_inputs); `throttle_remap` (R6)
    maps the throttle with demo_driver.throttle_pedal, None = the R3 map below, unchanged."""
    a = np.asarray(actions, dtype=float).reshape(-1, 3)
    if throttle_remap is not None:
        from .config import check_throttle_remap
        from .demo_driver import throttle_pedal
        check_throttle_remap(throttle_remap, pedal_deadzone)
        return np.asarray(throttle_pedal(a[:, 1], throttle_remap), dtype=float), np.clip((a[:, 2] + .5) / 1.5, 0., 1.)
    if pedal_deadzone:
        return np.clip((a[:, 1] + .5) / 1.5, 0., 1.), np.clip((a[:, 2] + .5) / 1.5, 0., 1.)
    return (a[:, 1] + 1.) / 2., (a[:, 2] + 1.) / 2.


FULL_THROTTLE_99 = .99           # R6: full_throttle_share_99 threshold (throttle pedal)
DEFAULT_SAT_ACTION = .85         # R6: throttle action threshold of throttle_action_share_above_sat without a remap


def span_qss_time(table, s0, s1, step_m=1.):
    """Integral of ds / v_qss(s) [s] along Track.path from s0 forward to s1 (wraps), corner-table speed, midpoint
    rule on <= step_m sub-intervals."""
    L = float(table.length)
    d = (float(s1) - float(s0)) % L
    if d <= 0.:
        return 0.
    n = max(1, int(math.ceil(d / step_m)))
    h = d / n
    mid = float(s0) + h * (np.arange(n) + .5)
    return float(np.sum(h / np.asarray(table.speed(mid), dtype=float)))


def straight_times(tr, lap_mask, span, table):
    """(time_s, qss_time_s) on the straight `span` = in-span mask over the lap's decisions (module docstring): per
    contiguous run of in-span decisions j0..j1 (trace indices), time t[j1] - t[j0 - 1] and the QSS time over
    s[j0 - 1] -> s[j1]; summed over runs. Decision 0 of the trace has no predecessor: it starts at its own end
    (counted from there). (None, None) without in-span decisions."""
    idx = np.flatnonzero(lap_mask)[span]
    if idx.size == 0:
        return None, None
    t, s = tr['time_s'], tr['s']
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    time_s = qss_s = 0.
    for r in runs:
        a, b = (r[0] - 1 if r[0] > 0 else r[0]), r[-1]
        time_s += float(t[b] - t[a])
        qss_s += span_qss_time(table, s[a], s[b])
    return time_s, qss_s


def lap_r4(rep, table, cfg, *, pedal_deadzone, lap=2, entry_exit=True, throttle_remap=None):
    """R4 metrics of lap `lap` (module docstring): (per-unit dict, lap dict). `throttle_remap`: the run's
    EnvConfig.throttle_remap (R6), so pedal metrics read the executed pedals."""
    tr = rep.trace
    L = float(table.length)
    m = tr['lap_index'] == lap
    s, v = tr['s'][m], tr['speed'][m]
    thr, brk = _pedals(tr['actions'][m], pedal_deadzone, throttle_remap)
    order = np.arange(int(m.sum()))
    units = {}
    sums = {'entry_sum': 0., 'exit_sum': 0., 'taken_back': 0.}
    K = len(table.units)
    for k, u in enumerate(table.units):
        name = u['name']
        d = {}
        if entry_exit:
            d.update(rho_in=None, g_in=None, kind_in=None, bonus_in=0., rho_out=None, g_out=None, kind_out=None,
                     bonus_out=0., taken_back=0.)
        prev_exit = table.units[k - 1]['exit_m'] if K > 1 else u['start_m'] - 300.
        zone = _in_span(s, prev_exit, u['apexes_m'][0], L) & (brk >= cfg.brake_pedal)
        if zone.any():
            s_on = float(s[order[zone][0]])
            d['brake_onset_m'] = float((s_on - u['start_m'] + L / 2) % L - L / 2)
        else:
            d['brake_onset_m'] = None
        win = _in_span(s, u['start_m'], u['exit_m'], L)
        d['v_min_m_s'] = float(np.nanmin(v[win])) if win.any() else None
        units[name] = d
    if entry_exit:
        for ev in rep.corner_events:
            if ev['lap_index'] != lap:
                continue
            d = units[table.units[ev['unit']]['name']]
            if ev['kind'] == 'taken_back':
                d['taken_back'] += -ev['bonus']
                sums['taken_back'] += -ev['bonus']
                continue
            io = 'in' if ev.get('point') == 'entry' else 'out'
            d.update({f'rho_{io}': ev['rho'], f'g_{io}': ev['g'], f'kind_{io}': ev['kind'], f'bonus_{io}': ev['bonus']})
            sums['entry_sum' if io == 'in' else 'exit_sum'] += ev['bonus']
    straights = {}
    tot = {'time_s': 0., 'qss_time_s': 0.}
    for k, u in enumerate(table.units):
        nxt = table.units[(k + 1) % K]
        sm = _in_span(s, u['exit_m'], nxt['start_m'], L)
        g = tr['g_v'][m][sm] if 'g_v' in tr else np.zeros(0)
        t_s, q_s = straight_times(tr, m, sm, table)
        straights[f'S{k + 1}'] = {
            'mean_g': float(np.nanmean(g)) if g.size else None,
            'full_throttle_share': float(np.mean(thr[sm] >= cfg.full_throttle_pedal)) if sm.any() else None,
            'full_throttle_share_99': float(np.mean(thr[sm] >= FULL_THROTTLE_99)) if sm.any() else None,
            'brake_share': float(np.mean(brk[sm] >= cfg.brake_pedal)) if sm.any() else None,
            'top_speed': float(np.nanmax(v[sm])) if sm.any() else None,
            'time_s': t_s, 'qss_time_s': q_s, 'time_lost_s': None if t_s is None else t_s - q_s}
        if t_s is not None:
            tot['time_s'] += t_s
            tot['qss_time_s'] += q_s
    sat = DEFAULT_SAT_ACTION if throttle_remap is None else float(throttle_remap[1])
    a_thr = np.asarray(tr['actions'][m], dtype=float).reshape(-1, 3)[:, 1]
    out = dict(sums, terms_sum=sums['entry_sum'] + sums['exit_sum'] - sums['taken_back'],
               straights_time_s=tot['time_s'], straights_qss_time_s=tot['qss_time_s'],
               straights_time_lost_s=tot['time_s'] - tot['qss_time_s'], throttle_sat_action=sat,
               throttle_action_share_above_sat=float(np.mean(a_thr > sat)) if a_thr.size else None,
               mean_g=float(np.nanmean(tr['g_v'][m])) if 'g_v' in tr and m.any() else None,
               shaping_v_sum=float(np.sum(tr['shaping_v'][m])) if 'shaping_v' in tr else None,
               **({'line_penalty_sum': float(np.sum(tr['line_penalty'][m]))} if 'line_penalty' in tr else {}),
               shaping_e_sum=float(np.sum(tr['shaping'][m])),
               front_lock_fraction=front_lock_fraction(tr['kappa'][m, 0], tr['kappa'][m, 1], cfg.front_lock_kappa)
               if m.any() else None, straights=straights)
    if not entry_exit:
        for k in ('entry_sum', 'exit_sum', 'taken_back', 'terms_sum'):
            out.pop(k)
    return units, out


def evaluate_model(model, envs, cfg, *, laps_path=None):
    """Deterministic 2-lap run on envs['eval_det'] + cfg.stochastic_laps 1-lap runs on
    envs['eval_sto'] (torch seeds cfg.seed + k) + Q vs MC on the stochastic episodes.
    Returns a JSON-ready dict. R2 additions when the eval env pays the corner bonus (module
    docstring)."""
    t0 = time.perf_counter()
    det_env = getattr(envs['eval_det'], 'unwrapped', envs['eval_det'])
    table = getattr(det_env, 'corners', None) if getattr(det_env, '_tracker', None) is not None else None
    w = float(getattr(model, 'bonus_weight', 0.) or 0.) if table is not None else 0.
    det = flying_lap(model, envs['eval_det'], deterministic=True, seed=cfg.seed)
    if laps_path is not None:
        save_lap_npz(det, laps_path)
    out = {'det_clean': det.clean, 'det_termination': det.termination, 'det_truncation': det.truncation,
           'det_lap_times_s': [float(t) for t in det.lap_times_s],
           'det_end_s': float(det.trace['s'][-1]) if len(det.trace.get('s', ())) else None,
           'lap1_s': det.lap1_s, 'lap2_s': det.lap2_s,
           'lap_diff_s': abs(det.lap1_s - det.lap2_s) if det.lap2_s is not None else None,
           'det_return': det.episode_return, 'det_decisions': det.decisions,
           'lap2': lap_metrics(det, cfg, lap=2)}
    env_cfg = det_env.cfg if hasattr(det_env, 'cfg') else None
    r4 = env_cfg is not None and env_cfg.r4 and getattr(det_env, 'corners', None) is not None
    if r4:
        units, lap = lap_r4(det, det_env.corners, cfg, pedal_deadzone=env_cfg.pedal_deadzone,
                            entry_exit=env_cfg.entry_exit_on, throttle_remap=getattr(env_cfg, 'throttle_remap', None))
        out.update(lap2_entry_exit=units, lap2_r4=lap)
    if table is not None:
        if env_cfg is not None and env_cfg.entry_exit_on:
            out.update(det_bonus_sum=float(np.sum(det.trace['corner_bonus'])), lap2_bonus_sum=out['lap2_r4']['terms_sum'])
        else:
            corners, bsum = lap_corners(det, table)
            out.update(det_bonus_sum=float(np.sum(det.trace['corner_bonus'])), lap2_corners=corners, lap2_bonus_sum=bsum)
        sto_corners = {u['name']: {'passes': 0, 'crashes': 0} for u in table.units}
    critic = critic_of(model)
    alpha, gamma = float(model.alpha), float(model.gamma)
    n_steps = int(getattr(model, 'n_steps', 1) or 1)          # SB3 n-step horizon of the critic target
    sto, pairs, logps = [], [], []
    from .env import FAILURES
    for k in range(cfg.stochastic_laps):
        rep = flying_lap(model, envs['eval_sto'], deterministic=False, seed=cfg.seed + k)
        sto.append({'clean': rep.clean, 'lap_s': rep.lap1_s, 'termination': rep.termination,
                    'truncation': rep.truncation})
        rewards = rep.trace['reward']
        if table is not None:
            from .env import TERMINAL_FAILURES
            fail_s = float(rep.trace['s'][-1]) if rep.termination in TERMINAL_FAILURES and len(rep.trace['s']) else None
            sto[-1]['fail_s'] = fail_s
            for ev in rep.corner_events:
                if ev.get('point', 'exit') == 'exit' and ev['kind'] != 'taken_back':
                    sto_corners[table.units[ev['unit']]['name']]['passes'] += 1
            u = None if fail_s is None else table.unit_at(fail_s)
            if u is not None:
                sto_corners[table.units[u]['name']]['crashes'] += 1
            if w != 0.:
                rewards = rewards + w * rep.trace['corner_bonus']
        logps.append(rep.logp)
        with torch_threads(1):
            pairs.append(q_vs_mc(critic, rep.obs[:-1], rep.trace['actions'], rewards, rep.logp,
                                 gamma=gamma, alpha=alpha, failed=rep.termination in FAILURES,
                                 stride=cfg.q_mc_stride, min_left=cfg.q_mc_min_left, n_steps=n_steps))
    clean_laps = [s['lap_s'] for s in sto if s['clean']]
    env_cfg = getattr(getattr(envs['eval_det'], 'unwrapped', None), 'cfg', None)
    out.update(reward_mode=env_cfg.reward.mode if env_cfg is not None else None,
               sto_laps=sto, sto_clean=len(clean_laps), sto_n=len(sto),
               sto_clean_rate=len(clean_laps) / len(sto) if sto else math.nan,
               sto_lap_mean_s=float(np.mean(clean_laps)) if clean_laps else None,
               q_vs_mc=summarize_q_mc(pairs), alpha=alpha,
               policy_entropy=float(-np.mean(np.concatenate(logps))) if logps else math.nan,
               n_updates=int(model._n_updates), eval_wall_s=time.perf_counter() - t0)
    if table is not None:
        out.update(sto_corners=sto_corners, q_vs_mc_bonus_w=w)
    return out


# --- M1 per-track evaluation fields (docs/specs/MONZA_driver_m1.md §3) --------------------------------
def failure_site(s, units, length):
    """Where Track.path station s [m] lies relative to the corner units (dicts with name, start_m, exit_m, apexes_m;
    windows may wrap through 0): inside a window -> {where: name, in_window, m_from_start, m_from_last_apex (+ =
    after it)}; else {where: 'after <name>', m_after_exit, m_to_next_start} of the unit whose exit precedes s.
    (Moved here from scripts/track_transfer_probe.py, unchanged.)"""
    s, L = float(s) % length, float(length)
    for u in units:
        d = (s - u['start_m']) % L
        if d <= (u['exit_m'] - u['start_m']) % L:
            a = (u['apexes_m'][-1] - u['start_m']) % L
            return {'s_m': s, 'where': u['name'], 'in_window': True, 'm_from_start': d, 'm_from_last_apex': d - a}
    prev = min(units, key=lambda u: (s - u['exit_m']) % L)
    nxt = min(units, key=lambda u: (u['start_m'] - s) % L)
    return {'s_m': s, 'where': f"after {prev['name']}", 'in_window': False, 'm_after_exit': (s - prev['exit_m']) % L,
            'next': nxt['name'], 'm_to_next_start': (nxt['start_m'] - s) % L}


def transfer_fields(rec, table, qss_line_s):
    """M1 fields of an evaluate_model record `rec` (every completed lap is clean: off-track ends the episode):
    det_flying_s = deterministic laps 2.. [s], det_fastest_s (None without a flying lap), det_n_flying, sto_fastest_s /
    sto_mean_clean_s over the clean stochastic laps [s] (None without one), gap = det_fastest_s / qss_line_s (QSS lap on
    xi_ref [s], e.g. table.lap_time_s), fail_sites = {'det': failure_site of the deterministic end (None if all laps
    completed), 'sto': {where: count}} with failure_site's 'where' (unit name or 'after <unit>'). `table`: the track's
    corner table (None: no fail sites). Returns a new dict."""
    from .env import TERMINAL_FAILURES
    flying = [float(t) for t in (rec.get('det_lap_times_s') or [])[1:]]
    clean = [float(s['lap_s']) for s in rec.get('sto_laps') or () if s.get('clean') and s.get('lap_s') is not None]
    fastest = min(flying) if flying else None
    out = {'det_flying_s': flying, 'det_fastest_s': fastest, 'det_n_flying': len(flying),
           'sto_fastest_s': min(clean) if clean else None,
           'sto_mean_clean_s': float(np.mean(clean)) if clean else None,
           'qss_line_s': float(qss_line_s), 'gap': None if fastest is None else fastest / float(qss_line_s)}
    if table is not None:
        L = float(table.length)
        det = None
        if rec.get('det_termination') in TERMINAL_FAILURES and rec.get('det_end_s') is not None:
            det = failure_site(rec['det_end_s'], table.units, L)
        sto = {}
        for s in rec.get('sto_laps') or ():
            if s.get('fail_s') is not None:
                where = failure_site(s['fail_s'], table.units, L)['where']
                sto[where] = sto.get(where, 0) + 1
        out['fail_sites'] = {'det': det, 'sto': sto}
    return out
