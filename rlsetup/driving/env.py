"""DrivingEnv (D1): the xi_ref-following driving environment on `ocd_lap.env.OCDRacingEnv`.

Spec docs/specs/D1_driving_env.md as amended by docs/specs/D1_review.md (R1-R9); reward mode
'time_pbrs' per docs/specs/R1_time_optimal.md.

Reuses OCDRacingEnv.step for physics (10 x 2 ms OCD steps per 50 Hz base tick), off-track /
non-finite / lap termination, truncation and reward (1)
    r = a ds - b dt (1 + du^T W du) - c e^2        per base tick, du in action units / s
and overrides only `_line_errors` (offsets to xi_ref instead of Track.path, cached per physics
step), `_observation`, `to_inputs` (pedal deadzone), `reset` and the observation space.
RewardConfig.mode selects the reward:
  'ref_tracking' (default)  reward (1) above and the failure rules below; bit-identical to the
               code that trained full1 (tests/test_r1.py golden hash).
  'time_pbrs'  R1: per base tick r = a ds - b dt - [terminal failure] P (P = penalty_const), and
               per decision the shaping F = gamma Phi(s') - Phi(s), Phi(s) = -shaping_k |e(s)|, e at
               the decision-boundary state (= obs[9] * e_scale_m), gamma = RewardConfig.gamma (the
               learner's discount). Phi(s') = 0 after a terminal failure (off track, non-finite,
               wrong way); real Phi(s') after a truncation (time limit, stall) or lap_complete.
               A stall is a truncation (truncation 'stall', termination None, no penalty).
               Smoothness and tracking are still computed and logged (step_cost, laps), not
               rewarded; the episode return includes the shaping, so it is not a lap score.

action       [steering, throttle, brake] in [-1, 1]^3, absolute (clipped to it); steering * the car's
             lock `steer_max_rad` (demo_driver.steer_lock_rad: 0.6 rad = ocd_lap.env.MAX_STEER_RAD
             for every car before sf70h_f1, 0.30 rad for sf70h_f1), + = left;
             pedals per `EnvConfig.pedal_deadzone` (see demo_driver.action_to_inputs) and, for the
             throttle, `EnvConfig.throttle_remap` (R6, docs/specs/R6_throttle_remap.md: R3 map up to the
             knee k, then pedal 1 at a = s; the settle driver uses the same map). Under the remap the legacy
             smoothness (du on raw actions) and therefore the legacy lap `cost` / `smoothness` are not
             comparable with runs without it; `cost_r1` (= time) is, and the time_pbrs reward never
             contains du (the remap is refused with ref_tracking). Each action
             is held for `action_repeat` base ticks (default 2 -> 25 Hz decisions); the decision's
             reward is the sum of the base-tick rewards; it stops early if a tick ends the episode.
progress     Track.path arc length (driver-independent; the same for every xi_ref). e and the
             heading error are relative to xi_ref (`ReferenceLine`, EnvConfig.reference: 'path',
             'raceline' or 'csv:<repo-relative path>'), e positive = left.
failure      off track (4.2 x 2.0 m footprint), non-finite state, stall (speed < 3 m/s for > 2 s)
             or wrong way (|heading error| > 90 deg): terminated, reward - P,
             P = P0 + kappa (c / 0.02 s) (T_rec / 3) e_exit^2 (RewardConfig.failure_penalty).
             e_exit for a non-finite state is the last finite offset. (time_pbrs: see above;
             FAILURES keeps the stats meaning incl. stall, TERMINAL_FAILURES are the terminal ones.)
truncation   max_episode_s after hand-over (training) / eval_max_s (evaluation): truncated=True.
             Both must be whole multiples of the decision period (checked in __init__).
             The base env's lap-completion check is put out of reach (progress starts at -1e7 m):
             in training finishing a lap is not an MDP terminal state for the driver; in
             evaluation the episode ends ('lap_complete', terminated) when this env has recorded
             all eval_laps + 1 line crossings (one distance counter decides both, QA MINOR 3).
reset        training: s0 ~ U[0, L) on Track.path, car placed on xi_ref abeam s0 with xi_ref
             heading at v0 = f * min v_qss over [s0, s0 + f v_qss(s0) settle_s + 50 m],
             f ~ U(0.3, 0.7); then `settle_s` (2 s) of the demo driver holding v0 (not part of the
             episode); resampled if the settle leaves the track. evaluation: s0 = eval_run_in_m
             before the line (s = 0), f = 0.5, then `eval_laps` timed laps; line crossings are
             interpolated between base ticks (as ocd_lap.simulation.drive); lap 2 is the flying lap.
             options: 'setup', 'evaluation', 'start_pose' (StartPose, explicit), 'start_s',
             'start_speed', 'settle_trace' (sum of the four Fz per settle decision).
info         s_track, s_ref, e_ref, heading_error, speed, progress_m (since hand-over), time_s,
             gear, termination ('off_track' | 'nonfinite' | 'stall' | 'wrong_way' |
             'lap_complete' | None), truncation ('time_limit' | 'stall' (time_pbrs) | None),
             step_cost / episode_cost (progress a ds, time b dt, smoothness b dt du^T W du,
             tracking c e^2, penalty P; the same components in both modes, only P differs),
             shaping (F of this decision, 0 in ref_tracking), phi (Phi(s')), episode_shaping,
             reward_mode, obs_clipped; evaluation: line_crossings_s, laps (per-lap time and cost
             components, cost = time + smoothness + tracking in both modes (the legacy lap cost),
             cost_r1 = time (the R1 lap cost); shaping and P never enter laps),
             track_position (-1 right ... +1 left edge) and track_width_m (finite states only);
             telemetry (backend.get_telemetry()) only with record_telemetry. On a non-finite
             state e_ref, heading_error and speed are NaN.
R2 training aids (docs/specs/R2_review.md; both off by default, and then nothing here changes):
  corner_bonus  the returned reward stays exactly the configured reward (bit-identical with the
             bonus on or off). The env adds info corner_bonus (unweighted bonus paid by this
             decision, 0 if none), episode_corner_bonus and, only when an exit is crossed,
             corner_events [{unit, kind 'paid' | 'forfeit' | 'exit_unpaid', v_exit, v_qss_exit, rho,
             bonus}] (corners.CornerTracker, crossings per 50 Hz tick, at most one payment per
             unit and pass; a decision ending in a terminal failure forfeits its crossings).
             Evaluation envs report the same (logging only).
  focus      training resets without explicit start options: with probability focus.fraction
             (once FocusedStartCallback has pushed weights via set_focus_weights; before that no
             extra random draw, so the start stream is unchanged) a 50 m bin
             b ~ P, target x = window start of the corner unit containing the bin centre (else the
             bin start), hand-over target s_h = x - d, d ~ U(lead_m), f ~ U(speed_fraction),
             s0 = s_h - f v_qss(s_h) settle_s, v0 by the usual rule; up to focus.max_attempts
             settles, then a uniform start (focus_fallback). Reset info start adds focused,
             focus_bin, focus_target_s, handover_to_target_m (signed, - = before x), focus_fallback.
R4 (docs/specs/R4_review.md; speed_profile.py):
  speed potential  reward.speed_k > 0 (time_pbrs): per decision also shaping_v = gamma Phi_v(s') -
             Phi_v(s), Phi_v = speed_k g(v, v_qss(s)) at the decision-boundary state (s = self.s,
             v = |(v_x, v_y)|, v_qss = CornerTable.speed), Phi_v(s') = 0 after a terminal failure
             (as Phi). Added to the reward after the Phi shaping; info shaping_v, phi_v (Phi_v(s')),
             g_v (g at s', NaN on a non-finite state), episode_shaping_v. speed_k = 0: nothing is
             computed (reward bit-identical).
  entry_exit corner_bonus.mode 'entry_exit': info corner_bonus is the signed per-decision sum of the
             entry / exit terms and take-backs (speed_profile.EntryExitTracker); corner_events carry
             'point'; episode_corner_taken_back / episode_corner_takebacks. The reward is unchanged.
Corner line penalty (reward.line_k > 0, time_pbrs; config.RewardConfig): per base tick whose end lies in a
             corner window, min(line_k max(0, |e| - line_free_m), line_cap) max(0, ds) is subtracted
             from the tick reward (not from any lap cost). info line_penalty (this decision),
             episode_line_penalty. line_k = 0: nothing computed (reward bit-identical).
Observation (fixed scales, clipped to +-ObsConfig.clip; ObsConfig documents the scales):
    ego (9): speed, v_x, v_y, yaw rate, a_x, a_y (body frame: a_x = dv_x/dt - r v_y,
             a_y = dv_y/dt + r v_x over the last decision, r and v at the interval midpoint),
             actual steer angle, rear slip ratios RL, RR
    e, heading error, lateral track position (-1 right edge ... +1 left edge)
    preview: N stations at d_k = 300 (k/N)^1.5 m ahead on Track.path: xi_ref, left-edge and
             right-edge points in the car frame (x forward, y left), divided by max(d_k, 10 m)
    last action (3); [gear / 8 if obs_gear]; history: (ego, last action) of the previous
    history - 1 decisions, newest first; entries not yet filled by the settle phase hold
    (ego at placement, nothing pressed [0, -1, -1]).
"""
from collections import deque
import hashlib
import math
import gymnasium as gym
import numpy as np
from ocd_lap.backend import OCDBackend, StartPose, DT
from ocd_lap.env import OCDRacingEnv, RewardWeights
from ocd_lap.simulation import CONTROL_STEPS
from ..ac import is_ac_car
from .backends import make_backend
from .config import EnvConfig
from .demo_driver import DemoDriver, action_to_inputs, steer_lock_rad
from .reference import ReferenceLine, track_grid
from . import qss_profile, setups
from .corners import CornerTracker, settle_events
from .speed_profile import EntryExitTracker, speed_potential

EGO_SIZE = 9
NO_LAP_PROGRESS_M = -1e7       # training: base progress start, lap completion out of reach
FAILURES = ('off_track', 'nonfinite', 'stall', 'wrong_way')    # stats meaning: episode ended badly
TERMINAL_FAILURES = ('off_track', 'nonfinite', 'wrong_way')    # time_pbrs: terminal, P, Phi(s') = 0
COST_KEYS = ('progress', 'time', 'smoothness', 'tracking', 'penalty')


def body_accelerations(prev, cur, dt):
    """Body-frame (a_x, a_y) [m/s^2] from two (v_x, v_y, yaw rate) samples dt [s] apart.
    In the rotating car frame a_x = dv_x/dt - r v_y and a_y = dv_y/dt + r v_x; r, v_x, v_y are
    taken at the interval midpoint. Steady circle: a_y = v r."""
    vx = (prev[0] + cur[0]) / 2
    vy = (prev[1] + cur[1]) / 2
    r = (prev[2] + cur[2]) / 2
    return (cur[0] - prev[0]) / dt - r * vy, (cur[1] - prev[1]) / dt + r * vx


def _zero_costs():
    return dict.fromkeys(COST_KEYS, 0.)


def throttle_obs_indices(cfg):
    """Observation indices that hold a throttle ACTION (R6 relabel, docs/specs/R6_throttle_remap.md §2.1): the last
    action's throttle and the throttle of each of the history - 1 stacked (ego, last action) entries, for
    EnvConfig `cfg` (n_preview, history, obs_gear). bcn_f1_r5 (obs 159): [133, 145, 157]."""
    o = cfg.obs
    last = EGO_SIZE + 3 + 6 * o.n_preview                     # last action block
    hist = last + 3 + int(cfg.obs_gear)                       # first history entry
    return [last + 1] + [hist + j * (EGO_SIZE + 3) + EGO_SIZE + 1 for j in range(o.history - 1)]


def post_apex_weight(table, s, k, blend_m, split_m=None):
    """R5 apex split (docs/specs/R5_apex_split.md §2): weight of the 'after the apex' terms at s in window k
    of CornerTable `table`, d = ((s - b_k) mod L) - ((A_k - b_k) mod L), w = clip((d + blend_m / 2) / blend_m,
    0, 1), b_k = window start, A_k = the unit's last apex, or `split_m` if given (a manual split point). Offsets are taken from the window start, so windows
    wrapping through s = 0 work. Lives here, not in corners.py: corners.py's sha256 is part of the corner
    table cache key."""
    u, L = table.units[k], table.length
    a = u['apexes_m'][-1] if split_m is None else float(split_m)
    d = (float(s) - u['start_m']) % L - (a - u['start_m']) % L
    return min(1., max(0., (d + blend_m / 2.) / blend_m))


class DrivingEnv(OCDRacingEnv):
    def __init__(self, config=EnvConfig(), *, setup=None, track=None, reference=None, qss=None, corners=None):
        """`setup`: default car setup (None = the named setup `config.setup`, p0 = `Setup()` by
        default); `track`: optional prebuilt
        `ocd_lap.track.Track` (build it once in the main process before vector-env workers
        start, R1; OCDRacingEnv.__init__ still loads the track by name, which only reads the
        safe-line cache once it is valid); `reference`: `ReferenceLine` (default: config.reference);
        `qss`: `QSSProfile` (default: the cached p0 profile); `corners`: `corners.CornerTable`
        (R2; built here from the caches if None and corner_bonus or focus is enabled)."""
        cfg = self.cfg = config
        if not (isinstance(cfg.action_repeat, int) and cfg.action_repeat >= 1):
            raise ValueError('action_repeat must be a positive integer')
        lo, hi = cfg.start_speed_fraction
        if not (0. < lo <= hi) or cfg.settle_s < 0 or cfg.eval_laps < 1 or cfg.max_start_attempts < 1:
            raise ValueError('invalid start/settle/evaluation settings')
        rw = cfg.reward
        weights = RewardWeights(a=rw.a, b=rw.b, w=tuple(rw.w), c=rw.c, off_track_penalty=0.)
        if not all(math.isfinite(x) and x >= 0 for x in (rw.penalty_base, rw.penalty_kappa, rw.recovery_time_s)):
            raise ValueError('penalty constants must be finite and nonnegative')
        self.dt_tick = CONTROL_STEPS * DT
        self.decision_dt = cfg.action_repeat * self.dt_tick
        for name in ('max_episode_s', 'eval_max_s'):   # QA MINOR 2: no partial last decision
            n = getattr(cfg, name) / self.decision_dt
            if not (math.isfinite(n) and n >= 1 and abs(n - round(n)) <= 1e-9 * max(1., n)):
                raise ValueError(f'{name} must be a positive multiple of the decision period '
                                 f'{self.decision_dt:g} s')
        setup = setups.get(cfg.setup) if setup is None else setup   # p0 by default (DECISIONS #4); never OCD's shipped car
        super().__init__(cfg.track if track is None else track.name, setup,
                         vmax=cfg.track_vmax_mps if track is None else track.vmax,
                         max_time_s=cfg.max_episode_s, weights=weights,
                         backend_factory=lambda: make_backend(cfg))
        if track is not None:
            self.track = track
        self.steer_max_rad = steer_lock_rad(cfg.car)   # action +-1 -> +-lock [rad] (= OCD's actuator limit)
        self.ref = reference if reference is not None else ReferenceLine.for_track(self.track, cfg.reference)
        self.grid = track_grid(self.track, self.ref, cfg.obs.grid_m)
        self.qss = qss if qss is not None else qss_profile.for_env(self.track, cfg)
        # Line the scripted drivers follow (start placement, settle, demonstrations, evaluation
        # start): xi_ref ('path' or a 'csv:' line), except for the raceline, which does not fit the
        # car everywhere; then Track.path, the safe line (whose arc length is the env's track
        # position self.s).
        self.drive_line = ReferenceLine.from_track_path(self.track) if cfg.reference == 'raceline' else self.ref
        self.settle_driver = DemoDriver(self.drive_line, cfg.demo, pedal_deadzone=cfg.pedal_deadzone,
                                        control_dt_s=self.decision_dt, car=cfg.car, throttle_remap=cfg.throttle_remap)
        o = cfg.obs
        k = np.arange(1, o.n_preview + 1)
        self.preview_d = o.preview_horizon_m * (k / o.n_preview) ** o.preview_exponent
        self.preview_scale = np.maximum(self.preview_d, o.preview_min_scale_m)[:, None]
        n = (EGO_SIZE + 3 + 6 * o.n_preview + 3 + int(cfg.obs_gear)
             + (o.history - 1) * (EGO_SIZE + 3))
        self.observation_space = gym.spaces.Box(-o.clip, o.clip, (n,), np.float32)
        self._dummy_obs = np.zeros(n, np.float32)
        self._in_step = False
        self._episode = 0
        self._err_key = None
        self.obs_clipped_total = self.obs_values_total = 0
        self.evaluation = cfg.evaluation
        # R2 training aids and R4 terms (None / unused when disabled)
        self.corners = None
        if cfg.corner_bonus.enabled or cfg.focus.enabled or cfg.speed_on or cfg.line_on or cfg.retry.enabled:
            from . import corners as corners_mod
            self.corners = corners if corners is not None else corners_mod.for_env(self.track, cfg, self.qss, self.ref)
        cb = cfg.corner_bonus
        self._tracker, self._settle = None, settle_events
        if cfg.entry_exit_on:
            self._tracker = EntryExitTracker(self.corners, cb.bonus_in, cb.bonus_out, cb.sigma)
            self._settle = self._tracker.settle
        elif cb.enabled:
            self._tracker = CornerTracker(self.corners, cb.bonus, cb.floor_ratio)
        self._speed_on = cfg.speed_on
        self._line_on = cfg.line_on
        self._exit_on = cfg.reward.apex_split and cfg.reward.exit_k > 0
        self._split_at = {}            # R5 manual split points: unit index -> station
        for u, x in zip(cfg.reward.split_units, cfg.reward.split_at_m):
            if self.corners is None or u > len(self.corners.units) or not self.corners.in_window(x, u - 1):
                raise ValueError(f'split point U{u} at {x} m is not inside that corner window')
            self._split_at[u - 1] = float(x)
        self._episode_line = self._episode_exit = 0.
        self._retry_on = False         # RetryConfig: set_retry(True) at learn() start
        self._last_fail_s = None       # Track.path s of the last terminal failure (training only)
        self._warmup_s = 0.            # this episode's no-learning run-up [s since hand-over]
        self._warmup_m = None          # ... or [m driven since hand-over] (RetryConfig.learn_before_m)
        self.focus_weights = None
        self.n_focus_bins = int(math.ceil(float(self.track.length) / cfg.focus.bin_m))

    # --- run metadata ---------------------------------------------------------------------------
    def env_metadata(self):
        """JSON-ready identity of this env for run metadata (QA MINOR 9): full EnvConfig, default
        setup, track (+ sha256 of Track.path, which vector-env workers must match), reference
        line (name, length, digest) and the QSS profile's cache key. Store it with
        `rlsetup.provenance.run_provenance()`."""
        track = self.track
        return {'config': self.cfg.to_dict(), 'setup': self.setup.to_dict(),
                'track': {'name': track.name, 'length_m': float(track.length),
                          'path_sha256': hashlib.sha256(
                              np.ascontiguousarray(track.path).tobytes()).hexdigest()},
                'reference': {'name': self.ref.name, 'length_m': self.ref.length,
                              'digest': self.ref.digest},
                'qss': {'cache_key': self.qss.meta.get('key'), 'lap_time_s': float(self.qss.lap_time_s)},
                'observation_size': int(self.observation_space.shape[0]),
                'decision_dt_s': self.decision_dt,
                **({'ac_car': self._ac_provenance()} if is_ac_car(self.cfg.car) else {})}

    @staticmethod
    def _ac_provenance():
        """AC car only: replica / F1MODELL / accar / rlsetup.ac hashes, the AcCarConfig and the calibration status (rlsetup.ac.car.provenance)."""
        from ..ac.car import provenance
        return provenance()

    # --- actions ------------------------------------------------------------------------------
    def to_inputs(self, action):
        return action_to_inputs(self._validate_action(action).astype(float), self.cfg.pedal_deadzone,
                                self.steer_max_rad, self.cfg.throttle_remap)

    # --- geometry -------------------------------------------------------------------------------
    @property
    def s_drive(self):
        """Arc length on drive_line at the car: s_ref when it is xi_ref, else the track position s."""
        return self._s_ref if self.drive_line is self.ref else float(self.s % self.track.length)

    @property
    def s_ref(self):
        return self._s_ref

    def _line_errors(self):
        """(e [m], heading error [rad]) to xi_ref, matched once per physics step (cache, R2.2)."""
        key = (self._episode, self.physics_steps)
        if self._err_key != key:
            st = self.state
            self._s_ref = self.ref.match((st['x'], st['y']), self._s_ref)
            self._err = self.ref.errors_at(self._s_ref, st['x'], st['y'], st['yaw'])
            self._err_key = key
        return self._err

    def track_position(self):
        """Lateral position across the track at the car: -1 right edge ... +1 left edge."""
        _, left, right = self.grid.at(self.s)
        d = left - right
        p = np.array([self.state['x'], self.state['y']]) - right
        return float(2. * (p @ d) / (d @ d) - 1.)

    def track_width(self):
        """Track width w(s) = |left edge - right edge| [m] of the grid cross-section at the car."""
        _, left, right = self.grid.at(self.s)
        return float(np.linalg.norm(left - right))

    # --- observation ------------------------------------------------------------------------------
    def _ego(self):
        """Scaled ego block of the current state; accelerations over the last decision."""
        st, o = self.state, self.cfg.obs
        cur = (st['vx'], st['vy'], st['yaw_rate'])
        clock = self._clock()
        if self._kin is None or clock == self._kin[1]:
            ax = ay = 0.
        else:
            ax, ay = body_accelerations(self._kin[0], cur, (clock - self._kin[1]) * DT)
        self._kin_next = (cur, clock)
        slip = lambda x: min(o.slip_clip, max(-o.slip_clip, o.slip_gain * x))
        return np.array([math.hypot(st['vx'], st['vy']) / o.speed_scale_mps, st['vx'] / o.speed_scale_mps,
                         st['vy'] / o.vy_scale_mps, st['yaw_rate'] / o.yaw_rate_scale_radps,
                         ax / o.accel_scale_mps2, ay / o.accel_scale_mps2,
                         st['steer_actual'] / o.steer_scale_rad, slip(st['slip_rl']), slip(st['slip_rr'])])

    def _clock(self):
        return self._settle_steps + self.physics_steps

    def _push_history(self, ego):
        self._hist.appendleft(np.concatenate([ego, self.last_action]))
        self._kin = self._kin_next

    def _observation(self):
        if self._in_step:  # the base step's observation; built once per decision in step()
            return self._dummy_obs
        return self._decision_observation()

    def _decision_observation(self):
        st, o = self.state, self.cfg.obs
        ego = self._ego()
        e, heading = self._line_errors()
        ref, left, right = self.grid.at(self.s + self.preview_d)
        c, s = math.cos(st['yaw']), math.sin(st['yaw'])
        pts = np.stack([ref, left, right], axis=1) - [st['x'], st['y']]          # (N, 3, 2)
        local = np.stack([c * pts[..., 0] + s * pts[..., 1], -s * pts[..., 0] + c * pts[..., 1]], axis=-1)
        preview = (local / self.preview_scale[:, None]).ravel()
        parts = [ego, [e / o.e_scale_m, heading / o.heading_scale_rad, self.track_position()],
                 preview, self.last_action]
        if self.cfg.obs_gear:
            parts.append([self.backend.gear / o.gear_scale])
        parts += list(self._hist)
        raw = np.concatenate(parts)
        clipped = int(np.count_nonzero(np.abs(raw) > o.clip))
        self._last_clipped = clipped
        self.obs_clipped_total += clipped
        self.obs_values_total += raw.size
        self._push_history(ego)
        return np.clip(raw, -o.clip, o.clip).astype(np.float32)

    # --- reset ------------------------------------------------------------------------------------
    def set_focus_weights(self, p):
        """Focus bin weights P (n_focus_bins, sum 1) from FocusedStartCallback (R2-7.3); None = none."""
        if p is None:
            self.focus_weights = None
            return
        p = np.asarray(p, dtype=float)
        if p.shape != (self.n_focus_bins,) or not np.all(p >= 0) or not abs(p.sum() - 1.) < 1e-6:
            raise ValueError(f'focus weights must be {self.n_focus_bins} nonnegative numbers summing to 1')
        self.focus_weights = p / p.sum()

    def set_retry(self, on):
        """Turn crash retries (RetryConfig) on / off; a no-op unless cfg.retry.enabled."""
        self._retry_on = bool(on) and self.cfg.retry.enabled

    def retry_handover(self, target):
        """Hand-over s for a retry of `target`: the exit of the corner unit before it (the nearest exit
        behind target, at least 1 m behind), else target - fallback_lead_m."""
        L = float(self.track.length)
        units = self.corners.units if self.corners is not None else []
        exits = [float(u['exit_m']) % L for u in units]
        behind = [x for x in exits if (target - x) % L >= 1.]
        if not behind:
            return float((target - self.cfg.retry.fallback_lead_m) % L)
        return min(behind, key=lambda x: (target - x) % L)

    def retry_brake_point(self, target):
        """Braking point of a retry target: the window start of the corner unit containing it (the QSS
        braking point), else the target itself."""
        k = self.corners.unit_at(target) if self.corners is not None else None
        return float(self.corners.units[k]['start_m']) if k is not None else float(target)

    def retry_start(self, target):
        """Retry start for target (R2-7.1 focused-start rule with the hand-over at retry_handover):
        {'f', 's_handover', 's0', 'v0'}; draws f from np_random."""
        cfg, L = self.cfg, float(self.track.length)
        s_h = self.retry_handover(target)
        f = float(self.np_random.uniform(*cfg.retry.speed_fraction))
        s0 = float((s_h - f * float(self.qss.speed(s_h)) * cfg.settle_s) % L)
        window = f * float(self.qss.speed(s0)) * cfg.settle_s + cfg.settle_window_margin_m
        return {'f': f, 's_handover': s_h, 's0': s0, 'v0': f * self.qss.min_speed(s0, window)}

    def _retry_plan(self, options):
        """Target s of a crash retry or None. Consumes the last failure; draws from np_random only when
        retries are on and there is a failure to retry (otherwise the start stream is unchanged)."""
        target, self._last_fail_s = self._last_fail_s, None
        if (target is None or not self._retry_on or self.evaluation
                or any(k in options for k in ('start_pose', 'start_s', 'start_speed'))):
            return None
        return target if self.np_random.uniform() < self.cfg.retry.prob else None

    def focus_target(self, b):
        """Target x [m] of focus bin b: window start of the unit containing the bin centre, else the bin start."""
        L, w = float(self.track.length), self.cfg.focus.bin_m
        k = self.corners.unit_at(min((b + .5) * w, (b * w + L) / 2.))
        return float(self.corners.units[k]['start_m']) if k is not None else float(b * w)

    def _focus_plan(self, options):
        """R2-7.1: None (uniform start) or {'bin', 'target'}. Draws from np_random only if focus
        is enabled, weights have been pushed (before that: the uniform start, unchanged stream) and
        the reset has no explicit start option and is not an evaluation."""
        fc = self.cfg.focus
        if (not fc.enabled or self.evaluation or self.focus_weights is None
                or any(k in options for k in ('start_pose', 'start_s', 'start_speed'))):
            return None
        if self.np_random.uniform() >= fc.fraction:
            return None
        b = int(self.np_random.choice(self.n_focus_bins, p=self.focus_weights))
        return {'bin': b, 'target': self.focus_target(b)}

    def focus_start(self, target):
        """Focused start for target x [m] (R2-7.1), drawing d then f from np_random: {'d', 'f',
        's_handover' = x - d, 's0' = s_h - f v_qss(s_h) settle_s, 'v0' (usual rule)} (wrapped to [0, L))."""
        fc, cfg, L = self.cfg.focus, self.cfg, float(self.track.length)
        d = float(self.np_random.uniform(*fc.lead_m))
        f = float(self.np_random.uniform(*fc.speed_fraction))
        s_h = (target - d) % L
        s0 = float((s_h - f * float(self.qss.speed(s_h)) * cfg.settle_s) % L)
        window = f * float(self.qss.speed(s0)) * cfg.settle_s + cfg.settle_window_margin_m
        return {'d': d, 'f': f, 's_handover': float(s_h), 's0': s0, 'v0': f * self.qss.min_speed(s0, window)}

    def _sample_start(self, options, focus=None):
        """(s0 on Track.path, f, v0, explicit pose or None). Draws s0 then f from np_random
        (focused start: d then f, see the module docstring)."""
        L, cfg = self.track.length, self.cfg
        if focus:
            st = self.focus_start(focus['target'])
            return st['s0'], st['f'], st['v0'], None
        if 'start_pose' in options:
            pose = options['start_pose']
            return float(self.track.match([pose.x, pose.y])[0]), None, float(pose.speed), pose
        if self.evaluation:
            s0, f = (-cfg.eval_run_in_m) % L, cfg.eval_speed_fraction
        else:
            s0 = float(self.np_random.uniform(0., L))
            f = float(self.np_random.uniform(*cfg.start_speed_fraction))
        s0 = float(float(options.get('start_s', s0)) % L)
        if 'start_speed' in options:
            return s0, None, float(options['start_speed']), None
        window = f * float(self.qss.speed(s0)) * cfg.settle_s + cfg.settle_window_margin_m
        return s0, f, f * self.qss.min_speed(s0, window), None

    def _start_and_settle(self, setup, s0, v0, pose, trace):
        """Place the car and run the settle phase. Returns False if it left the track."""
        backend, track, ref = self.backend, self.track, self.ref
        on_ref = self.drive_line is ref
        if pose is None:
            s_ref0 = float(self.grid.s_ref_at(s0)) if on_ref else float(s0 % track.length)
            x, y = self.drive_line.point(s_ref0)
            pose = StartPose(float(x), float(y), self.drive_line.heading(s_ref0), v0)
        else:
            s_ref0 = None
        self.state = st = backend.reset(setup, pose)
        if not track.contains_car(st['x'], st['y'], st['yaw'], self.footprint):
            return False
        self.s = float(track.match([st['x'], st['y']], s0)[0])
        self._s_ref = ref.match((st['x'], st['y']), s_ref0 if on_ref else float(self.grid.s_ref_at(self.s)))
        self._settle_steps = self.physics_steps = 0
        self.last_action = np.array([0., -1., -1.], dtype=np.float32)  # nothing pressed
        self._kin = None
        placed = np.concatenate([self._ego(), self.last_action])     # QA MINOR 4 (not zeros)
        self._hist = deque([placed] * (self.cfg.obs.history - 1), maxlen=self.cfg.obs.history - 1)
        self.settle_driver.reset()
        n_decisions = round(self.cfg.settle_s / self.decision_dt)
        steps = self.cfg.action_repeat * CONTROL_STEPS
        for _ in range(n_decisions):
            self._push_history(self._ego())
            action = self.settle_driver.act(st, self.s_drive, v0)
            inputs = self.to_inputs(action)
            for _ in range(steps):
                st = backend.step(inputs)
                self._settle_steps += 1
                if not all(map(math.isfinite, st.values())) or not track.contains_car(st['x'], st['y'], st['yaw'], self.footprint):
                    return False
            self.state = st
            self.last_action = action
            self.s = float(track.match([st['x'], st['y']], self.s)[0])
            self._s_ref = ref.match((st['x'], st['y']), self._s_ref)
            if trace is not None:
                t = backend.get_telemetry()
                trace.append(sum(t[f'Fz_{w}_N'] for w in ('FL', 'FR', 'RL', 'RR')))
        return True

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)  # NOT OCDRacingEnv.reset (second backend.reset, R2.1)
        options = dict(options or {})
        setup = options.get('setup')
        setup = self.setup if setup is None else setup   # N1: None must never reach backend.reset
        self.evaluation = bool(options.get('evaluation', self.cfg.evaluation))
        retry = self._retry_plan(options)
        focus = self._focus_plan(options) if retry is None else None
        fallback = False
        retry_h = None
        for attempt in range(1, self.cfg.max_start_attempts + 1):
            if focus and attempt > self.cfg.focus.max_attempts:     # R2-7.1: then a uniform start
                focus, fallback = None, True
            if retry is not None and attempt > self.cfg.focus.max_attempts:   # same budget, then uniform
                retry, fallback = None, True
            if retry is not None:
                st = self.retry_start(retry)
                s0, f, v0, pose, retry_h = st['s0'], st['f'], st['v0'], None, st['s_handover']
            else:
                s0, f, v0, pose = self._sample_start(options, focus)
            trace = [] if options.get('settle_trace') else None
            if self._start_and_settle(setup, s0, v0, pose, trace):
                break
            if pose is not None or 'start_s' in options or self.evaluation:
                raise RuntimeError(f'fixed start at s = {s0:.1f} m leaves the track during settle')
        else:
            raise RuntimeError(f'no start settled on track in {self.cfg.max_start_attempts} attempts')
        # hand-over (R2.1): episode counters start here; settle steps are not counted
        self._episode += 1
        self._warmup_s = self.cfg.retry.warmup_s if retry is not None else 0.
        self._warmup_m = None                     # RetryConfig.learn_before_m: run-up length [m driven]
        if retry is not None and self.cfg.retry.learn_before_m is not None:
            self._warmup_s = 0.
            gap = (self.retry_brake_point(retry) - self.s) % float(self.track.length)
            self._warmup_m = 0. if gap > self.track.length / 2 else max(0., gap - self.cfg.retry.learn_before_m)
        self._err_key = None
        self.steps, self.done, self.physics_steps = 0, False, 0
        self._stall_s = 0.
        self._last_e = self._line_errors()[0]
        self._trunc_cause = None
        rw = self.cfg.reward       # Phi at hand-over (time_pbrs; 0 in ref_tracking)
        self._phi = -rw.shaping_k * abs(self._last_e) if rw.mode == 'time_pbrs' else 0.
        self._episode_shaping = 0.
        self._episode_line = self._episode_exit = 0.
        if self._speed_on:         # R4: Phi_v at hand-over
            self._phi_v, self._g_v = self._speed_potential()
            self._episode_shaping_v = 0.
        L = self.track.length
        if self.evaluation:
            self.max_time_s = self.cfg.eval_max_s
            d_line = float((L - self.s) % L)                # distance to the next line crossing
            self._lines = [d_line + k * float(L) for k in range(self.cfg.eval_laps + 1)]
            self._crossings = [0.] if d_line == 0. else []
        else:
            self.max_time_s = self.cfg.max_episode_s
            self._lines, self._crossings = [], []
        self.progress = NO_LAP_PROGRESS_M     # the base lap check never fires; see step()
        self._dist = 0.
        self._laps, self._lap_cost = [], _zero_costs()
        self._episode_cost = _zero_costs()
        if self._tracker is not None:
            self._tracker.reset(self.s)
            self._episode_bonus = 0.
        obs = self._decision_observation()
        e, heading = self._line_errors()
        info = {'setup': setup, 'setup_warnings': self.backend.run_metadata().get('warnings', []),
                'start': {'s0': s0, 'fraction': f, 'v0': v0, 'attempts': attempt,
                          'settle_s': self._settle_steps * DT},
                's_track': self.s, 's_ref': self._s_ref, 'e_ref': e, 'heading_error': heading,
                'speed': math.hypot(self.state['vx'], self.state['vy']), 'evaluation': self.evaluation,
                'phi': self._phi, 'reward_mode': rw.mode}
        if trace is not None:
            info['settle_sum_fz_N'] = trace
        if self._speed_on:
            info.update(phi_v=self._phi_v, g_v=self._g_v)
        if self.cfg.retry.enabled and not self.evaluation:
            info['start'].update(retry=retry is not None, retry_target=retry, retry_handover_s=retry_h,
                                 retry_fallback=fallback and retry is None and retry_h is not None)
        if self.cfg.focus.enabled and not self.evaluation:
            x = focus.get('target') if focus else None
            info['start'].update(focused=bool(focus), focus_bin=focus.get('bin') if focus else None,
                                 focus_target_s=x, focus_fallback=fallback,
                                 handover_to_target_m=None if x is None else float((self.s - x + L / 2) % L - L / 2))
        return obs, info

    # --- step -------------------------------------------------------------------------------------
    def _speed_potential(self):
        """(Phi_v, g) of the current state (R4)."""
        rw = self.cfg.reward
        phi, g = speed_potential(self.corners, self.s, math.hypot(self.state['vx'], self.state['vy']),
                                 rw.speed_k, rw.speed_sigma)
        return float(phi), float(g)

    def _distance(self):
        """Track.path distance driven since hand-over [m] (exact; independent of the offset
        given to the base env's progress counter)."""
        return self._dist

    def _line_penalty(self, abs_e, ds):
        """Corner line penalty of one base tick: min(k max(0, |e| - free), cap) max(0, ds) if the
        tick ends (self.s) inside a corner window, else 0."""
        if ds <= 0.:
            return 0.
        k = self.corners.unit_at(self.s)
        if k is None:
            return 0.
        rw = self.cfg.reward
        post = min(rw.line_k * max(0., abs_e - rw.line_free_m), rw.line_cap)
        if not rw.apex_split:
            return post * ds
        # R5: strict before the unit's last apex, the usual penalty after it (blended)
        w = post_apex_weight(self.corners, self.s, k, rw.apex_blend_m, self._split_at.get(k))
        pre = min(rw.line_k_pre * max(0., abs_e - rw.line_free_pre_m), rw.line_cap)
        return ((1. - w) * pre + w * post) * ds

    def _exit_term(self, ds):
        """R5 exit-speed term of one base tick: exit_k w h(v / v_qss(s)) max(0, ds) in a corner
        window after its last apex (w = post-apex blend weight), h one-sided (1 at or above v_qss)."""
        if ds <= 0.:
            return 0.
        k = self.corners.unit_at(self.s)
        if k is None:
            return 0.
        rw = self.cfg.reward
        w = post_apex_weight(self.corners, self.s, k, rw.apex_blend_m, self._split_at.get(k))
        if w <= 0.:
            return 0.
        rho = math.hypot(self.state['vx'], self.state['vy']) / float(self.corners.speed(self.s))
        h = max(0., 1. - ((1. - min(rho, 1.)) / rw.exit_sigma) ** 2)
        return rw.exit_k * w * h * ds

    def _add_costs(self, target, costs, weight=1.):
        for key in COST_KEYS:
            target[key] += weight * costs[key]

    def _time_laps(self, d0, d1, t0, t1, costs):
        """Interpolated line crossings between two base ticks; split the tick's costs by the
        crossing fraction so each lap's time component is exactly b * lap time."""
        j = len(self._crossings)
        if j < len(self._lines) and d0 < self._lines[j] <= d1:
            phi = (self._lines[j] - d0) / max(d1 - d0, 1e-12)
            t_cross = float(t0 + phi * (t1 - t0))
            self._crossings.append(t_cross)
            self._add_costs(self._lap_cost, costs, phi)
            if j >= 1:
                lap = dict(self._lap_cost, lap_time_s=t_cross - self._crossings[j - 1])
                lap['cost'] = lap['time'] + lap['smoothness'] + lap['tracking']   # legacy, both modes
                lap['cost_r1'] = lap['time']          # R1 lap cost; shaping and P never enter laps
                self._laps.append(lap)
            self._lap_cost = _zero_costs()
            self._add_costs(self._lap_cost, costs, 1. - phi)
        else:
            self._add_costs(self._lap_cost, costs)

    def step(self, action):
        if self.done:
            raise RuntimeError('episode has ended; call reset()')
        action = self._validate_action(action)
        rw, cfg = self.cfg.reward, self.cfg
        pbrs = rw.mode == 'time_pbrs'
        total, step_cost = 0., _zero_costs()
        line_pen = exit_rw = 0.
        terminated = truncated = False
        cause = None
        self._trunc_cause = None
        decision_dt = 0.
        tracker, crossings = self._tracker, []
        wm = getattr(self, '_warmup_m', None)     # RetryConfig run-up: decided before its time / distance is up
        warmup = self._dist < wm if wm is not None else self.time_s < self._warmup_s
        self._in_step = True
        try:
            for _ in range(cfg.action_repeat):
                prev_action, d0, t0, s0 = self.last_action, self._dist, self.time_s, self.s
                if tracker is not None:
                    v_tick0 = math.hypot(self.state['vx'], self.state['vy'])
                _, r, terminated, truncated, base = super().step(action)
                dt = base['transition_dt_s']
                decision_dt += dt
                nonfinite = base['nonfinite']
                if not nonfinite:  # same ds as OCDRacingEnv.step
                    L = float(self.track.length)
                    self._dist += (self.s - s0 + L / 2) % L - L / 2
                    if tracker is not None:   # R2-3: exit crossings inside this 50 Hz tick
                        crossings += tracker.tick(d0, self._dist, v_tick0,
                                                  math.hypot(self.state['vx'], self.state['vy']))
                # QA MINOR 1 (kept, as OCDRacingEnv): actual dt -> a shortened terminal tick inflates smoothness.
                du = (action - prev_action) / dt
                costs = dict(progress=rw.a * (self._dist - d0), time=rw.b * dt,
                             smoothness=rw.b * dt * float(np.sum(np.asarray(rw.w) * du ** 2)),
                             tracking=0., penalty=0.)
                if not nonfinite:
                    e, heading = self._line_errors()
                    self._last_e = e
                    costs['tracking'] = rw.c * e ** 2
                if base['off_track']:
                    cause = 'off_track'
                elif nonfinite:
                    cause = 'nonfinite'
                elif not terminated:
                    speed = math.hypot(self.state['vx'], self.state['vy'])
                    self._stall_s = self._stall_s + dt if speed < cfg.stall_speed_mps else 0.
                    if self._stall_s > cfg.stall_time_s:
                        cause = 'stall'
                    elif abs(heading) > cfg.wrong_way_rad:
                        cause = 'wrong_way'
                    if cause == 'stall' and pbrs:      # R1 §1.2: stall = truncation, no penalty
                        truncated, self.done, self._trunc_cause = True, True, 'stall'
                    elif cause:
                        terminated, truncated, self.done = True, False, True
                if base['lap_complete']:   # unreachable: progress starts at NO_LAP_PROGRESS_M
                    raise RuntimeError('base lap-completion check fired')
                if pbrs:                   # R1 per tick: a ds - b dt - [terminal failure] P
                    if cause in TERMINAL_FAILURES:
                        costs['penalty'] = rw.penalty_const
                    r = costs['progress'] - costs['time'] - costs['penalty']
                    if self._line_on and not nonfinite:   # corner line penalty, per metre driven
                        p = self._line_penalty(abs(self._last_e), self._dist - d0)
                        line_pen += p
                        r -= p
                    if self._exit_on and not nonfinite:   # R5 exit-speed term, per metre driven
                        x = self._exit_term(self._dist - d0)
                        exit_rw += x
                        r += x
                elif cause in FAILURES:    # ref_tracking: base r, unchanged (bit-identical to full1)
                    costs['penalty'] = rw.failure_penalty(self._last_e, self.dt_tick)
                    r -= costs['penalty']
                if self.evaluation and not nonfinite:
                    self._time_laps(d0, self._distance(), t0, self.time_s, costs)
                    if cause is None and len(self._crossings) == len(self._lines):
                        cause = 'lap_complete'   # QA MINOR 3: all eval_laps + 1 crossings recorded
                        terminated, truncated, self.done = True, False, True
                self._add_costs(step_cost, costs)
                total += r
                if terminated or truncated:
                    break
        finally:
            self._in_step = False
        shaping = 0.
        if pbrs:   # R1 §1.1: F = gamma Phi(s') - Phi(s) per decision; Phi = 0 after a terminal failure
            phi_next = (0. if terminated and cause in TERMINAL_FAILURES
                        else -rw.shaping_k * abs(self._line_errors()[0]))
            shaping = rw.gamma * phi_next - self._phi
            total += shaping
            self._phi = phi_next
            self._episode_shaping += shaping
        if self._speed_on:   # R4: F_v = gamma Phi_v(s') - Phi_v(s); Phi_v(s') = 0 after a terminal failure
            if terminated and cause in TERMINAL_FAILURES:
                phi_v_next, g_next = 0., (math.nan if cause == 'nonfinite' else self._speed_potential()[1])
            else:
                phi_v_next, g_next = self._speed_potential()
            shaping_v = rw.gamma * phi_v_next - self._phi_v
            total += shaping_v
            self._phi_v, self._g_v = phi_v_next, g_next
            self._episode_shaping_v += shaping_v
        self._episode_line += line_pen
        self._episode_exit += exit_rw
        if truncated and self._trunc_cause is None:
            self._trunc_cause = 'time_limit'
        self._add_costs(self._episode_cost, step_cost)
        if cause == 'nonfinite':
            obs, self._last_clipped = np.zeros(self.observation_space.shape, np.float32), 0
        else:
            obs = self._decision_observation()
        info = {'progress_m': self._distance(), 'time_s': self.time_s, 'transition_dt_s': decision_dt,
                'termination': cause if terminated else None, 'truncation': self._trunc_cause,
                'step_cost': step_cost, 'episode_cost': dict(self._episode_cost),
                'obs_clipped': self._last_clipped, 'gear': self.backend.gear,
                's_track': self.s, 's_ref': self._s_ref, 'shaping': shaping, 'phi': self._phi,
                'episode_shaping': self._episode_shaping, 'reward_mode': rw.mode}
        if cause != 'nonfinite':
            e, heading = self._line_errors()
            info.update(e_ref=e, heading_error=heading,
                        speed=math.hypot(self.state['vx'], self.state['vy']))
            if cfg.record_telemetry:
                info['telemetry'] = self.backend.get_telemetry()
            if self.evaluation:   # D2 §6: edge margin = (1 - |track_position|) w / 2 - half car width
                info.update(track_position=self.track_position(), track_width_m=self.track_width())
        else:  # QA MINOR 5: same keys, so loggers need no special case
            info.update(e_ref=math.nan, heading_error=math.nan, speed=math.nan)
        if self.evaluation:
            info.update(line_crossings_s=list(self._crossings), laps=[dict(l) for l in self._laps])
        if self._line_on:
            info.update(line_penalty=line_pen, episode_line_penalty=self._episode_line)
        if self._exit_on:
            info.update(exit_speed_reward=exit_rw, episode_exit_speed_reward=self._episode_exit)
        if cfg.retry.enabled:
            info['warmup'] = bool(warmup)
            if terminated and cause in TERMINAL_FAILURES and not self.evaluation:
                self._last_fail_s = float(self.s)
        if self._speed_on:
            info.update(shaping_v=shaping_v, phi_v=self._phi_v, g_v=self._g_v,
                        episode_shaping_v=self._episode_shaping_v)
        if tracker is not None:   # R2-3.4: a terminal failure in this decision forfeits its crossings
            bonus, events = self._settle(crossings, terminated and cause in TERMINAL_FAILURES)
            self._episode_bonus += bonus
            info.update(corner_bonus=bonus, episode_corner_bonus=self._episode_bonus)
            if self.cfg.entry_exit_on:   # R4 take-backs (EntryExitTracker.settle)
                info.update(episode_corner_taken_back=tracker.taken_back,
                            episode_corner_takebacks=tracker.n_taken_back)
            if events:
                info['corner_events'] = events
        return obs, float(total), bool(terminated), bool(truncated), info
