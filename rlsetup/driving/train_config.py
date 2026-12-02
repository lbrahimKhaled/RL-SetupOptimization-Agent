"""All numbers of D2 (SAC driving-agent training). Nothing numeric lives in train.py.

Spec: docs/specs/D2_agent.md (binding); warm start, stop rule and the r1_* presets:
docs/specs/R1_time_optimal.md §2.4; R2 training aids (bonus schedule, focus weights, low-noise
rollouts, presets f1_r2*): docs/specs/R2_review.md incl. Amendment 1; R3 (preset f1_r3: B = 30, floor
0.85, never-fade schedule, bonus relabel, focus init_state): docs/specs/R3_review.md; R4 (preset f1_r4:
speed-profile potential, corner entry / exit terms, speed relabel of the init buffer, fresh-buffer
fallback): docs/specs/R4_review.md; preset f1_r4_scratch: the R4 reward from scratch. Step counts are transitions summed over envs (SB3
`num_timesteps`); one transition = one 25 Hz decision of one env. Times in s unless the name
says otherwise. PLACEHOLDER marks numbers not yet justified by data or a decision.

The discount gamma is NOT here: it is `EnvConfig.reward.gamma` (0.992 per decision), part of the
frozen driver definition (D1 config.py).

This module must not import torch (rlsetup.driving.vec imports `config_from_dict`).
"""
from dataclasses import dataclass, field, asdict, fields, is_dataclass, replace
from pathlib import Path
import ast
import json
import sys
import typing
from .config import EnvConfig, RetryConfig

# forkserver does not exist on Windows; spawn is the only start method there.
DEFAULT_START_METHOD = 'spawn' if sys.platform == 'win32' else 'forkserver'


@dataclass(frozen=True)
class AgentConfig:
    """SB3 2.9.0 SAC hyperparameters (spec §0) and the instructive initialization (§3, §4)."""
    learning_rate: float = 3e-4          # every Adam (actor, critics, alpha) unless actor_lr overrides
    batch_size: int = 512
    buffer_size: int = 1_000_000         # transitions (SB3 divides by n_envs per column)
    tau: float = .005
    n_steps: int = 3                     # n-step returns (SB3 NStepReplayBuffer when > 1)
    train_freq: int = 1                  # vector steps between train() calls
    learning_starts: int = 0             # > 0 would make SB3 act uniformly at random (off_policy_algorithm.py)
    ent_coef: str = 'auto_0.1'           # learned alpha, initial 0.1
    target_entropy: str = 'auto'         # = -dim(A) = -3
    net_arch: tuple = (256, 256, 256)    # actor and each critic, ReLU
    n_critics: int = 2
    critic_layernorm: bool = True        # LayerNorm after every hidden Linear of the critics
    init_mode: str = 'bc'                # 'bc' (default) | 'bias_only' (ablation/fallback: steps 1 + 5)
                                         # | 'warm' (R1 §2.5: actor, critics, alpha from TrainConfig.init_from)
    init_action: tuple = (0., -.275, -.8)   # deterministic action after init_output_bias:
                                         # straight, 15 % throttle, brake in the deadzone
    init_log_std: float = -1.            # log_std bias -> sigma ~ 0.37 (pre-tanh)
    init_weight_scale: float = .01       # mu / log_std output weights scaled by this
    low_noise_envs: tuple = ()           # R2-8: env indices that act with tanh(mean + scale sigma eps)
    low_noise_std_scale: float = .3      # ... scale (0 = the deterministic action) [P: research C.3]


@dataclass(frozen=True)
class DemoDataConfig:
    """Demonstration data (spec §4 step 2). Everything except `workers` enters the dataset key."""
    n_transitions: int = 200_000         # whole episodes are collected until at least this many
    fraction_range: tuple = (.35, .65)   # f_demo ~ U(lo, hi) per episode (speed fraction of v_qss)
    noise_std: tuple = (.05, .1, .1)     # i.i.d. Gaussian per dim [steer, throttle, brake] per decision,
                                         # action units. Steering 0.05 = lead decision 26 Oct (spec said
                                         # 0.1): measured clean fraction 0.41 at 0.1, 0.86 at 0.05
    fallback_steer_noise: float = .025   # gate failed -> recollect once with this steering noise (only
                                         # if noise_std[0] is larger). PLACEHOLDER: 0.025 not measured
    min_clean_fraction: float = .8       # gate: share of episodes without a failure
    seed: int = 12345                    # independent of the training seed; reset seed = seed + ep
    workers: int = 4                     # collection processes (does not change the data)


@dataclass(frozen=True)
class BCConfig:
    """Behaviour cloning of the actor (spec §4 step 3)."""
    learning_rate: float = 3e-4          # own Adam, not actor.optimizer
    batch_size: int = 512
    max_epochs: int = 30
    patience: int = 3                    # early stop on validation NLL; best epoch is kept
    val_fraction: float = .1             # split by episode
    split_seed: int = 0                  # same split for every training seed
    action_clip: float = .995            # |a| clip before atanh in the log-likelihood
    gate_stochastic_laps: int = 3        # informative stochastic laps after the deterministic gate lap
    gate_required: bool = True           # False: record a failed gate and continue (tests only)
    slip_bins: tuple = (0., .04, .08, .12, .16, .2, .3, .5, 1.)   # A1 report: max rear slip bins


@dataclass(frozen=True)
class WarmupConfig:
    """Critic warm-up (spec §4 steps 4a/4b) and unfreeze (step 5)."""
    offline_blocks: int = 20             # step 4a: blocks of model.train(offline_steps_per_block)
    offline_steps_per_block: int = 1000
    q_probe_batch: int = 512             # fixed demo batch for the mean-Q log per block
    q_mc_max_episodes: int = 20          # demo episodes for Q vs soft MC at the end of step 4a
    online_warmup_steps: int = 20_000    # step 4b: actor + alpha frozen until num_timesteps >= this


@dataclass(frozen=True)
class GuardConfig:
    """CollapseGuard (spec §6): probe starts, schedule and rollback."""
    n_starts: int = 8                    # s_k = k L / n + start_offset_m
    start_offset_m: float = 37.
    start_shift_m: float = 50.           # shift a start that raises during settle by this
    max_start_shifts: int = 10
    seed_base: int = 1000                # reset seed of start k = seed_base + k
    probe_s: float = 30.                 # probe episode length (max_episode_s of the probe env)
    interval: int = 10_000               # probe every this many steps ...
    window: int = 200_000                # ... from unfreeze to unfreeze + window
    threshold: float = .5                # collapse: mean probe progress < threshold x BC baseline
    rollback_actor_lr: float = 1e-4
    max_rollbacks: int = 1               # the next collapse stops the run (status 'collapsed')


@dataclass(frozen=True)
class EvalConfig:
    """DrivingEvalCallback (spec §6)."""
    interval: int = 50_000               # also at num_timesteps = 0 and at the end
    stochastic_laps: int = 10
    seed: int = 0                        # stochastic lap k: th.manual_seed(seed + k), reset seed seed + k
    q_mc_stride: int = 100               # Q vs MC every this many decisions ...
    q_mc_min_left: int = 600             # ... with at least this many decisions left (or a failure end)
    front_lock_kappa: float = -.12       # front lock: min(kappa_FL, kappa_FR) below this
    spin_slip: float = .12               # spin upshift: gear up while max |rear slip| above this
    car_half_width_m: float = 1.         # edge margin = (1 - |track_position|) w / 2 - this
    stats_window: int = 10_000           # TrainStatsCallback window (steps)
    stats_slow_mps: float = 15.          # TrainStats: failure counted "slow" below this speed ...
    stats_wide_m: float = 3.             # ... or "wide" above this |e| (fail_share_slow_or_wide)
    stats_low_v0_mps: float = 5.         # TrainStats: stalls counted among episodes starting below this
    # R4 eval logging (review req 6; written to config.json only for R4 runs or when changed):
    full_throttle_pedal: float = .95     # full-throttle share per straight: throttle pedal >= this
    brake_pedal: float = .1              # brake share / brake onset: brake pedal >= this. PLACEHOLDER


@dataclass(frozen=True)
class WarmStartConfig:
    """init_mode 'warm' (R1 spec §2.5, §3 as amended by Amendment 1 §B): load a trained model and
    its Adam states, preload its replay buffer relabelled to the new reward, offline critic phase,
    online critic phase (actor + alpha frozen), unfreeze."""
    critic_warmup_steps: int = 20_000    # online critic phase: actor + alpha frozen (Amendment 1: was 100k)
    load_critics: bool = True            # critics + target critics from init_from
    load_alpha: bool = True              # log_ent_coef from init_from
    load_optimizers: bool = True         # actor / critic / ent_coef Adam states from init_from
    init_buffer: str | None = None       # replay_buffer.pkl to preload (CLI --init-buffer); None =
                                         # <init_from>/../../replay_buffer.pkl; missing -> refuse
    relabel: bool = True                 # relabel the preloaded buffer ref_tracking -> time_pbrs (relabel.py)
    offline_critic_grad_steps: int = 25_000   # critic grad steps on the preloaded buffer before learn()
    offline_block: int = 1_000           # ... in blocks of this many (critic loss + mean Q logged per block)
    actor_lr: float | None = None        # actor Adam lr from the unfreeze on (None = agent.learning_rate);
                                         # also honoured by init_mode 'bc' (callbacks.PhaseCallback)
    min_buffer_batches: int = 10         # no grad step until buffer >= agent.batch_size * this (0 with a
                                         # preloaded buffer)
    critic_check_tol: float = .08        # |Q_min - MC| / |MC| at the unfreeze eval; above -> warning
    # R3 req 6: pre-exit probe of the offline critic phase (bonus buffer with nonzero bonuses only):
    # fixed batch of rows that have a nonzero bonus within this many decisions ahead (same env column,
    # no episode end before it); mean Q_min per block; warning when its range over the last
    # pre_exit_warn_blocks blocks exceeds pre_exit_warn_q [reward units] (critic still moving near exits).
    pre_exit_horizon: int = 30
    pre_exit_warn_q: float = .5
    pre_exit_warn_blocks: int = 5
    # R4 (docs/specs/R4_review.md req 4-5): relabel the preloaded time_pbrs buffer to the speed potential
    # and the corner entry / exit terms (relabel.relabel_speed_profile); more than
    # speed_relabel_max_unresolved of the stored transitions unresolved -> fresh buffer: fallback_steps
    # transitions from the frozen actor, then the offline critic phase and the usual warm-up. The
    # offline phase probes mean Q_min on rows <= probe_before_m before an entry / exit (recovered s).
    speed_relabel: bool = False
    speed_relabel_max_unresolved: float = .001
    fallback_steps: int = 200_000
    probe_before_m: float = 150.
    # R6 (docs/specs/R6_throttle_remap.md §2; omitted from config.json while all at their defaults):
    # throttle_relabel: relabel every stored throttle action of the init buffer from the source map to
    # env.throttle_remap (agent.preload_buffer); the warm-start env check then ignores throttle_remap.
    # offline_critic_lr_scale: lr multiplier (model.lr_scale) of the offline critic phase only (None: the lifetime
    # schedule's scale with TrainConfig.lifetime_schedules, else unscaled as before). Gate of that phase: on
    # throttle_gate_batch relabelled rows (old throttle above the knee) mean |Q_min_new(s_new, a_new) -
    # Q_min_src(s_old, a_old)| / mean |Q_min_src| (Q_src = the loaded critic) must be <= throttle_gate_tol after
    # the last block and not higher than throttle_gate_blocks - 1 blocks earlier; else the run stops before learn().
    throttle_relabel: bool = False
    offline_critic_lr_scale: float | None = None
    throttle_gate_batch: int = 4096
    throttle_gate_tol: float = .01
    throttle_gate_blocks: int = 5
    # M1 cross-track warm start (docs/specs/MONZA_driver_m1.md §2.1, §6.1; omitted from config.json while all at their
    # defaults): transfer = load actor, critics + targets, log alpha and the three Adam states from init_from (as
    # 'warm'), but on another track: no init buffer (init_buffer must stay None), the env may differ from the source's
    # config.json only in the dotted fields transfer_env_diffs (anything else -> init_mismatch), and the replay buffer
    # is prefilled with demos collected on this run's env (ensure_demos + prefill_replay_buffer, no BC).
    # init_sha256: sha256 the init_from file must have (None = not checked).
    transfer: bool = False
    init_sha256: str | None = None
    transfer_env_diffs: tuple = ('track', 'reference', 'reward.split_units', 'reward.split_at_m', 'retry.start_step',
                                 'eval_laps')


@dataclass(frozen=True)
class StopConfig:
    """Plateau stop (R1 spec §5): from min_steps on, stop when over the last `window` steps
    neither the best clean deterministic lap 2 nor the best stochastic mean lap improved by
    >= min_improvement_s [s]."""
    plateau: bool = False
    min_steps: int = 1_000_000
    window: int = 500_000
    min_improvement_s: float = .1


@dataclass(frozen=True)
class BonusScheduleConfig:
    """R2-5 / Amendment 1: corner-bonus weight w(t), t = this run's num_timesteps: 1 for
    t < hold_until, linear 1 -> 0 on [hold_until, fade_until], 0 after; reportable from
    report_from = fade_until + bonus_free_before_report (8M). Trigger (Amendment 1): the first
    evaluation with a clean deterministic lap 2 <= trigger_lap2_s while w > 0 or t < report_from
    sets w = 0 for the rest of the run and report_from = trigger step + bonus_free_before_report;
    the run then stops itself at report_from.
    R3 (DECISIONS #25, R3_review req 1): hold_until = None = never fade: w = 1 for the whole run,
    report_from None (no evaluation is reportable, best.zip is never written, only best_aided.zip),
    no trigger; fade_until and bonus_free_before_report are then unused. trigger_lap2_s stays the
    keeper limit (scripts/keeper_check.py counts every evaluation of such a run)."""
    hold_until: int | None = 2_000_000
    fade_until: int = 4_000_000
    bonus_free_before_report: int = 4_000_000   # Decision 2 (DECISIONS #22)
    trigger_lap2_s: float = 95.          # Decision 5: clean deterministic lap 2 <= this

    @property
    def never_fade(self):
        return self.hold_until is None

    @property
    def report_from(self):
        """First reportable step; None for a never-fade schedule."""
        return None if self.never_fade else self.fade_until + self.bonus_free_before_report


@dataclass(frozen=True)
class FocusUpdateConfig:
    """R2-7.3/7.4: FocusedStartCallback (main process). Counters per focus bin: passes n_b and
    crashes c_b (off_track / wrong_way / nonfinite), decayed every update_every steps by
    0.5^(update_every / half_life); r_b = c_b / n_b; P = (1 - hot_floor_share) r / sum r +
    hot_floor_share Uniform(H0). Seed: crashes of the failed deterministic eval laps with
    step >= seed_min_step in <seed_run>/laps/step_*_det.npz: n_b = prior_passes,
    c_b = prior_passes crashes_b / N_evals; H0 = bins with >= hot_min_crashes seed crashes.
    R3 req 7: init_state = a focus_state.json of an earlier run (relative to the repo root unless
    absolute): its decayed counters n, c and H0 are the initial state (continued, not re-seeded);
    takes precedence over seed_run."""
    update_every: int = 10_000
    half_life: int = 1_000_000
    prior_passes: float = 200.
    seed_run: str | None = None          # seed folder (relative to the repo root unless absolute)
    init_state: str | None = None        # focus_state.json to continue from (R3; precedence over seed_run)
    seed_min_step: int = 2_000_000
    hot_min_crashes: int = 5
    hot_floor_share: float = .2


@dataclass(frozen=True)
class LrDecayConfig:
    """Linear learning-rate decay (Ibrahim, 18 Nov 2026; DECISIONS #30). From start_step to end_step the
    actor's and the critics' Adam lrs fall linearly from their base values (actor: warm.actor_lr once it
    applies, else agent.learning_rate; critics: agent.learning_rate) to `floor` x base, then stay there.
    The entropy coefficient's lr is never scaled. Off by default (omitted from config.json); it can be
    switched on when resuming (train.RESUME_OVERRIDABLE), which is how a run is branched into an A/B."""
    enabled: bool = False
    start_step: int = 0
    end_step: int = 0
    floor: float = .1

    def check(self):
        """Raise on an invalid schedule while on. Not in __post_init__: --set overrides arrive one field at a
        time, so 'enabled=True' comes before its steps. Checked at run start (LrDecayCallback) and by scale()."""
        if self.enabled and not (0 <= self.start_step < self.end_step and 0. < self.floor <= 1.):
            raise ValueError(f'lr_decay needs 0 <= start_step < end_step and 0 < floor <= 1 '
                             f'(start {self.start_step}, end {self.end_step}, floor {self.floor})')
        return self

    def scale(self, step):
        """lr multiplier at env step `step` (None while off)."""
        if not self.check().enabled:
            return None
        f = min(1., max(0., (step - self.start_step) / (self.end_step - self.start_step)))
        return 1. - (1. - self.floor) * f


@dataclass(frozen=True)
class CrashEmphasisConfig:
    """Crash emphasis (docs/specs/R5_apex_split.md §3, DECISIONS #32): from start_step on, transitions in the
    last horizon_s before a terminal failure are drawn `factor` x as often in training batches
    (buffers.BonusNStepReplayBuffer crash_near / _emphasize_crashes; callbacks.CrashEmphasisCallback).
    Off by default (omitted from config.json)."""
    enabled: bool = False
    factor: float = 3.
    horizon_s: float = 2.
    start_step: int = 0

    def __post_init__(self):
        if not (self.factor >= 1. and self.horizon_s > 0. and self.start_step >= 0):
            raise ValueError(f'invalid crash_emphasis {self}')


@dataclass(frozen=True)
class BestRuleConfig:
    """M1 best rule (docs/specs/MONZA_driver_m1.md §3), the same for every evaluated track. Off by default (omitted
    from config.json): best.zip / best_aided.zip as before. On: an evaluation at step > 0 is eligible if its
    deterministic episode completed >= min_det_flying flying laps (laps 2..eval_laps) and >= min_sto_clean of its
    stochastic 1-lap episodes were clean; score = det_fastest_s (fastest deterministic flying lap [s]); a score within
    tie_s [s] of the current best is decided by more sto_clean, then by the lower sto_fastest_s. A new best overwrites
    checkpoints/best_<name>.zip (and laps/<name>_best_det.npz); best.zip / best_aided.zip are never written and the
    deterministic trace is kept only for the last evaluation (laps/<name>_last_det.npz), not per step.
    name = the run's own track's tag (the second evaluation set has its own SecondEvalConfig.name)."""
    enabled: bool = False
    name: str = 'main'
    min_det_flying: int = 2
    min_sto_clean: int = 7               # of EvalConfig.stochastic_laps (Ibrahim, 27 Nov 2026: 7/10)
    tie_s: float = .05


@dataclass(frozen=True)
class SecondEvalConfig:
    """M1 §3: a second evaluation set on another track (Barcelona while training on Monza), built in the main process
    from `env` (its own track, xi_ref, split points and data/ caches), at step 0, every `interval` steps and at the end,
    with `stochastic_laps` stochastic laps (seeds EvalConfig.seed + k) and the TrainConfig.best rule (best_<name>.zip).
    Records go to evals_<name>.jsonl; it never saves last.zip or the replay buffer. same_env_as_init: `env` must equal
    the init_from source run's config.json env except eval_laps (checked at the start of a fresh run). Off by
    default (omitted from config.json)."""
    enabled: bool = False
    name: str = 'second'
    env: EnvConfig = field(default_factory=EnvConfig)
    interval: int = 250_000
    stochastic_laps: int = 10
    same_env_as_init: bool = True


@dataclass(frozen=True)
class EscalateConfig:
    """M1 §5 stop rules on the run's own (main-track) evaluations; each is checked once, at the first step >= its step
    (None = never), and a firing check stops the run gracefully (final evaluation, last.zip + replay buffer saved,
    stop_reason 'escalate_E1' / 'escalate_E2'). A resume after that is refused unless it passes an escalate.* override.
    E1: no evaluation so far had det_n_flying >= e1_min_det_flying AND the best sto_clean so far is <= e1_max_sto_clean.
    E2: the fastest deterministic flying lap of any evaluation so far (None = none) is > e2_max_fastest_s [s]
    (94.0 = 1.086 x Monza's 86.54 s QSS on the line). Off by default (omitted from config.json)."""
    enabled: bool = False
    e1_step: int | None = 750_000
    e1_min_det_flying: int = 1
    e1_max_sto_clean: int = 2
    e2_step: int | None = 2_000_000
    e2_max_fastest_s: float = 94.


R2_TRAIN_KEYS = ('bonus_schedule', 'focus_update')      # TrainConfig blocks of the R2 training aids
R2_AGENT_KEYS = ('low_noise_envs', 'low_noise_std_scale')
R3_WARM_KEYS = ('pre_exit_horizon', 'pre_exit_warn_q', 'pre_exit_warn_blocks')   # omitted like the R2 blocks
R4_WARM_KEYS = ('speed_relabel', 'speed_relabel_max_unresolved', 'fallback_steps', 'probe_before_m')
R4_EVAL_KEYS = ('full_throttle_pedal', 'brake_pedal')   # omitted (at defaults) unless an R4 term is on
R6_WARM_KEYS = ('throttle_relabel', 'offline_critic_lr_scale', 'throttle_gate_batch', 'throttle_gate_tol',
                'throttle_gate_blocks')                 # omitted while all at their defaults
M1_WARM_KEYS = ('transfer', 'init_sha256', 'transfer_env_diffs')   # omitted while all at their defaults
M1_TRAIN_KEYS = ('best', 'second_eval', 'escalate')     # TrainConfig blocks omitted while at their defaults


@dataclass(frozen=True)
class TrainConfig:
    preset: str = 'full'
    seed: int = 0
    env: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    demos: DemoDataConfig = field(default_factory=DemoDataConfig)
    bc: BCConfig = field(default_factory=BCConfig)
    warmup: WarmupConfig = field(default_factory=WarmupConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    warm: WarmStartConfig = field(default_factory=WarmStartConfig)
    stop: StopConfig = field(default_factory=StopConfig)
    bonus_schedule: BonusScheduleConfig = field(default_factory=BonusScheduleConfig)   # R2 (corner_bonus)
    focus_update: FocusUpdateConfig = field(default_factory=FocusUpdateConfig)         # R2 (focus)
    lr_decay: LrDecayConfig = field(default_factory=LrDecayConfig)     # omitted from config.json while off
    crash_emphasis: CrashEmphasisConfig = field(default_factory=CrashEmphasisConfig)   # omitted while off
    best: BestRuleConfig = field(default_factory=BestRuleConfig)          # M1; omitted while off
    second_eval: SecondEvalConfig = field(default_factory=SecondEvalConfig)   # M1; omitted while off
    escalate: EscalateConfig = field(default_factory=EscalateConfig)      # M1; omitted while off
    lifetime_schedules: bool = False    # R6 §2.3: LrDecay / Retry / CrashEmphasis callbacks read num_timesteps +
                                         # status lifetime_steps_offset (warm start: the source's lifetime steps),
                                         # so a warm-started run continues the source's schedules. Omitted while off
    init_from: str | None = None        # model .zip for init_mode 'warm' (absolute; CLI --init-from);
                                         # its run folder (zip's parents[1]) must hold config.json
    strict_provenance: bool = True       # refuse a run / resume with uncommitted tracked rlsetup changes
                                         # (unless --allow-dirty); False for the smoke presets
    # sim-runner benchmark (D1_sim_runner §4): 4 workers = P-cores, 1 torch thread is fastest,
    # gradient_steps 2 per vector step = UTD 0.5 (~330 decisions/s measured end to end).
    n_envs: int = 4
    gradient_steps: int = 2
    torch_threads: int = 1
    device: str = 'cpu'                  # torch device of the SAC networks ('cuda' on the Windows RTX box)
    total_timesteps: int = 2_000_000     # PLACEHOLDER until the smoke-run extrapolation (§11)
    max_wall_h: float | None = None      # PLACEHOLDER: per seed; set from Ibrahim's compute budget
                                         # (D2 question 2). None = no wall-clock limit
    checkpoint_interval: int | None = 100_000   # checkpoints/step_<n>.zip; None (or 0) = no step_<n>.zip at all
                                         # (M1 §4; last.zip is still written at every evaluation)
    save_replay_buffer: bool = True      # replay_buffer.pkl at the end / wall-limit stop (D3); False
                                         # disables every buffer save, incl. the periodic one below
    replay_buffer_save_every: int | None = None   # steps between periodic replay_buffer.pkl saves
                                         # (atomic, for crash-safe resume); None = checkpoint_interval
                                         # (none if that is None), 0 = only at the end. ~1.3 GB per save at buffer_size 1M.
                                         # When > 0 the buffer is also saved at every evaluation,
                                         # together with last.zip (QA D2 m4)
    resume_empty_buffer_min_batches: int = 10   # resume WITHOUT replay_buffer.pkl: no gradient updates
                                         # until the buffer holds agent.batch_size x this many
                                         # transitions (lead decision, QA D2 follow-up)
    demo_dir: str = 'data/demos'         # relative to the repo root unless absolute
    runs_root: str = 'runs/D2'           # relative to the repo root unless absolute
    vec_start_method: str = DEFAULT_START_METHOD   # forkserver; spawn on Windows

    @property
    def r2_aids(self):
        """True if any R2 training aid is on (corner bonus, focused starts, low-noise envs)."""
        return bool(self.env.corner_bonus.enabled or self.env.focus.enabled or self.agent.low_noise_envs)

    def to_dict(self):
        """asdict with EnvConfig.to_dict for `env`; without any R2 aid on, the R2 blocks that equal
        their defaults are left out too, so pre-R2 configs (and their JSON) are unchanged. Without
        an R4 term (EnvConfig.r4) and without warm.speed_relabel, the R4 warm / eval fields at their
        defaults are left out (pre-R4 configs round-trip byte-equal)."""
        d = asdict(self)
        d['env'] = self.env.to_dict()
        if not (self.env.r4 or self.warm.speed_relabel):
            for block, keys, default in (('warm', R4_WARM_KEYS, WarmStartConfig()), ('eval', R4_EVAL_KEYS, EvalConfig())):
                for k in keys:
                    if getattr(getattr(self, block), k) == getattr(default, k):
                        del d[block][k]
        if not self.r2_aids:
            for k in R2_TRAIN_KEYS:
                if getattr(self, k) == type(getattr(self, k))():
                    del d[k]
            for k in R2_AGENT_KEYS:
                if getattr(self.agent, k) == getattr(AgentConfig(), k):
                    del d['agent'][k]
            for k in R3_WARM_KEYS:
                if getattr(self.warm, k) == getattr(WarmStartConfig(), k):
                    del d['warm'][k]
        if self.lr_decay == LrDecayConfig():
            del d['lr_decay']
        if self.crash_emphasis == CrashEmphasisConfig():
            del d['crash_emphasis']
        if all(getattr(self.warm, k) == getattr(WarmStartConfig(), k) for k in R6_WARM_KEYS):
            for k in R6_WARM_KEYS:
                del d['warm'][k]
        if all(getattr(self.warm, k) == getattr(WarmStartConfig(), k) for k in M1_WARM_KEYS):
            for k in M1_WARM_KEYS:
                del d['warm'][k]
        for k in M1_TRAIN_KEYS:
            if getattr(self, k) == type(getattr(self, k))():
                del d[k]
        if 'second_eval' in d:
            d['second_eval']['env'] = self.second_eval.env.to_dict()
        if not self.lifetime_schedules:
            del d['lifetime_schedules']
        return d

    @property
    def buffer_save_interval(self):
        """Steps between periodic replay-buffer saves; 0 = none (only the final save)."""
        if not self.save_replay_buffer:
            return 0
        if self.replay_buffer_save_every is None:
            return int(self.checkpoint_interval or 0)
        return int(self.replay_buffer_save_every)

    @property
    def utd(self):
        """Gradient steps per env transition."""
        return self.gradient_steps / (self.n_envs * self.agent.train_freq)


def _smoke():
    """~20 min single-seed check (spec §11 step 1): demos as full; BC <= 10 epochs + gate;
    offline 5k; online warm-up 10k; RL until 20 min wall; probe every 5k; eval every 25k with
    3 stochastic laps."""
    c = TrainConfig(preset='smoke', strict_provenance=False)
    return replace(c, total_timesteps=10_000_000, max_wall_h=20 / 60, checkpoint_interval=25_000,
                   bc=replace(c.bc, max_epochs=10),
                   warmup=replace(c.warmup, offline_blocks=5, online_warmup_steps=10_000),
                   guard=replace(c.guard, interval=5_000),
                   eval=replace(c.eval, interval=25_000, stochastic_laps=3))


def _r1_warm():
    """R1 (time_pbrs reward) warm-started from a trained ref_tracking driver (--init-from) with
    its Adam states and its replay buffer relabelled to R1: offline critic 25k grad steps, online
    critic phase 20k, then full SAC; guard 0.65 x the loaded actor's probe; 3M cap, 4 h, plateau
    stop (R1 spec §2.4, §5, Amendment 1)."""
    c = TrainConfig(preset='r1_warm')
    return replace(c, total_timesteps=3_000_000, max_wall_h=4.,
                   env=replace(c.env, reward=replace(c.env.reward, mode='time_pbrs')),
                   agent=replace(c.agent, init_mode='warm'),
                   guard=replace(c.guard, threshold=.65),
                   stop=replace(c.stop, plateau=True))


def _r1_warm_smoke():
    """r1_warm to 150k env steps (Amendment 1 §D: offline critic 25k grad steps, online critic
    20k, then 130k RL; ~15 min): eval every 25k with 3 stochastic laps, probe every 5k, no
    plateau stop, dirty tree allowed. max_wall_h 0.5 is only a safety cap (the step count ends it)."""
    c = _r1_warm()
    return replace(c, preset='r1_warm_smoke', total_timesteps=150_000, max_wall_h=.5,
                   checkpoint_interval=25_000, strict_provenance=False,
                   eval=replace(c.eval, interval=25_000, stochastic_laps=3),
                   guard=replace(c.guard, interval=5_000),
                   stop=replace(c.stop, plateau=False))


def _p1_tum():
    """sf70h_tum car with the TUM-like setup p1_TUM (rlsetup/driving/setups.py) and 15 kN m brakes,
    ERS / DRS off; otherwise the settings of run sf70h_mac_r1: time_pbrs reward from scratch, demo
    speed fraction (0.5, 0.8), BC gate recorded but not required, no step / wall-clock cap (runs
    until stopped). Run name: p1_TUM."""
    c = TrainConfig(preset='p1_TUM')
    return replace(c, total_timesteps=1_000_000_000, max_wall_h=None,
                   env=replace(c.env, car='sf70h_tum', ers=False, setup='p1_TUM', max_brake_torque_Nm=15000.,
                               reward=replace(c.env.reward, mode='time_pbrs')),
                   demos=replace(c.demos, fraction_range=(.5, .8)),
                   bc=replace(c.bc, gate_required=False))


def _p0_tumref():
    """Like p1_TUM but with the old setup p0 (12 kN m brakes) and TUM's raceline as xi_ref
    (EnvConfig.reference = 'raceline', Track.reference): the reference-line counterpart of
    p1_TUM. Run name: p0_TUMref."""
    c = _p1_tum()
    return replace(c, preset='p0_TUMref',
                   env=replace(c.env, setup='p0', max_brake_torque_Nm=12000., reference='raceline'))


def _bcn():
    """p1_TUM's recipe on Barcelona (racetrack-database Catalunya) with the QSS-best setup
    bcn_best and 15 kN m brakes (docs/results/bcn/SETUP_SELECTION.md). Run name: bcn."""
    c = _p1_tum()
    return replace(c, preset='bcn', env=replace(c.env, track='Catalunya', setup='bcn_best', max_brake_torque_Nm=15000.))


def _f1_sha():
    """p1_TUM's recipe (time_pbrs from scratch, demo f (0.5, 0.8), BC gate not required, ERS off,
    15 kN m, safe line, no step / wall cap) on Shanghai with the car sf70h_f1 (ocd_first_lap branch
    sf70h-f1; run with PYTHONPATH=<that worktree>) and its setup p1_TUM_f1 (setups.py: car bias
    0.58, heave damping 0.3 PLACEHOLDER). Steering action +-1 = the car's 0.30 rad lock (env.py).
    Demo / settle traction control re-tuned for the peakier tyre (Fx peak at kappa 0.075-0.081,
    was 0.14-0.27): cut starts at rear slip 0.06 and is complete at 0.09 (span 0.03), just past
    the peak. PLACEHOLDER; 0.06 = the start that drove the closed-loop TUM lap on this car
    (SF70H_F1_UPGRADE.md §3). Run name: f1_sha."""
    c = _p1_tum()
    return replace(c, preset='f1_sha',
                   env=replace(c.env, car='sf70h_f1', setup='p1_TUM_f1',
                               demo=replace(c.env.demo, traction_slip_start=.06, traction_slip_span=.03)))


LINE_IQP_W35 = 'csv:docs/results/shanghai_line_setup/line_iqp_w3.5.csv'   # ReferenceLine digest eaf1792a00be2da0


def _f1_sha_w35():
    """f1_sha with only xi_ref changed: the converged (iterated-QP) minimum-curvature line with
    a 3.5 m width allowance (docs/results/shanghai_line_setup/NOTES.md: footprint fully inside,
    min clearance +0.10 m; QSS p1_TUM_f1 96.01 s vs 102.53 s on the safe line). The start
    placement, settle, demonstrations and evaluation start follow it (env.py drive_line);
    progress, the lap line and the QSS start-speed profile stay on Track.path. Run name: f1_sha_w35."""
    c = _f1_sha()
    return replace(c, preset='f1_sha_w35', env=replace(c.env, reference=LINE_IQP_W35))


def _f1_best_w35():
    """f1_sha_w35 with only the setup changed to the QSS-best Shanghai setup sha_f1_best
    (docs/results/shanghai_line_setup/NOTES.md; QSS 93.83 s on this line). Run name: f1_best_w35."""
    c = _f1_sha_w35()
    return replace(c, preset='f1_best_w35', env=replace(c.env, setup='sha_f1_best'))


F1_BEST_W35_RUN = 'runs/mac/D2/f1_best_w35/seed0'   # R2 warm-start source and focus seed
# R2 Amendment 2 (DECISIONS #24): warm start from the source's last.zip (num_timesteps 12,350,000; its
# critic matches the end-of-run replay buffer), not best.zip (9.2M). Absolute, like --init-from.
F1_R2_INIT = str(Path(__file__).resolve().parents[2] / F1_BEST_W35_RUN / 'checkpoints' / 'last.zip')


def _f1_r2():
    """R2 (docs/specs/R2_review.md + Amendments 1-2; DECISIONS #22-24): f1_best_w35 (same driver
    definition) + clean-corner exit bonus (B = 3, w = 1 until 2M, fade to 0 at 4M, reportable from
    8M; early trigger at a clean lap 2 <= 95 s) + focused starts (25 %, seeded from f1_best_w35's
    crashes) + low-noise rollouts on env 3 (0.3 sigma); warm start by default from f1_best_w35
    last.zip (F1_R2_INIT, 12.35M steps = lifetime_steps_offset; --init-from overrides) with its
    replay buffer adopted unrelabelled (already time_pbrs), actor lr 1e-4 from the unfreeze, guard
    0.65 (baseline = the loaded actor's probe); no step / wall cap, no plateau stop. Run name: f1_r2."""
    c = _f1_best_w35()
    return replace(c, preset='f1_r2', total_timesteps=1_000_000_000, max_wall_h=None, init_from=F1_R2_INIT,
                   env=replace(c.env, corner_bonus=replace(c.env.corner_bonus, enabled=True),
                               focus=replace(c.env.focus, enabled=True)),
                   agent=replace(c.agent, init_mode='warm', low_noise_envs=(3,)),
                   warm=replace(c.warm, relabel=False, actor_lr=1e-4),
                   guard=replace(c.guard, threshold=.65),
                   focus_update=replace(c.focus_update, seed_run=F1_BEST_W35_RUN),
                   stop=replace(c.stop, plateau=False))


F1_R2_RUN = 'runs/mac/D2/f1_r2/seed0'   # R3 warm-start source (stopped at 7.40M, DECISIONS #25)
F1_R3_INIT = str(Path(__file__).resolve().parents[2] / F1_R2_RUN / 'checkpoints' / 'last.zip')


def _f1_r3():
    """R3 (docs/specs/R3_bigger_bonus.md + R3_review.md; DECISIONS #25): f1_r2 with the corner
    bonus at B = 30 per corner, floor 0.85, kept on (w = 1, never fade: hold_until None, so no
    trigger, nothing reportable, only best_aided.zip); warm start by default from f1_r2 last.zip
    (F1_R3_INIT, 7.40M steps; lifetime offset 12.35M + 7.40M = 19.75M) with f1_r2's own replay buffer
    (warm.init_buffer None -> <f1_r2>/replay_buffer.pkl) whose bonuses are relabelled exactly from
    (3, 0.75) to (30, 0.85) (buffers.relabel_bonuses); offline critic 50k grad steps (pre-exit probe);
    focused starts continue from f1_r2's focus_state.json (init_state, not re-seeded). Everything
    else as f1_r2 (focus 25 %, low-noise env 3, actor lr 1e-4, guard 0.65, no plateau stop, no
    step / wall cap). Laps are aided while the bonus is on. Run name: f1_r3."""
    c = _f1_r2()
    return replace(c, preset='f1_r3', init_from=F1_R3_INIT,
                   env=replace(c.env, corner_bonus=replace(c.env.corner_bonus, bonus=30., floor_ratio=.85)),
                   warm=replace(c.warm, offline_critic_grad_steps=50_000),
                   bonus_schedule=replace(c.bonus_schedule, hold_until=None),
                   focus_update=replace(c.focus_update, seed_run=None, init_state=f'{F1_R2_RUN}/focus_state.json'))


def _f1_r4():
    """R4 (docs/specs/R4_speed_profile.md + binding R4_review.md; DECISIONS #26): f1_r2's recipe with the
    R2/R3 exit bonus replaced by (a) the speed-profile potential Phi_v = 20 g(v, v_qss(s)), sigma 0.3,
    in the env reward (potential-based, gamma Phi_v' - Phi_v) and (b) corner entry + exit terms
    B_in = B_out = 10 per unit (sigma 0.3; entry = window start, paid at the entry crossing, taken back
    on a terminal failure before the unit's exit; exit paid at the exit), stored as the buffer bonus
    with w = 1 (never fade: hold_until None, no trigger, nothing reportable, only best_aided.zip).
    Warm start from f1_best_w35 last.zip (F1_R2_INIT, 12.35M = lifetime offset 0 + 12,350,000) with its
    pre-R2 replay buffer adopted and relabelled exactly (warm.speed_relabel; fallback: fresh buffer of
    200k frozen-actor transitions); offline critic 50k grad steps with pre-entry / pre-exit probes
    (rows <= 150 m before, recovered s); focused starts seeded from f1_best_w35's crashes; low-noise
    env 3, actor lr 1e-4, guard 0.65, no plateau stop, no step / wall cap. Run name: f1_r4."""
    c = _f1_r2()
    return replace(c, preset='f1_r4', init_from=F1_R2_INIT,
                   env=replace(c.env, reward=replace(c.env.reward, speed_k=20., speed_sigma=.3),
                               corner_bonus=replace(c.env.corner_bonus, mode='entry_exit', bonus_in=10., bonus_out=10.,
                                                    sigma=.3)),
                   warm=replace(c.warm, relabel=False, speed_relabel=True, offline_critic_grad_steps=50_000),
                   bonus_schedule=replace(c.bonus_schedule, hold_until=None),
                   focus_update=replace(c.focus_update, seed_run=F1_BEST_W35_RUN, init_state=None))


def _f1_r4_scratch():
    """f1_best_w35 from scratch (demos + BC, no warm start, no focused starts, no low-noise rollouts, same
    guard and evaluation) with only the reward changed to f1_r4's, so that f1_best_w35 is the control
    run of the reward: speed potential Phi_v (k_v 20, sigma 0.3) + corner entry / exit terms (B_in = B_out = 10,
    sigma 0.3, QSS targets unchanged), never fading (w = 1 from step 0, no trigger, nothing reportable, only
    best_aided.zip). Demo rewards and buffer rows carry the same terms (demos.py). One more difference from
    f1_best_w35: actor lr 1e-4 from the unfreeze (warm.actor_lr), because the control trained at 1e-4 from
    its guard rollback at 30k on (docs/specs/R4_scratch_review.md B1), which would otherwise depend on whether
    this run's guard fires. Guard and rollback logic unchanged. Run name: f1_r4_scratch."""
    c = _f1_best_w35()
    return replace(c, preset='f1_r4_scratch',
                   env=replace(c.env, reward=replace(c.env.reward, speed_k=20., speed_sigma=.3),
                               corner_bonus=replace(c.env.corner_bonus, enabled=True, mode='entry_exit', bonus_in=10.,
                                                    bonus_out=10., sigma=.3)),
                   warm=replace(c.warm, actor_lr=1e-4),
                   bonus_schedule=replace(c.bonus_schedule, hold_until=None))


LINE_BCN_IQP_W3 = 'csv:docs/results/bcn_line_setup/line_iqp_w3.csv'
# Corner line penalty k of bcn_f1_r4 [reward units per m driven per m past the free band]. Sized (Ibrahim,
# 17 Nov 2026) so that 1 m past the free band through every corner window costs as much as R4's maximum corner
# terms: (10 + 10) x 8 units = 160 per lap (3.5 % of the 4602.6 m progress) / 2269.9 m of windows = 0.0705
# (corner table 6313f2151e24, QSS 80.111 s on the line).
BCN_LINE_K = .0705


def _bcn_f1_r4():
    """Barcelona (Catalunya) with the F1 car (Ibrahim, 17 Nov 2026): f1_r4_scratch (demos + BC, R4 reward:
    speed potential 20 / sigma 0.3 + corner entry / exit terms 10 + 10, never fading; actor lr 1e-4 from the
    unfreeze) with track Catalunya, setup bcn_f1_best (docs/results/bcn_line_setup/sweep.json; QSS 80.11 s on
    the line), xi_ref = the iterated-QP min-curvature line with a 3.0 m width allowance (tightest IQP line
    whose footprint fits everywhere, min clearance +0.01 m; lines.json) plus the corner line penalty
    (RewardConfig.line_k = BCN_LINE_K, free band 0.5 m, cap 0.5 per m, inside the corner windows). No step /
    wall cap and no plateau stop: runs until Ibrahim stops it. Run name: bcn_f1_r4."""
    c = _f1_r4_scratch()
    return replace(c, preset='bcn_f1_r4', total_timesteps=1_000_000_000, max_wall_h=None,
                   env=replace(c.env, track='Catalunya', setup='bcn_f1_best', reference=LINE_BCN_IQP_W3,
                               reward=replace(c.env.reward, line_k=BCN_LINE_K, line_free_m=.5, line_cap=.5)),
                   stop=replace(c.stop, plateau=False))


LINE_BCN_IQP_W4 = 'csv:docs/results/bcn_line_setup/line_iqp_w4.csv'
# k of bcn_f1_r4_w4, sized by the same rule as BCN_LINE_K: 160 / 2287.9 m of windows = 0.0699 (corner table
# 59422f219dba on IQP w4.0, QSS 80.818 s on the line).
BCN_W4_LINE_K = .0699


def _bcn_f1_r4_w4():
    """bcn_f1_r4 on a line with room at the apexes (Ibrahim, 18 Nov 2026): bcn_f1_r4 (5.2M steps, best lap 2
    85.30 s) left the track mostly by clipping an apex by ~0.5 m, inside the 0.5 m free band, on a line with
    +0.01 m footprint clearance. Here xi_ref = IQP w4.0 (min clearance +0.51 m; lines.json) and the free band is
    0.2 m, so inside a corner window the line penalty starts at least 0.31 m before any track edge; k =
    BCN_W4_LINE_K, cap 0.5 per m. Otherwise bcn_f1_r4 (from scratch). Run name: bcn_f1_r4_w4."""
    c = _bcn_f1_r4()
    return replace(c, preset='bcn_f1_r4_w4',
                   env=replace(c.env, reference=LINE_BCN_IQP_W4,
                               reward=replace(c.env.reward, line_k=BCN_W4_LINE_K, line_free_m=.2, line_cap=.5)))


def _bcn_f1_r4_retry():
    """bcn_f1_r4 from scratch with crash retries and lr decay (Ibrahim, 19 Nov 2026; DECISIONS #31): after a
    crash, 75 % of the next training resets retry it (hand-over at the previous corner exit, settle at 0.5-0.8,
    the first 3 s of the policy's run-up never trained on), from 500k steps on (from step 0 the smoke run
    collapsed by 50k); learning switches on 150 m before the retried corner's braking point (learn_before_m,
    from 2M: the 3 s timer covered most braking zones, the previous exit is only 51 m before T14); linear lr decay of actor + critics from 3M to 6.2M down to 1/100, then held.
    Run name: bcn_f1_r4_retry."""
    c = _bcn_f1_r4()
    return replace(c, preset='bcn_f1_r4_retry',
                   env=replace(c.env, retry=RetryConfig(enabled=True, prob=.75, warmup_s=3., start_step=500_000,
                                                         learn_before_m=150.)),
                   lr_decay=LrDecayConfig(enabled=True, start_step=3_000_000, end_step=6_200_000, floor=.01))


# R5 (docs/specs/R5_apex_split.md, DECISIONS #32): exit-speed term 20 per corner at h = 1 over the 150 m from the
# last apex to the exit (all 8 units of corner table 6313f2151e24) = 160 per lap at most, 3.5 % of 4602 m progress.
BCN_R5_EXIT_K = 20. / 150.


# Barcelona T2 apex on Track.path (DECISIONS #33): largest curvature of the left-hander (radius 51 m) and the line's
# closest approach to its inside (+1.4 m) are both at ~930 m; T1's apex is ~850 m, the direction change ~895 m.
# The QSS speed dip of T2 (51.4 -> 48.5 m/s) is below the corner detection threshold, so U1 has only T1's apex.
BCN_T2_APEX_M = 930.


def _bcn_f1_r5():
    """bcn_f1_r4_retry from scratch with the R5 reward (Ibrahim, 19 Nov 2026; DECISIONS #32): corner entry / exit
    closeness terms set to 0 (the corner-bonus machinery stays on, so the never-fade schedule still files laps as
    aided -> best_aided.zip, as for the control), replaced by the apex split: inside a corner window, before the unit's last apex a strict
    line penalty (k 0.141 = 2 x BCN_LINE_K, free band 0.2 m, cap 0.5 per m), after it the usual one (k 0.0705,
    band 0.5 m) plus a one-sided exit-speed term BCN_R5_EXIT_K w h(v / v_qss) per metre (sigma 0.3), blended over
    20 m around the apex; and crash emphasis (the last 2 s before a terminal failure drawn 3 x as often) from
    500k with the retries. Retries, lr decay, line, setup, demos + BC, speed potential: as bcn_f1_r4_retry.
    U1 (T1 + T2) splits at T2's apex BCN_T2_APEX_M, not at T1's (DECISIONS #33). Guard threshold 0.4, as
    bcn_f1_r4_w4 (the 0.2 m strict band dips at 30-40k; the first Mac launch collapsed at 40k under 0.5).
    Control: bcn_f1_r4_retry. Run name: bcn_f1_r5."""
    c = _bcn_f1_r4_retry()
    return replace(c, preset='bcn_f1_r5',
                   env=replace(c.env, corner_bonus=replace(c.env.corner_bonus, bonus_in=0., bonus_out=0.),
                               reward=replace(c.env.reward, apex_split=True, line_k_pre=2 * BCN_LINE_K,
                                              line_free_pre_m=.2, exit_k=BCN_R5_EXIT_K, exit_sigma=.3,
                                              apex_blend_m=20., split_units=(1,), split_at_m=(BCN_T2_APEX_M,))),
                   guard=replace(c.guard, threshold=.4),
                   crash_emphasis=CrashEmphasisConfig(enabled=True, factor=3., horizon_s=2., start_step=500_000))


BCN_F1_R5_RUN = 'runs/mac/D2/bcn_f1_r5/seed0'
# R6 warm-start source (docs/specs/R6_throttle_remap.md §0, Ibrahim): the 7M checkpoint (= models/bcn_f1_r5_step7000k)
# and the run's only replay buffer (saved at 10.35M). Absolute, like --init-from.
BCN_F1_R6_INIT = str(Path(__file__).resolve().parents[2] / BCN_F1_R5_RUN / 'checkpoints' / 'step_7000000.zip')
BCN_F1_R6_BUFFER = str(Path(__file__).resolve().parents[2] / BCN_F1_R5_RUN / 'replay_buffer.pkl')
# R6 throttle remap (knee, a_sat) in action units: pedal 0.8 at the knee, 1.0 at 0.85 (spec §1.2)
R6_THROTTLE_REMAP = (.70, .85)


def _bcn_f1_r6():
    """R6 top-end throttle remap (docs/specs/R6_throttle_remap.md + architect review, 20 Nov 2026; offline critic lr
    3e-5 decided by Ibrahim): bcn_f1_r5 with only the throttle map changed, env.throttle_remap = (0.70, 0.85) (R3
    map up to 0.70, then pedal 1.0 at a = 0.85), warm-started from bcn_f1_r5 step_7000000.zip with its replay
    buffer (10.35M) relabelled exactly to the new map (warm.throttle_relabel). No offline critic phase (Ibrahim,
    21 Nov 2026, after the smoke's gate failed at 3e-5: 0.0006 -> 0.0193 in 5k steps, judged lr drift on a fixed
    buffer); the throttle gate (<= 1 %) is checked once on the loaded critic before learn(). Then 20k env steps of
    online critic phase at the schedule's lr (scale 0.01, critic 3e-6; actor + alpha frozen; as R3-R5 and the smoke.
    Was 100k until 21 Nov 2026: that 4M run collapsed from frozen-actor critic drift, reproduced without the remap,
    docs/handoff/R6_qa.md), then the unfreeze with actor lr 1e-4 (inherited) x the lr schedule. lifetime_schedules: the lr decay,
    retries and crash emphasis read num_timesteps + 7M, so lr scale 0.01 and retries / crash emphasis from step 0,
    as R5 at 7M. 4M steps, no plateau stop; reward, corner terms (never fade -> best_aided.zip), apex split, line,
    setup, alpha, gamma, n-step, batch, UTD, guard 0.4 unchanged. Run name: bcn_f1_r6b (runs/mac/D2; bcn_f1_r6 =
    the collapsed 100k-freeze run)."""
    c = _bcn_f1_r5()
    return replace(c, preset='bcn_f1_r6', total_timesteps=4_000_000, max_wall_h=None, init_from=BCN_F1_R6_INIT,
                   lifetime_schedules=True,
                   env=replace(c.env, throttle_remap=R6_THROTTLE_REMAP),
                   agent=replace(c.agent, init_mode='warm'),
                   warm=replace(c.warm, init_buffer=BCN_F1_R6_BUFFER, relabel=False, speed_relabel=False,
                                throttle_relabel=True, offline_critic_grad_steps=0, offline_critic_lr_scale=None,
                                critic_warmup_steps=20_000),
                   stop=replace(c.stop, plateau=False))


def _bcn_f1_r6_smoke():
    """bcn_f1_r6 compressed to 150k env steps (spec §4): no offline critic phase (as bcn_f1_r6; gate checked once),
    online critic phase 20k, then 130k RL; eval every 25k with 3 stochastic laps, probe every 5k, checkpoints every
    25k, dirty tree allowed; max_wall_h 1 is only a safety cap (the step count ends it)."""
    c = _bcn_f1_r6()
    return replace(c, preset='bcn_f1_r6_smoke', total_timesteps=150_000, max_wall_h=1., checkpoint_interval=25_000,
                   strict_provenance=False,
                   warm=replace(c.warm, critic_warmup_steps=20_000),
                   eval=replace(c.eval, interval=25_000, stochastic_laps=3),
                   guard=replace(c.guard, interval=5_000))


def _bcn_f1_r6_scratch():
    """bcn_f1_r5 from scratch with only the R6 throttle map changed (Ibrahim, 22 Nov 2026): env.throttle_remap =
    R6_THROTTLE_REMAP (R3 map up to a = 0.70, pedal 1.0 at a = 0.85; docs/specs/R6_throttle_remap.md §1). Everything
    else is bcn_f1_r5: demos + BC (the demo / settle driver acts through the R6 inverse, so a demo pedal of 1.0 is
    a = 0.85; the remap is part of the demo dataset key, so R3-map demos are never reused), the R5 reward, retries and
    crash emphasis from 500k, lr decay 3M -> 6.2M to 1/100, guard 0.4, no step cap, no plateau stop; no warm start,
    no lifetime schedules. Control: bcn_f1_r5 (its own 0 -> 10.35M curve). Run name: bcn_f1_r6_scratch."""
    c = _bcn_f1_r5()
    return replace(c, preset='bcn_f1_r6_scratch', env=replace(c.env, throttle_remap=R6_THROTTLE_REMAP))


def _bcn_f1_r6_scratch_smoke():
    """bcn_f1_r6_scratch compressed like the other smoke presets: 150k env steps (max_wall_h 1 only a safety cap),
    eval every 25k with 3 stochastic laps, probe every 5k, checkpoints every 25k, dirty tree allowed; demos, BC and
    the rest as bcn_f1_r6_scratch (retries / crash emphasis start at 500k, so not reached). Control: bcn_f1_r5."""
    c = _bcn_f1_r6_scratch()
    return replace(c, preset='bcn_f1_r6_scratch_smoke', total_timesteps=150_000, max_wall_h=1.,
                   checkpoint_interval=25_000, strict_provenance=False,
                   eval=replace(c.eval, interval=25_000, stochastic_laps=3),
                   guard=replace(c.guard, interval=5_000))


BCN_F1_R6B_RUN = 'runs/mac/D2/bcn_f1_r6b/seed0'
# M1 init (docs/specs/MONZA_driver_m1.md §0.1, Ibrahim): R6b's best_aided.zip (the A3 driver), sha256 asserted on load.
MONZA_M1_INIT = str(Path(__file__).resolve().parents[2] / BCN_F1_R6B_RUN / 'checkpoints' / 'best_aided.zip')
R6B_BEST_AIDED_SHA256 = 'a57d0136aa1a7a7fcafeee7f7e9375fcc7797a8ce088088b0b9ad5152bb69654'
# xi_ref on Monza: IQP min-curvature line, 3.0 m width allowance (= R6b's construction; the probe's
# runs/monza_probe/line_Monza_iqp_w3.csv copied byte-identically; footprint fit 100 %, min clearance +0.32 m).
LINE_MONZA_IQP_W3 = 'csv:docs/results/monza_line/line_iqp_w3.csv'
M1_EVAL_LAPS = 6                       # M1 §3: deterministic episode of 6 laps (laps 2-6 flying)


def _monza_f1_m1():
    """M1 (docs/specs/MONZA_driver_m1.md incl. Ibrahim's decisions of 27 Nov 2026): R6b's driver fine-tuned on Monza.
    Cross-track warm start (warm.transfer) from R6b best_aided.zip (sha256 asserted): actor, critics + targets, log alpha
    (0.0607) and the three Adam states; step counter 0; no init buffer, the buffer is prefilled with 200k Monza demo
    transitions (R6b's demo config: noise (0.05, 0.1, 0.1), fraction 0.5-0.8, gate 0.8; no BC, no Barcelona rows).
    Env = R6b's (bcn_f1_r6 preset) with only track Monza, xi_ref IQP w3.0 on Monza, no manual split points (every unit
    splits at its last apex), retries from step 0 and eval_laps 6; reward weights per metre, car sf70h_f1, setup
    bcn_f1_best, brakes, throttle remap, obs, starts unchanged. 20k env steps of online critic phase (actor + alpha
    frozen, no offline grad steps), then the unfreeze; actor lr 1e-4, critic 3e-4, lr scale 1.0 to 3.0M, linear decay to
    0.01 at 6.0M, held to 6.5M (own step axis: lifetime_schedules off); alpha learned (target -3); crash emphasis x3 from
    step 0; guard as R6b (0.4, window 200k, baseline = the R6b probe on Monza). Evaluation: Monza every 100k (6-lap
    det + 10 stochastic laps), Barcelona with R6b's env verbatim (6-lap det) every 250k, both at 0 and the end; best
    rule per track (>= 2 det flying laps and >= 7/10 clean stochastic, fastest det flying lap) -> best_monza.zip /
    best_bcn.zip; no step_*.zip, no best.zip / best_aided.zip; last.zip + replay_buffer.pkl overwritten at every Monza
    evaluation. Stop rules E1 (750k) / E2 (2.0M). Run name: monza_f1_m1 (runs/mac/D2)."""
    c = _bcn_f1_r6()
    env = replace(c.env, track='Monza', reference=LINE_MONZA_IQP_W3, eval_laps=M1_EVAL_LAPS,
                  reward=replace(c.env.reward, split_units=(), split_at_m=()),
                  retry=replace(c.env.retry, start_step=0))
    return replace(c, preset='monza_f1_m1', total_timesteps=6_500_000, max_wall_h=None, init_from=MONZA_M1_INIT,
                   lifetime_schedules=False, env=env,
                   warm=replace(c.warm, init_buffer=None, relabel=False, speed_relabel=False, throttle_relabel=False,
                                offline_critic_grad_steps=0, offline_critic_lr_scale=None, critic_warmup_steps=20_000,
                                actor_lr=1e-4, load_critics=True, load_alpha=True, load_optimizers=True, transfer=True,
                                init_sha256=R6B_BEST_AIDED_SHA256),
                   lr_decay=LrDecayConfig(enabled=True, start_step=3_000_000, end_step=6_000_000, floor=.01),
                   crash_emphasis=replace(c.crash_emphasis, start_step=0),
                   eval=replace(c.eval, interval=100_000, stochastic_laps=10, seed=0),
                   checkpoint_interval=None, replay_buffer_save_every=100_000,
                   best=BestRuleConfig(enabled=True, name='monza', min_det_flying=2, min_sto_clean=7, tie_s=.05),
                   second_eval=SecondEvalConfig(enabled=True, name='bcn', env=replace(c.env, eval_laps=M1_EVAL_LAPS),
                                                interval=250_000, stochastic_laps=10, same_env_as_init=True),
                   escalate=EscalateConfig(enabled=True), vec_start_method='spawn',
                   stop=replace(c.stop, plateau=False))


def _monza_f1_m1_smoke():
    """monza_f1_m1 compressed (spec §6.6): 150k env steps (max_wall_h 1 only a safety cap), Monza evaluation every 25k
    with 3 stochastic laps, Barcelona at 0 and 150k (3 stochastic laps), best rule clean bar 2 of the 3 stochastic laps
    (smoke only), dirty tree allowed. Everything else (demos, 20k frozen phase, lr, alpha, guard, files) as
    monza_f1_m1; E1 / E2 are not reached."""
    c = _monza_f1_m1()
    return replace(c, preset='monza_f1_m1_smoke', total_timesteps=150_000, max_wall_h=1., strict_provenance=False,
                   eval=replace(c.eval, interval=25_000, stochastic_laps=3),
                   replay_buffer_save_every=25_000,
                   best=replace(c.best, min_sto_clean=2),
                   second_eval=replace(c.second_eval, interval=150_000, stochastic_laps=3))


BCN_AC_SETUP = 'bcn_f1_best_ac'        # AC4b §8.2: data/ac/setups/bcn_f1_best_ac.ini (rlsetup.driving.setups.FILE_SETUPS)
# AC4b §3: the only env fields that may differ from R6b's config.json (agent.transfer_env_diffs)
BCN_AC_F4B_ENV_DIFFS = ('car', 'setup', 'max_brake_torque_Nm', 'demo.brake_cap', 'retry.start_step', 'eval_laps')
BCN_AC_F4B_E2_MAX_FASTEST_S = 90.0     # E2 threshold [s] = 1.086 x 82.861 s (AC QSS on the IQP w3.0 line, spec §1); a literal: no QSS call at import time,
                                       # the pre-launch check (sim-runner, spec §9) asserts the ratio against the live AC QSS; the test only the arithmetic


def _bcn_ac_f4b():
    """AC4b (docs/specs/AC_DRIVER_4b.md incl. Ibrahim's decisions of 29 Nov 2026): R6b's driver fine-tuned on the AC replica car
    'ac_sf70h' on Barcelona (Catalunya). Cross-track-style warm start (warm.transfer, as M1) from R6b best_aided.zip (sha256
    asserted): actor, critics + targets, log alpha (0.0607) and the three Adam states; step counter 0; no init buffer, the buffer
    is prefilled with 200k AC demo transitions (R6b's demo config: noise (0.05, 0.1, 0.1), fraction 0.5-0.8, gate 0.8; no BC, no
    R6b rows). Env = R6b's (bcn_f1_r6 preset) with only car 'ac_sf70h', setup 'bcn_f1_best_ac' (the saved AC file), brake torque
    and demo brake cap from rlsetup.ac.env.ac_env_config (AcCarConfig: 7.8 kN m, cap 0.603), retries from step 0 and eval_laps 6
    (= warm.transfer_env_diffs); track, xi_ref, apex split 930 m, reward per metre, throttle remap, obs, starts unchanged. 20k
    env steps of online critic phase (actor + alpha frozen, no offline grad steps), then the unfreeze; actor lr 1e-4, critic 3e-4,
    lr scale 1.0 to 1.0M, linear decay to 0.01 at 2.5M, held to 3.0M (own step axis: lifetime_schedules off); alpha learned
    (target -3); crash emphasis x3 from step 0; guard as R6b (0.4, window 200k, baseline = the zero-shot probe). Evaluation every
    100k (6-lap det + 10 stochastic laps; no second evaluation set), best rule >= 2 det flying laps and >= 7/10 clean stochastic,
    fastest det flying lap -> best_bcn_ac.zip; no step_*.zip; last.zip + replay_buffer.pkl overwritten at every evaluation. Stop
    rules E1 (500k) / E2 (1.5M, > 90.0 s). Run name: bcn_ac_f4b (runs/mac/D2). Needs ocd_first_lap-f1 on PYTHONPATH."""
    from ..ac.env import ac_env_config
    c = _bcn_f1_r6()
    ac = ac_env_config('Catalunya')
    env = replace(c.env, car=ac.car, setup=BCN_AC_SETUP, max_brake_torque_Nm=ac.max_brake_torque_Nm,
                  demo=replace(c.env.demo, brake_cap=ac.demo.brake_cap), eval_laps=M1_EVAL_LAPS,
                  retry=replace(c.env.retry, start_step=0))
    return replace(c, preset='bcn_ac_f4b', total_timesteps=3_000_000, max_wall_h=None, init_from=MONZA_M1_INIT,
                   lifetime_schedules=False, env=env,
                   warm=replace(c.warm, init_buffer=None, relabel=False, speed_relabel=False, throttle_relabel=False,
                                offline_critic_grad_steps=0, offline_critic_lr_scale=None, critic_warmup_steps=20_000,
                                actor_lr=1e-4, load_critics=True, load_alpha=True, load_optimizers=True, transfer=True,
                                init_sha256=R6B_BEST_AIDED_SHA256, transfer_env_diffs=BCN_AC_F4B_ENV_DIFFS),
                   lr_decay=LrDecayConfig(enabled=True, start_step=1_000_000, end_step=2_500_000, floor=.01),
                   crash_emphasis=replace(c.crash_emphasis, start_step=0),
                   eval=replace(c.eval, interval=100_000, stochastic_laps=10, seed=0),
                   checkpoint_interval=None, replay_buffer_save_every=100_000,
                   best=BestRuleConfig(enabled=True, name='bcn_ac', min_det_flying=2, min_sto_clean=7, tie_s=.05),
                   second_eval=SecondEvalConfig(enabled=False),
                   escalate=EscalateConfig(enabled=True, e1_step=500_000, e1_min_det_flying=1, e1_max_sto_clean=2,
                                           e2_step=1_500_000, e2_max_fastest_s=BCN_AC_F4B_E2_MAX_FASTEST_S),
                   vec_start_method='spawn', stop=replace(c.stop, plateau=False))


def _bcn_ac_f4b_smoke():
    """bcn_ac_f4b compressed (spec §8.3): 150k env steps (max_wall_h 1 only a safety cap), evaluation every 25k with 3 stochastic
    laps, best rule clean bar 2 of the 3 stochastic laps (smoke only), replay buffer saved every 25k, dirty tree allowed.
    Everything else (demos, 20k frozen phase, lr, alpha, guard, files) as bcn_ac_f4b; E1 / E2 are not reached."""
    c = _bcn_ac_f4b()
    return replace(c, preset='bcn_ac_f4b_smoke', total_timesteps=150_000, max_wall_h=1., strict_provenance=False,
                   eval=replace(c.eval, interval=25_000, stochastic_laps=3),
                   replay_buffer_save_every=25_000,
                   best=replace(c.best, min_sto_clean=2))


def _f1_r2_smoke():
    """f1_r2 compressed to 150k env steps (R2-9.2): w = 1 until 60k, fade to 0 at 120k,
    reportable from 150k (gap 30k); eval every 25k with 3 stochastic laps, probe every 5k,
    checkpoints every 25k, dirty tree allowed; max_wall_h 0.5 is only a safety cap. Same default
    warm start as f1_r2 (last.zip)."""
    c = _f1_r2()
    return replace(c, preset='f1_r2_smoke', total_timesteps=150_000, max_wall_h=.5,
                   checkpoint_interval=25_000, strict_provenance=False,
                   bonus_schedule=replace(c.bonus_schedule, hold_until=60_000, fade_until=120_000,
                                          bonus_free_before_report=30_000),
                   eval=replace(c.eval, interval=25_000, stochastic_laps=3),
                   guard=replace(c.guard, interval=5_000))


PRESETS = {'full': lambda: TrainConfig(preset='full'), 'smoke': _smoke, 'r1_warm': _r1_warm,
           'r1_warm_smoke': _r1_warm_smoke, 'p1_TUM': _p1_tum,
           'p0_TUMref': _p0_tumref, 'bcn': _bcn, 'bcn_f1_r4': _bcn_f1_r4, 'bcn_f1_r4_w4': _bcn_f1_r4_w4, 'bcn_f1_r4_retry': _bcn_f1_r4_retry, 'bcn_f1_r5': _bcn_f1_r5, 'bcn_f1_r6': _bcn_f1_r6, 'bcn_f1_r6_smoke': _bcn_f1_r6_smoke,
           'bcn_f1_r6_scratch': _bcn_f1_r6_scratch, 'bcn_f1_r6_scratch_smoke': _bcn_f1_r6_scratch_smoke, 'f1_sha': _f1_sha, 'f1_sha_w35': _f1_sha_w35,
           'f1_best_w35': _f1_best_w35, 'f1_r2': _f1_r2, 'f1_r2_smoke': _f1_r2_smoke, 'f1_r3': _f1_r3,
           'f1_r4': _f1_r4, 'f1_r4_scratch': _f1_r4_scratch,
           'monza_f1_m1': _monza_f1_m1, 'monza_f1_m1_smoke': _monza_f1_m1_smoke,
           'bcn_ac_f4b': _bcn_ac_f4b, 'bcn_ac_f4b_smoke': _bcn_ac_f4b_smoke}


# --- dict / override helpers (JSON round trip of nested frozen dataclasses) -------------------------
def config_from_dict(cls, d):
    """Rebuild dataclass `cls` from `asdict` output (lists back to tuples where the default is a
    tuple, nested dataclasses recursively). Unknown keys raise."""
    hints = typing.get_type_hints(cls)
    names = {f.name: f for f in fields(cls)}
    unknown = set(d) - set(names)
    if unknown:
        raise KeyError(f'{cls.__name__}: unknown fields {sorted(unknown)}')
    kw = {}
    for name, value in d.items():
        t = hints[name]
        if is_dataclass(t) and isinstance(value, dict):
            kw[name] = config_from_dict(t, value)
        elif isinstance(value, list):
            kw[name] = tuple(value)
        else:
            kw[name] = value
    return cls(**kw)


def train_config_from_dict(d):
    return config_from_dict(TrainConfig, d)


def _parse_value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def apply_overrides(cfg, overrides):
    """`overrides`: iterable of 'dotted.path=value' (value parsed as a Python literal, else a
    string), e.g. 'agent.batch_size=256', 'env.reward.c=0.05', 'max_wall_h=None'."""
    for item in overrides or ():
        if '=' not in item:
            raise ValueError(f'override {item!r} is not key=value')
        path, text = item.split('=', 1)
        keys = path.strip().split('.')
        value = _parse_value(text.strip())
        if isinstance(value, list):
            value = tuple(value)
        cfg = _replace_path(cfg, keys, value)
    return cfg


def _replace_path(obj, keys, value):
    name = keys[0]
    if name not in {f.name for f in fields(obj)}:
        raise KeyError(f'{type(obj).__name__} has no field {name!r}')
    if len(keys) == 1:
        return replace(obj, **{name: value})
    return replace(obj, **{name: _replace_path(getattr(obj, name), keys[1:], value)})


def config_json(cfg):
    """Canonical JSON text of a TrainConfig (sorted keys; hashed into provenance). R2 blocks that
    are off and at their defaults are omitted (TrainConfig.to_dict)."""
    return json.dumps(cfg.to_dict(), sort_keys=True, indent=1)
