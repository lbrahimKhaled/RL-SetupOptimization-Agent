"""A2 pilot protocol (spec §0 decisions 2, 6, 7; review A1-A8). Every number a job uses is here and is written into
the job's config.json; nothing is read from the R5 config implicitly except the env / reward / agent settings the
spec says to keep ("the R5 training config with the new setup and profile").

Units: env steps = decisions (25 Hz, 4 envs count 4 per vector step); distances [m] on Track.path; speeds [m/s].
"""
from dataclasses import dataclass, field, asdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from ..provenance import REPO_ROOT, sha256_file
from .paths import localize

OCD_F1_WORKTREE = Path(os.environ.get('A2_OCD_F1_WORKTREE', Path.home() / 'Desktop/RESEARCH/ocd_first_lap-f1'))            # car sf70h_f1
R5_MODEL_DIR = REPO_ROOT / 'models_main/bcn_f1_r5_step7000k/seed0'                          # read-only
CRITIC_BUNDLE = REPO_ROOT / 'runs/critic_c3/bundles_20261122_final/T0_E_critic1.pt'          # C3 critic 1, T0|E
C3_DATA_DIR = REPO_ROOT / 'runs/critic_c3/data/20261122_141106Z'                             # the bundle's build
OUT_ROOT = REPO_ROOT / 'runs/a2_pilot'
A1_PROPOSALS = REPO_ROOT / 'runs/actor_a1/deliver_20261123_120856Z/proposals.json'   # A1 delivery (round-1 C1, round-2 QSS)


@dataclass(frozen=True)
class FineTuneConfig:
    """Review A1-A3 (probe protocol, pinned). The SAC agent settings (reward, n-step 3, gamma 0.992, batch 512,
    target entropy) come from the driver checkpoint / config and are asserted equal to these where named here."""
    total_steps: int = 20_000                 # decision 0.2
    checkpoints: tuple = (10_000, 20_000)     # decision 0.2 / A5: both are evaluated
    n_envs: int = 4                           # one DummyVecEnv in one process (A3)
    gradient_steps: int = 2                   # per vector step (R5 UTD 0.5)
    batch_size: int = 512
    n_steps: int = 3
    gamma: float = 0.992
    buffer_size: int = 200_000                # empty buffer, never seeded from the source run (A2)
    min_buffer_batches: int = 10              # no update before 10 x 512 = 5120 transitions (train.py rule)
    lr_scale: float = 0.01                    # R5 lr decay floor (A3): critic 3e-4 x 0.01 = 3e-6
    actor_lr: float = 1e-4                    # R5's pickled actor lr (asserted): actor 1e-4 x 0.01 = 1e-6, as the probe
    freeze_alpha: bool = True                 # decision 0.6 / A1: alpha frozen at the source value
    crash_factor: float = 3.0                 # crash emphasis ON (A3), as R5
    crash_horizon_s: float = 2.0
    retry_starts: bool = False                # A3: retries, focus, guard, in-loop evals OFF
    torch_threads: int = 1


@dataclass(frozen=True)
class EvalConfig:
    """Selection (A5) and reporting (decision 0.2, A8) episodes. Start speeds are shared across setups (A7):
    v0 = eval_speed_fraction x min v_qss over the settle window from the start, evaluated on the source driver's
    original setup profile and passed as reset option start_speed."""
    report_laps: int = 6                      # lap 1 from the 200 m run-in (R5 eval_run_in_m), laps 2-6 flying
    select_laps: int = 4                      # laps 2-4 flying
    select_run_in_m: float = 1200.            # A5: different start from the reporting episode
    stochastic_laps: int = 10                 # 1-lap episodes, torch / reset seeds 0..9 (decision 0.2)
    stochastic_seed0: int = 0
    det_seed: int = 0                         # reset seed of the deterministic episodes (no randomness used)
    sto_until_clean: int = 0                  # round 2 (spec §0b.7): > 0 = run seeds seed0, seed0 + 1, ... until this many are
                                              # clean, at most sto_max attempts (0 = round 1: exactly stochastic_laps seeds)
    sto_max: int = 30


@dataclass(frozen=True)
class SnapshotScoring:
    """A3 S1 protocol (docs/specs/A3_single_track_final.md §3, K* rule 1-4). When set on A2Config, a job scores EVERY
    fine-tune snapshot (a no-fine-tune job: step 0 = the frozen source driver) with the deterministic reporting episode
    and the 7-clean-in-30 stochastic label (labels.label7; EvalConfig.sto_until_clean / sto_max must be 7 / 30). No
    selection episode and no kept snapshot (rule 3). Diagnostics logged per snapshot (D-2): the reporting trace, e /
    speed / edge margin on `window_m`, and the mean-action drift from the source policy on a fixed state set; per job:
    the training-episode failure positions."""
    window_m: tuple = (990., 1131.)   # [m, Track.path s] after U1 (737-990 m), before U2 (1,131 m): the ~1,060 m
                                      # det failure (spec §1, 'Selection-episode failures')
    drift_every: int = 10             # fixed state set = every 10th observation of the frozen source driver's det 1-lap
                                      # episode on its own (native) setup from the reporting start: 0.4 s (~20-30 m)
                                      # apart at 25 Hz, ~220 states (architect check §4)


@dataclass(frozen=True)
class DriverSource:
    """Saved driver and its matching training configuration, frozen by content hash."""

    name: str
    config_path: str
    checkpoint_path: str
    config_sha256: str
    checkpoint_sha256: str

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError('driver.name must not be empty')
        for field_name in ('config_path', 'checkpoint_path'):
            v = getattr(self, field_name)       # the path as the writing machine saw it (POSIX or Windows form)
            if not (PurePosixPath(v).is_absolute() or PureWindowsPath(v).is_absolute()):
                raise ValueError(f'driver.{field_name} must be an absolute path')
        for field_name in ('config_sha256', 'checkpoint_sha256'):
            if not re.fullmatch('[0-9a-f]{64}', getattr(self, field_name)):
                raise ValueError(f'driver.{field_name} must be a lowercase SHA-256 digest')

    def load_inputs(self) -> tuple[dict, Path]:
        """Validate both artifacts before reading the saved configuration or loading the policy."""
        config_path = localize(self.config_path)       # the stored path itself where it exists, else this checkout's copy
        checkpoint = localize(self.checkpoint_path)
        config = config_path.read_bytes()
        if hashlib.sha256(config).hexdigest() != self.config_sha256:
            raise ValueError(f'driver config SHA-256 mismatch: {config_path}')
        if sha256_file(checkpoint) != self.checkpoint_sha256:
            raise ValueError(f'driver checkpoint SHA-256 mismatch: {checkpoint}')
        return json.loads(config), checkpoint


@dataclass(frozen=True)
class A2Config:
    finetune: FineTuneConfig = field(default_factory=FineTuneConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    snap_rel_tol: float = 1e-9                # a knob within this relative distance of R5's value takes R5's exact value
    n_seed_pool: int = 5                      # A10: non-control jobs use seed (job index mod 5)
    driver: DriverSource | None = None       # legacy R5 when omitted
    scoring: SnapshotScoring | None = None   # A3 S1 snapshot scoring; None = the A2 selection protocol

    def to_dict(self):
        d = asdict(self)
        if self.driver is None:
            del d['driver']                    # preserve existing R5 job IDs and manifest hashes
        if self.scoring is None:
            del d['scoring']                   # preserve existing A2 job IDs and manifest hashes
        return d


def smoke_config(total_steps=6000, checkpoints=(5600, 6000)) -> A2Config:
    """Short fine-tune for smokes and the A4 determinism smoke (few hundred gradient updates after the 5120 rule)."""
    return A2Config(finetune=FineTuneConfig(total_steps=total_steps, checkpoints=tuple(checkpoints)))


def config_from_dict(d) -> A2Config:
    return A2Config(finetune=FineTuneConfig(**{**d['finetune'], 'checkpoints': tuple(d['finetune']['checkpoints'])}),
                    eval=EvalConfig(**d['eval']), snap_rel_tol=d['snap_rel_tol'], n_seed_pool=d['n_seed_pool'],
                    driver=DriverSource(**d['driver']) if 'driver' in d else None,
                    scoring=(SnapshotScoring(**{**d['scoring'], 'window_m': tuple(d['scoring']['window_m'])})
                             if 'scoring' in d else None))
