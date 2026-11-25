"""C3 input: the build of scripts/critic_c3_data.py (one build = round E; round T = a row subset, C3-R2).

`load_c3data(dir)` returns a `C3Data` (a `C2Data` with the C3 extras), so every C2 training / evaluation function runs
on it unchanged; the five-game one-hot follows from `games`. `restrict(d, mask)` gives round T: the same labels, the
same data hash and (`restrict_folds`) the round-E fold assignment restricted to the subset, asserted.
"""
from dataclasses import dataclass, field, fields
from pathlib import Path
import numpy as np
from .c2data import C2Data, load_c2data
from .config import REPO_ROOT
from .folds import rows_digest


@dataclass
class C3Data(C2Data):
    patch_era: np.ndarray = None        # (n,) 0 / 1 (F1 24 before / from 8 Jul 2024), -1 unknown date (R12)
    outside_box: np.ndarray = None      # (n,) bool (0b.1: all False under the 'drop' policy)
    game_track: np.ndarray = None       # (n,) the game's own track name (the layout key is `track_key`)
    round_T: np.ndarray = None          # (n,) bool: round-T rows of this build
    exact_lap: np.ndarray = None        # (n,) lap key of the exact telemetry lap, -1 none
    lap: dict = field(default_factory=dict)         # lap-level arrays (lap_*), seg{n}_*, ctx_* of the build
    row_index: np.ndarray = None        # (n,) position of each row in the round-E build (identity for round E)
    round: str = 'E'


def latest_c3_dir(root=REPO_ROOT / 'runs/critic_c3/data') -> Path:
    dirs = sorted(d for d in Path(root).iterdir() if (d / 'dataset.npz').exists() and (d / 'summary.json').exists())
    if not dirs:
        raise FileNotFoundError(f'no C3 data build under {root}; run scripts/critic_c3_data.py')
    return dirs[-1]


def load_c3data(data_dir=None) -> C3Data:
    d_dir = Path(data_dir) if data_dir is not None else latest_c3_dir()
    base = load_c2data(d_dir)
    z = np.load(d_dir / 'dataset.npz', allow_pickle=False)
    lap = {k: z[k] for k in z.files if k.startswith(('lap_', 'seg', 'ctx_'))}
    kw = {f.name: getattr(base, f.name) for f in fields(C2Data)}
    return C3Data(**kw, patch_era=z['patch_era'].astype(int), outside_box=z['outside_box'].astype(bool),
                  game_track=z['game_track'].astype(str), round_T=z['round_T'].astype(bool),
                  exact_lap=z['exact_lap'].astype(int), lap=lap, row_index=np.arange(len(base.gap)), round='E')


def restrict(d: C3Data, mask, name: str = 'T') -> C3Data:
    """Row subset with every per-row array restricted; labels, vocabularies, z, data_hash and build hash kept (C3-R2).
    `rows_sha256` is recomputed for the subset (the fold files of the subset carry it)."""
    mask = np.asarray(mask, bool)
    n = len(d.gap)
    kw = {}
    for f in fields(C3Data):
        v = getattr(d, f.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n and f.name not in ('z_raw', 'z_provisional',
                                                                                              'cells', 'cell_style'):
            kw[f.name] = v[mask]
        elif f.name == 'assists':
            kw[f.name] = {a: x[mask] for a, x in v.items()}
        else:
            kw[f.name] = v
    kw['rows_sha256'] = rows_digest(kw['setup_hash'], d.lap_s[mask])
    kw['round'] = name
    out = C3Data(**kw)
    assert np.all(np.isin(out.row_index, d.row_index)), 'round T must be a subset of round E'
    return out


def restrict_folds(folds_E: dict, d_sub: C3Data) -> dict:
    """{fold set: (R, n_sub)} = folds of round E at the subset's rows (C3-R2.2); asserted equal by construction."""
    out = {k: np.asarray(v)[:, d_sub.row_index] for k, v in folds_E.items()}
    for k, v in out.items():
        assert np.array_equal(v, np.asarray(folds_E[k])[:, d_sub.row_index]), k
    return out


__all__ = ['C3Data', 'latest_c3_dir', 'load_c3data', 'restrict', 'restrict_folds']
