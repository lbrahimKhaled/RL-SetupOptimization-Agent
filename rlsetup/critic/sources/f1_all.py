"""C3 adapter: f1laps exports of all five F1 games (F1 2020, F1 23, F1 24, F1 25, F1 26).

Differences from the C2 adapter (`f1laps.F1LapsAdapter`), everything else is inherited:
- `to_knobs` needs the row's game ('game' column of the table) and applies decision 8 (`f1_older_map`).
- `style_inputs` runs the C3-R4 lap QC first (`lap_qc`): a lap is accepted for style only if its time map and every
  used channel have strictly increasing time / no backward distance step over the whole lap, the time closure is
  <= 1 % and the last sample of each used channel is within 2 % of the time map's last key. Accepted laps then go
  through the C2 `lap_style_input` (R3 spacing check, 25 Hz, steer x 115) with the steering multiplied by the
  game's ASSUMED factor k_game (C3-R6, `steer_factors`).
The QC never looks at a label. Time-map unit: ms (C3_review E3, same as C2).
"""
from dataclasses import dataclass, field, replace
import numpy as np
from ..c3_config import LapQCConfig
from ..config import Config, LAP_NO_SAMPLES, LAP_TIME_CLOSURE, OK, StyleInputConfig
from .base import StyleInput
from .f1_game_map import F1GameMapConfig
from .f1_older_map import all_games_to_knobs
from .f1laps import CHANNELS, F1LapsAdapter, TIME_MAP_UNIT_S, TelemetryLap, lap_style_input

LAP_NONMONOTONE = 'lap_nonmonotone'         # C3-R4.1: time or distance not increasing over the whole lap
LAP_CHANNEL_SHORT = 'lap_channel_short'     # C3-R4.1: a used channel ends > 2 % before / after the time map


def monotone_prefix(d: np.ndarray, t: np.ndarray = None) -> int:
    """Number of leading samples over which `d` (and `t`, if given) strictly increase (>= 1 when non-empty)."""
    n = len(d)
    if n == 0:
        return 0
    bad = np.diff(d) <= 0
    if t is not None:
        bad |= np.diff(t) <= 0
    i = np.flatnonzero(bad)
    return int(i[0]) + 1 if len(i) else n


def channel_prefix(a: np.ndarray) -> int:
    """Leading samples of a channel ((n, 2) [distance, value] in sample-index order) before the first backward
    distance step; ties are allowed (C2 drops them later, QA M5)."""
    if not len(a):
        return 0
    i = np.flatnonzero(np.diff(a[:, 0]) < 0)
    return int(i[0]) + 1 if len(i) else len(a)


@dataclass
class LapQC:
    """C3-R4 outcome of one lap (no label is used)."""
    reason: str = OK                # OK or the rejection code for style
    time_monotone: bool = False     # time map strictly increasing in time and distance over the whole lap
    channels_monotone: bool = False # no backward distance step in throttle / brake / steer
    map_end_m: float = float('nan')         # last time-map key [m] (whole map)
    prefix_end_m: float = float('nan')      # last key of the monotone prefix of the time map [m]
    prefix_t_end_s: float = float('nan')    # time at prefix_end_m [s]
    closure_rel: float = float('nan')       # t_end / lap - 1 (whole map; NaN when not monotone)
    channel_end_rel: dict = field(default_factory=dict)     # {channel: last prefix sample / map_end - 1}
    channel_prefix_end_m: dict = field(default_factory=dict)
    max_abs_steer: float = float('nan')     # raw source steering, whole lap
    mean_abs_steer: float = float('nan')    # raw source steering, monotone prefix

    @property
    def ok(self) -> bool:
        return self.reason == OK


def lap_qc(lap: TelemetryLap, cfg: LapQCConfig = LapQCConfig(), channels=CHANNELS) -> LapQC:
    """C3-R4.1 checks of one lap (style acceptance); the prefix numbers are what R4.2 (segments) needs."""
    q = LapQC(reason=LAP_NO_SAMPLES)
    if any(c not in lap.channels or len(lap.channels[c]) < 4 for c in channels) or lap.time_map is None \
            or len(lap.time_map) < 2 or not lap.lap_time_s:
        return q
    tm = np.asarray(lap.time_map, float)
    d, t = tm[:, 0], tm[:, 1] * TIME_MAP_UNIT_S
    k = monotone_prefix(d, t)
    q.time_monotone = k == len(d)
    q.map_end_m = float(d.max())
    q.prefix_end_m, q.prefix_t_end_s = float(d[k - 1]), float(t[k - 1])
    q.closure_rel = float(t[-1] / lap.lap_time_s - 1) if q.time_monotone else float('nan')
    steer = lap.channels['steer']
    q.max_abs_steer = float(np.abs(steer[:, 1]).max())
    q.mean_abs_steer = float(np.abs(steer[:channel_prefix(steer), 1]).mean())
    mono = True
    for c in channels:
        a = lap.channels[c]
        j = channel_prefix(a)
        mono &= j == len(a)
        q.channel_prefix_end_m[c] = float(a[j - 1, 0])
        q.channel_end_rel[c] = float(a[j - 1, 0] / q.map_end_m - 1) if q.map_end_m > 0 else float('nan')
    q.channels_monotone = bool(mono)
    if not (q.time_monotone and q.channels_monotone):
        q.reason = LAP_NONMONOTONE
    elif abs(q.closure_rel) > cfg.max_time_closure_rel:
        q.reason = LAP_TIME_CLOSURE
    elif any(abs(v) > cfg.max_channel_end_rel for v in q.channel_end_rel.values()):
        q.reason = LAP_CHANNEL_SHORT
    else:
        q.reason = OK
    return q


def scaled_lap(lap: TelemetryLap, k: float) -> TelemetryLap:
    """A copy of `lap` with the steering samples multiplied by k (C3-R6); other channels shared."""
    if k == 1.:
        return lap
    ch = dict(lap.channels)
    s = np.array(ch['steer'], float, copy=True)
    s[:, 1] *= k
    ch['steer'] = s
    return replace(lap, channels=ch)


def fit_steer_factors(laps: dict, qcs: dict, layout_of_lap: dict, games, cfg: LapQCConfig = LapQCConfig()) -> dict:
    """C3-R6, ASSUMED: k_game = median over accepted laps of mean |steer| of the reference games (F1 25/26) divided by
    that of the game, both on the layouts the game shares with the reference games. Reference games get 1.
    `laps`: key -> TelemetryLap; `qcs`: key -> LapQC; `layout_of_lap`: key -> layout key.
    Returns {game: {'k', 'n_laps_game', 'n_laps_ref', 'shared_layouts', 'median_game', 'median_ref'}}."""
    ref = set(cfg.steer_reference_games)
    acc = [k for k, q in qcs.items() if q.ok]
    out = {}
    ref_layouts = {layout_of_lap[k] for k in acc if laps[k].game in ref}
    for g in games:
        if g in ref:
            out[g] = {'k': 1., 'reference': True}
            continue
        mine = [k for k in acc if laps[k].game == g]
        shared = sorted({layout_of_lap[k] for k in mine} & ref_layouts)
        vg = [qcs[k].mean_abs_steer for k in mine if layout_of_lap[k] in shared]
        vr = [qcs[k].mean_abs_steer for k in acc if laps[k].game in ref and layout_of_lap[k] in shared]
        if not vg or not vr:
            out[g] = {'k': 1., 'n_laps_game': len(vg), 'n_laps_ref': len(vr), 'shared_layouts': shared,
                      'note': 'no shared accepted laps: k = 1'}
            continue
        mg, mr = float(np.median(vg)), float(np.median(vr))
        out[g] = {'k': mr / mg, 'n_laps_game': len(vg), 'n_laps_ref': len(vr), 'shared_layouts': shared,
                  'median_game': mg, 'median_ref': mr, 'label': 'ASSUMED (C3-R6, 0b.4)'}
    return out


class F1AllGamesAdapter(F1LapsAdapter):
    """`SourceAdapter` of the five-game f1laps data (C3). `steer_factor`: {game: k} (C3-R6), default 1."""
    name = 'f1laps_all_games'

    def __init__(self, map_cfg: F1GameMapConfig = F1GameMapConfig(), cfg: Config = Config(),
                 qc: LapQCConfig = LapQCConfig(), steer_factor: dict = None):
        super().__init__(map_cfg, cfg)
        self.qc = qc
        self.steer_factor = dict(steer_factor or {})

    def to_knobs(self, table) -> np.ndarray:
        if 'game' not in table:
            raise ValueError("the C3 adapter needs the row's game ('game' column) for the decision-8 map")
        return all_games_to_knobs(table, table['game'], self.map_cfg, self.cfg.car)

    def style_inputs(self, lap: TelemetryLap, cfg: StyleInputConfig = None) -> StyleInput:
        cfg = self.cfg.style_input if cfg is None else cfg
        q = lap_qc(lap, self.qc)
        if not q.ok:
            empty = np.zeros(0)
            return StyleInput(empty, empty, empty, empty, empty, empty, empty, lap_time_s=float(lap.lap_time_s or np.nan),
                              reason=q.reason, t_end_s=float(q.prefix_t_end_s), lap_length_m=float(q.map_end_m))
        return lap_style_input(scaled_lap(lap, self.steer_factor.get(lap.game, 1.)), cfg)


__all__ = ['F1AllGamesAdapter', 'LAP_CHANNEL_SHORT', 'LAP_NONMONOTONE', 'LapQC', 'channel_prefix', 'fit_steer_factors',
           'lap_qc', 'monotone_prefix', 'scaled_lap']
