"""C3-R8 / spec 1.5: per-lap segment table (targets) and per-(gate group, layout) segment context (inputs).

Targets per lap (n segments of equal normalised lap distance, boundaries b_j = j L / n with L = the lap's last
time-map key [m]):
- segment time t_j [s] = t(b_{j+1}) - t(b_j), t(d) linear in the time map with (0 m, 0 s) prepended (unit ms, E3);
  sum_j t_j = t_end (the time at the last key), which the C3-R4 closure check holds within 1 % of the lap time;
- responses (C3-R8.3): mean / min / max speed [km/h], mean throttle, mean brake [0..1], mean |steer| (source units
  x k_game, C3-R6); sample means over the channel samples inside the segment (channel monotone prefix only).
Masks (C3-R4.2): a lap whose time map is monotone needs closure <= 1 %, else no segment target; a non-monotone lap
keeps the segments inside its monotone prefix when the prefix covers >= 90 % of L, else none; a segment that
overlaps a time-map interval longer than 50 m is masked; a response with fewer than `min_samples` samples in the
segment, or whose channel ends before the segment's midpoint, is masked. Nothing here reads a label.

Context per (gate group, layout) (C3-R8.5): needs the accepted, aligned geometry of the gate (full bar); position
sin / cos of the segment centre, mean |kappa|, max |kappa|, signed mean kappa [1/m] (+ = left turn, style-rl) of the
centre line over the segment, distance [m of game lap] from the segment centre to the next / previous corner apex
(style-rl `find_corners`). The context is never derived from the lap's own telemetry (the gate alignment is fitted
on the pooled laps of that group and layout, as the style geometry numbers).
"""
from dataclasses import dataclass
import numpy as np
from .c3_config import LapQCConfig, SegmentConfig
from .sources.f1_all import channel_prefix, monotone_prefix
from .sources.f1laps import TIME_MAP_UNIT_S

NO_TIME_MAP = 'no_time_map'
SEG_CLOSURE = 'closure'
SEG_PREFIX_SHORT = 'prefix_short'


@dataclass
class LapSegments:
    """One lap's segment targets (n = number of segments)."""
    reason: str                     # 'ok' or why the lap has no segment time targets
    L_m: float                      # lap distance used for the boundaries [m]
    time_s: np.ndarray              # (n,) segment time [s], NaN where masked
    resp: np.ndarray                # (n, R) responses in `SegmentConfig.response_targets` order, NaN where masked
    prefix_cover: float             # monotone-prefix end / L
    n_gap_masked: int               # segments masked for a time-map gap > max_time_gap_m


def lap_segments(lap, n: int, scfg: SegmentConfig = SegmentConfig(), qcfg: LapQCConfig = LapQCConfig(),
                 k_steer: float = 1.) -> LapSegments:
    R = len(scfg.response_targets)
    empty = LapSegments(NO_TIME_MAP, float('nan'), np.full(n, np.nan), np.full((n, R), np.nan), float('nan'), 0)
    if lap.time_map is None or len(lap.time_map) < 2 or not lap.lap_time_s:
        return empty
    tm = np.asarray(lap.time_map, float)
    d, t = tm[:, 0], tm[:, 1] * TIME_MAP_UNIT_S
    if d[0] > 0:
        d, t = np.r_[0., d], np.r_[0., t]
    k = monotone_prefix(d, t)
    L = float(d.max())
    cover = float(d[k - 1] / L) if L > 0 else 0.
    out = LapSegments('ok', L, np.full(n, np.nan), np.full((n, R), np.nan), cover, 0)
    if k == len(d):
        if abs(t[-1] / lap.lap_time_s - 1) > qcfg.max_time_closure_rel:
            out.reason = SEG_CLOSURE
            return out
    elif cover < qcfg.prefix_min_cover:
        out.reason = SEG_PREFIX_SHORT
        return out
    dp, tp = d[:k], t[:k]
    b = np.linspace(0., L, n + 1)
    ok = b[1:] <= dp[-1] + 1e-9
    tb = np.interp(b, dp, tp)
    seg_t = np.diff(tb)
    big = np.flatnonzero(np.diff(dp) > qcfg.max_time_gap_m)
    gap_mask = np.zeros(n, bool)
    for i in big:
        gap_mask |= (b[:-1] < dp[i + 1]) & (b[1:] > dp[i])
    out.n_gap_masked = int((gap_mask & ok).sum())
    ok &= ~gap_mask
    out.time_s = np.where(ok, seg_t, np.nan)
    mid = (b[:-1] + b[1:]) / 2
    chans = {'speed': ('speed', 1.), 'throttle': ('throttle', 1.), 'brake': ('brake', 1.), 'steer': ('steer', k_steer)}
    stats = {}
    for name, (c, scale) in chans.items():
        if c not in lap.channels or not len(lap.channels[c]):
            continue
        a = lap.channels[c][:channel_prefix(lap.channels[c])]
        x = a[:, 1] * scale
        if name == 'steer':
            x = np.abs(x)
        j = np.searchsorted(b, a[:, 0], side='right') - 1
        inside = (j >= 0) & (j < n)
        j, x = j[inside], x[inside]
        cnt = np.bincount(j, minlength=n)
        valid = (cnt >= scfg.min_samples) & (mid <= a[-1, 0])
        s = np.bincount(j, x, minlength=n)
        mn, mx = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(mn, j, x)
        np.maximum.at(mx, j, x)
        with np.errstate(invalid='ignore', divide='ignore'):
            stats[name] = (np.where(valid, s / np.maximum(cnt, 1), np.nan), np.where(valid, mn, np.nan),
                           np.where(valid, mx, np.nan))
    nan = np.full(n, np.nan)
    pick = {'speed_mean': stats.get('speed', (nan,) * 3)[0], 'speed_min': stats.get('speed', (nan,) * 3)[1],
            'speed_max': stats.get('speed', (nan,) * 3)[2], 'throttle_mean': stats.get('throttle', (nan,) * 3)[0],
            'brake_mean': stats.get('brake', (nan,) * 3)[0], 'steer_abs_mean': stats.get('steer', (nan,) * 3)[0]}
    out.resp = np.column_stack([pick[r] for r in scfg.response_targets])
    return out


def segment_context(tg, n: int, n_sub: int = 20) -> np.ndarray:
    """(n, 7) context of `SegmentConfig.context_features` for a gate result with a chosen geometry; NaN (n, 7) when
    the (group, layout) has no accepted geometry."""
    if tg is None or tg.chosen is None:
        return np.full((n, 7), np.nan)
    geom, res = tg.chosen
    track = geom.track
    Lg, L_game = track.length_m, res.L_game
    u = (np.arange(n)[:, None] + (np.arange(n_sub)[None, :] + .5) / n_sub) / n           # normalised lap distance
    prog = res.progress(u * L_game)
    kap = np.interp(prog, track.s, track.kappa, period=Lg)
    centre = res.progress((np.arange(n) + .5) / n * L_game)
    apex = np.array([c.s_apex for c in geom.corners], float)
    if len(apex):
        nxt = ((apex[None, :] - centre[:, None]) % Lg).min(axis=1) / res.scale
        prv = ((centre[:, None] - apex[None, :]) % Lg).min(axis=1) / res.scale
    else:
        nxt = prv = np.full(n, Lg / res.scale)
    ang = 2 * np.pi * (np.arange(n) + .5) / n
    return np.column_stack([np.sin(ang), np.cos(ang), np.abs(kap).mean(1), np.abs(kap).max(1), kap.mean(1), nxt, prv])


__all__ = ['LapSegments', 'NO_TIME_MAP', 'SEG_CLOSURE', 'SEG_PREFIX_SHORT', 'lap_segments', 'segment_context']
