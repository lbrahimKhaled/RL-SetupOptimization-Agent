"""The longest straight of the loaded track, from the live AC track data (get_track_info: left/right lane borders, N x 2 in (AC z, AC x)).

Stations are metres along the centre line (driving.Geometry, reference='centerline'). A straight is a run of the closed track where the
curvature, smoothed over `smooth_m`, stays below `kappa_max`; it may wrap over the start line.
"""
from dataclasses import dataclass, asdict
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Straight:
    start_m: float       # station of the first point [m]
    length_m: float
    kappa_max: float     # largest smoothed |curvature| inside [1/m]
    width_min_m: float   # narrowest border distance inside

    def station(self, d):
        """Station [m] at distance `d` into the straight."""
        return self.start_m + d

    def to_dict(self):
        return asdict(self)


def load_track_json(path):
    """The get_track_info dict from a file: a bare dict, or an `inspect --include-track` report (queries -> get_track_info -> data)."""
    d = json.loads(Path(path).read_text())
    if 'queries' in d:
        q = d['queries'].get('get_track_info') or {}
        if not q.get('ok') or not q.get('data'):
            raise ValueError(f'{path}: report has no get_track_info data (run `python -m rlsetup.assetto inspect --include-track`)')
        d = q['data']
    for key in ('left_lane', 'right_lane'):
        if key not in d:
            raise ValueError(f'{path}: track data has no {key}')
    return d


def make_geometry(track):
    """driving.Geometry of the centre line (midpoint of the borders); raises ValueError on mislabelled borders."""
    from ..driving import Geometry
    return Geometry(track, reference='centerline')


def curvature(geometry, ds=2., smooth_m=30.):
    """(stations [m], smoothed signed curvature [1/m]) on a uniform grid of about `ds` metres along the closed centre line."""
    n = int(geometry.length // ds)
    step = geometry.length / n
    st = np.arange(n) * step
    pts, _, _ = geometry.at(st)
    d = np.roll(pts, -1, axis=0) - pts
    h = np.arctan2(d[:, 1], d[:, 0])
    dh = (np.roll(h, -1) - h + np.pi) % (2 * np.pi) - np.pi          # wrapped heading change: exact on the closed loop
    k = dh / step
    w = max(int(round(smooth_m / step)) | 1, 1)
    pad = np.r_[k[-w:], k, k[:w]]
    return st, np.convolve(pad, np.ones(w) / w, mode='same')[w:-w]


def find_straights(geometry, *, kappa_max=5e-4, smooth_m=30., min_length_m=600., ds=2., top=3):
    """The `top` longest straights of at least `min_length_m` (list of Straight, longest first; empty if none)."""
    st, ks = curvature(geometry, ds, smooth_m)
    n = len(st)
    step = geometry.length / n
    ok = np.abs(ks) <= kappa_max
    if ok.all():
        return [Straight(0., geometry.length, float(np.abs(ks).max()), float(_width(geometry, st).min()))]
    if not ok.any():
        return []
    off = int(np.flatnonzero(~ok)[0])                                  # rotate so that index 0 is not inside a run
    rolled = np.roll(ok, -off)
    runs, i = [], 0
    while i < n:
        if rolled[i]:
            j = i
            while j < n and rolled[j]:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    out = []
    for a, length in sorted(runs, key=lambda r: -r[1]):
        if length * step < min_length_m:
            break
        idx = (np.arange(a, a + length) + off) % n
        out.append(Straight(float(st[idx[0]]), float(length * step), float(np.abs(ks[idx]).max()), float(_width(geometry, st[idx]).min())))
        if len(out) >= top:
            break
    return out


def _width(geometry, stations):
    _, left, right = geometry.at(stations)
    return np.linalg.norm(left - right, axis=1)
