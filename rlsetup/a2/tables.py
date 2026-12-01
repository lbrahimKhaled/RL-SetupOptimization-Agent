"""Per-setup QSS profile and corner table (decision 0.3, decision 0.7 / review A6).

QSS profile: `qss_profile.compute(track, setup, car, ers, brake_torque_Nm)` - the same builder R5's profile came
from (`qss_profile.for_env` recomputes it in memory for the named setup), here with the job's setup.

Corner table: the R5 table's unit list (names, apexes_m, start_m, exit_m) is kept; the speed fields are rebuilt from
the setup: grid `v` (QSS speed on xi_ref mapped to Track.path), `v_apex`, `v_qss_exit`, `lap_time_s` (line QSS lap).
`corners.line_speed_profile` takes the setup from `env_cfg.setup` (a name), so the same call is made here with
the Setup object (`qss_lap.lap_time(setup, track, ggv_data=(ggv, traction, None), car, ers, drs=False, path=xi_ref)`).
For the R5 setup the result equals `corners.build` exactly (tests). Also recorded: the number of units a free
rebuild would detect (`corners.detect_units`) and max |v - v_R5| on both grids.

Cache: <cache_dir>/qss_<digest>.npz and table_<digest>.json (digest = setup_map.setup_digest + track/ref/car), never
in data/ (A6). Writes are atomic (tmp + rename); a job always uses the value loaded back from the file, so a fresh
build and a cache hit give the same bits.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from ocd_lap import qss_lap
from ..driving import qss_profile, corners
from ..driving.corners import CornerTable
from .setup_map import setup_digest
from ..runs import replace_file


def _key(track, ref, env_cfg, setup):
    d = {'setup': setup_digest(setup), 'track': track.name, 'reference': ref.digest, 'car': env_cfg.car,
         'ers': bool(env_cfg.ers), 'brake_Nm': float(env_cfg.max_brake_torque_Nm),
         'detection': {k: getattr(env_cfg.corner_bonus, k) for k in corners.DETECTION_FIELDS}}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:20]


def compute_qss(track, setup, env_cfg):
    return qss_profile.compute(track, setup, car=env_cfg.car, ers=env_cfg.ers,
                               brake_torque_Nm=env_cfg.max_brake_torque_Nm)[0]


def line_speed_profile(track, ref, qss, env_cfg, setup):
    """corners.line_speed_profile with the Setup object instead of env_cfg.setup's name."""
    ggv_data = (np.asarray(qss.meta['ggv'], dtype=float), np.asarray(qss.meta['traction'], dtype=float), None)
    r = qss_lap.lap_time(setup, track, ggv_data=ggv_data, car=env_cfg.car, ers=env_cfg.ers, drs=False,
                         path=np.asarray(ref.path, dtype=float))
    return np.asarray(r['v_profile'], dtype=float), float(r['lap_time_s'])


def table_frozen(track, ref, qss, env_cfg, setup, r5_table):
    """(CornerTable with R5's units and this setup's speeds, info dict)."""
    cb = env_cfg.corner_bonus
    v_line, lap = line_speed_profile(track, ref, qss, env_cfg, setup)
    grid, v = corners.map_to_track(track, ref.path, v_line, cb.grid_m)
    if not np.array_equal(grid, r5_table.s):
        # Track.length can differ in the last bits between machines (Mac clang vs Windows MinGW build of OCD), so a
        # shipped R5 table's grid is accepted when it has the same stations within 1 mm; the R5 grid is then used.
        if grid.shape != r5_table.s.shape or not np.allclose(grid, r5_table.s, rtol=0., atol=1e-3):
            d = float(np.max(np.abs(grid - r5_table.s))) if grid.shape == r5_table.s.shape else None
            raise ValueError(f'grid differs from the R5 table (n {len(grid)} vs {len(r5_table.s)}, max |ds| {d} m)')
        v = np.interp(r5_table.s, grid, v, period=float(track.length))
        grid = np.asarray(r5_table.s, dtype=float)
    t = CornerTable(float(track.length), grid, v, [], lap, {})
    for u in r5_table.units:
        t.units.append({'name': u['name'], 'apexes_m': list(u['apexes_m']),
                        'v_apex': [float(t.speed(a)) for a in u['apexes_m']], 'start_m': u['start_m'],
                        'exit_m': u['exit_m'], 'v_qss_exit': float(t.speed(u['exit_m']))})
    corners.check_windows(t)
    free, _ = corners.detect_units(v, t.step, cb)
    t.meta = {'key': None, 'frozen_topology_from': r5_table.meta.get('key'), 'line_lap_time_s': lap,
              'reference': ref.name, 'setup_digest': setup_digest(setup)}
    info = {'line_qss_lap_s': lap, 'n_units_free_rebuild': len(free), 'n_units': len(t.units),
            'max_abs_dv_line_grid_mps': float(np.max(np.abs(v - r5_table.v)))}
    return t, info


def _atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    write(tmp)
    replace_file(tmp, path)          # os.replace on POSIX; on Windows retried while another job process has `path` open


def _save_table(t, path):
    d = {'length': t.length, 's': t.s.tolist(), 'v': t.v.tolist(), 'units': t.units, 'lap_time_s': t.lap_time_s,
         'meta': t.meta}
    _atomic(path, lambda p: Path(p).write_text(json.dumps(d)))


def _load_table(path):
    d = json.loads(Path(path).read_text())
    return CornerTable(float(d['length']), np.asarray(d['s'], float), np.asarray(d['v'], float), d['units'],
                       float(d['lap_time_s']), d['meta'])


def _save_qss(q, path):
    def w(p):
        with open(p, 'wb') as fh:      # np.savez on a file object: no '.npz' suffix added to the tmp name
            np.savez(fh, s=q.s, v=q.v, lap_time_s=q.lap_time_s, meta=json.dumps(q.meta))
    _atomic(path, w)


def r5_tables(track, ref, env_cfg, r5_setup, cache_dir):
    """(R5 QSS profile, R5 corner table = corners.build on it), cached under cache_dir (not data/)."""
    k = _key(track, ref, env_cfg, r5_setup)
    qp, tp = Path(cache_dir) / f'qss_{k}.npz', Path(cache_dir) / f'r5table_{k}.json'
    if not qp.exists():
        _save_qss(compute_qss(track, r5_setup, env_cfg), qp)
    q = qss_profile.load(qp)
    if not tp.exists():
        _save_table(corners.build(track, ref, q, env_cfg, env_cfg.corner_bonus), tp)
    return q, _load_table(tp)


def setup_tables(track, ref, env_cfg, setup, r5_table, cache_dir):
    """(QSS profile, frozen-topology table, info) for `setup`, cached under cache_dir."""
    k = _key(track, ref, env_cfg, setup)
    qp, tp, ip = (Path(cache_dir) / f'{x}_{k}.{e}' for x, e in (('qss', 'npz'), ('table', 'json'), ('tinfo', 'json')))
    if not qp.exists():
        _save_qss(compute_qss(track, setup, env_cfg), qp)
    q = qss_profile.load(qp)
    if not (tp.exists() and ip.exists()):
        t, info = table_frozen(track, ref, q, env_cfg, setup, r5_table)
        _save_table(t, tp)
        _atomic(ip, lambda p: Path(p).write_text(json.dumps(info)))
    info = json.loads(ip.read_text())
    info['qss_lap_s'] = float(q.lap_time_s)
    info['cache_key'] = k
    return q, _load_table(tp), info
