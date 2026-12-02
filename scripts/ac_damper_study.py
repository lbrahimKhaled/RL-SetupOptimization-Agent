"""Which two AC damper items replace the two LSD locks as knobs 13-14? (docs/specs/AC_CAR_knobs.md O2, Ibrahim 28 Nov: "pick the two dampers with the largest QSS / driven effect")

RESULT (docs/results/ac_dampers/): <= 0.004 s of lap time over the whole damper range, so Ibrahim revised O2 the same day: knobs 13-14 are the heave springs
(scripts/ac_heave_study.py) and the dampers are fixed replica values. This script is kept as the record of that study; the damper items it moves are applied
through `extra_overrides` (the knobs no longer own them), the default being the file value (DAMPER_ITEMS).

Candidates: every damper item of the AC `setup.ini` (4 per axle: bump, fast bump, rebound, fast rebound; plus the heave dampers HF / HR, 4 each) = 16
items, left = right. Each is moved from the AC default to its setup.ini MIN and to its MAX with all other knobs at the AC default (snapped), on the AC
car in the driving env (R4 aero, brake torque 7.8 kN m).

Two measurements:
  QSS     g-g-v on OCD + TUM forward/backward pass on the Catalunya safe line (rlsetup.ac.qss): lap time. Steady-state limits are insensitive to dampers
          (PROJECT_CONTEXT §6); this shows how insensitive.
  driven  the scripted DemoPolicy flying lap (2 timed laps, deterministic, target speed f x v_qss of the default setup), lap 2: lap time, and the
          thesis's F term (PROJECT_CONTEXT §4: "variation of the four tyre loads and front/rear ride heights"): the mean over the wheels of
          std(Fz) / mean(Fz) (`fz_cv`) and the std of the front and rear ride heights (`rh_std_mm`), plus pitch and roll std. Telemetry every decision (25 Hz).
          A noise floor is taken from the default with a 0.1 % change of one damper (bit-different run, same physics).
The ranking score of an item is its largest effect over both ends: max(|d fz_cv|) in units of the noise floor, and |d lap| in units of the noise floor.

Usage (one process, ~3 s per run):  PYTHONPATH=<ocd_first_lap-f1> .venv/bin/python scripts/ac_damper_study.py --f 0.8 --out docs/results/ac_dampers/study_f0.8.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocd_lap.track import Track                                                    # noqa: E402
from rlsetup.driving import qss_profile, setups                                    # noqa: E402
from rlsetup.driving.demo_driver import DemoPolicy                                 # noqa: E402
from rlsetup.driving.env import DrivingEnv                                         # noqa: E402
from rlsetup.ac.env import ac_env_config                                           # noqa: E402
from rlsetup.ac.knobs import DAMPER_ITEMS                                           # noqa: E402
from rlsetup.ac.translate import damper_keys                                       # noqa: E402

WHEELS = ('FL', 'FR', 'RL', 'RR')


HF_WINDOW = 13      # samples (0.52 s at 25 Hz): the moving average removed to leave the transient part


def highpass(a):
    """a minus its centred moving average (HF_WINDOW samples, edges by reflection), column by column."""
    k = np.ones(HF_WINDOW) / HF_WINDOW
    pad = HF_WINDOW // 2
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        x = np.pad(a[:, j], pad, mode='reflect')
        out[:, j] = a[:, j] - np.convolve(x, k, mode='valid')
    return out


def flying_lap(env, f, extra, setup=None):
    """Deterministic 2-lap flying run at fraction f; returns metrics of lap 2. `setup`: an ACSetup for this run (None = the env's default); the target
    speed is f x the env's QSS profile either way."""
    env.backend.extra_overrides = dict(extra)
    _, _ = env.reset(options={'evaluation': True} if setup is None else {'evaluation': True, 'setup': setup})
    pol = DemoPolicy(env, f)
    pol.reset()
    rows, max_e = [], 0.
    while True:
        _, _, term, trunc, info = env.step(pol())
        laps = info.get('laps', [])
        max_e = max(max_e, abs(info.get('e_ref', 0.)))
        if len(laps) == 1:
            t = env.backend.get_telemetry()
            rows.append([t[f'Fz_{w}_N'] for w in WHEELS] + [t['ride_height_front_m'], t['ride_height_rear_m'], t['pitch_rad'], t['roll_rad']])
        if term or trunc:
            break
    laps = [l['lap_time_s'] for l in info.get('laps', [])]
    out = {'termination': info['termination'], 'laps_s': laps, 'max_e_m': max_e, 'clean': info['termination'] == 'lap_complete' and len(laps) >= 2}
    if rows and out['clean']:
        a = np.array(rows)
        fz = a[:, :4]
        hf = highpass(a)
        out.update(lap2_s=laps[1], fz_cv=float(np.mean(fz.std(0) / fz.mean(0))), rh_std_mm=float(1e3 * (a[:, 4].std() + a[:, 5].std()) / 2),
                   pitch_std_deg=float(np.degrees(a[:, 6].std())), roll_std_deg=float(np.degrees(a[:, 7].std())), n=len(a),
                   # dynamic ride heights over lap 2 [mm] (the ground-contact gate looks at the 90 m/s hold; here the lap)
                   rh_front_min_mm=float(1e3 * a[:, 4].min()), rh_rear_min_mm=float(1e3 * a[:, 5].min()),
                   rh_front_mean_mm=float(1e3 * a[:, 4].mean()), rh_rear_mean_mm=float(1e3 * a[:, 5].mean()),
                   # transient part (above ~2 Hz): what dampers act on
                   fz_hf_cv=float(np.mean(hf[:, :4].std(0) / fz.mean(0))), rh_hf_std_mm=float(1e3 * (hf[:, 4].std() + hf[:, 5].std()) / 2),
                   pitch_hf_std_deg=float(np.degrees(hf[:, 6].std())), roll_hf_std_deg=float(np.degrees(hf[:, 7].std())))
    return out


def qss_lap_s(setup, track, extra):
    """QSS lap [s] (Catalunya safe line) of the AC default with extra OCD keys on top (g-g-v measured with them)."""
    from ocd_lap import qss_lap
    from rlsetup.ac import qss
    from rlsetup.ac.car import spec, active_config, QSS_SPEEDS
    from rlsetup.ac.translate import merged_overrides, shim_setup
    cfg = active_config()
    merged, _ = merged_overrides(setup, None, cfg)
    ggv = qss_lap.measure_ggv(shim_setup(setup), QSS_SPEEDS, overrides={**merged, **extra}, car=spec(), brake_torque_Nm=cfg.brake_torque_total_Nm)
    return qss.lap_time(setup, track, ggv_data=ggv)['lap_time_s']


METRICS = ('fz_hf_cv', 'rh_hf_std_mm', 'pitch_hf_std_deg', 'roll_hf_std_deg')


def analyse(res):
    """Per item: relative spread (min vs max end) of the four transient metrics (fraction of the default's value), the lap-time change (largest |lap2 - default|),
    the QSS change, and the cosine similarity of its signed effect vector with the first-ranked item's. Items sorted by the largest relative spread."""
    d = res['default']
    rows = {}
    for name, it in res['items'].items():
        lo, hi = it['runs']['min'], it['runs']['max']
        if 'lap2_s' not in lo or 'lap2_s' not in hi:
            rows[name] = {'clean': False}
            continue
        vec = [(lo[k] - hi[k]) / d[k] for k in METRICS]
        rows[name] = {'clean': True, 'spread': dict(zip(METRICS, [abs(v) for v in vec])), 'vec': vec,
                      'lap_s_max_abs': max(abs(lo['lap2_s'] - d['lap2_s']), abs(hi['lap2_s'] - d['lap2_s'])), 'score': max(abs(v) for v in vec),
                      'qss_s_max_abs': max(abs(it['qss'][e] - res['qss_default_s']) for e in ('min', 'max')) if 'qss' in it else None}
    order = [n for n in sorted((n for n in rows if rows[n]['clean']), key=lambda n: -rows[n]['score'])]
    top = np.array(rows[order[0]]['vec'])
    for n in order:
        v = np.array(rows[n]['vec'])
        rows[n]['cosine_with_top'] = float(v @ top / (np.linalg.norm(v) * np.linalg.norm(top) + 1e-300))
    nf = res['noise_floor']
    res['noise_floor_rel'] = {k: max(abs(n[k] - d[k]) / d[k] for n in nf) for k in METRICS}
    res['ranking'] = [{'item': n, **rows[n]} for n in order]
    return res


def print_ranking(res):
    print(f"noise floor (0.1 % change of one damper), relative: " + ', '.join(f'{k} {100 * v:.3f} %' for k, v in res['noise_floor_rel'].items()))
    print(f"{'item':36s} {'fz_hf':>7s} {'rh_hf':>7s} {'pitch':>7s} {'roll':>7s} {'lap s':>7s} {'qss s':>7s} {'cos':>5s}")
    for r in res['ranking']:
        sp = r['spread']
        print(f"{r['item']:36s} " + ' '.join(f'{100 * sp[k]:6.2f}%' for k in METRICS) + f" {r['lap_s_max_abs']:7.3f} {r['qss_s_max_abs'] if r['qss_s_max_abs'] is not None else float('nan'):7.3f} {r['cosine_with_top']:5.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--f', type=float, default=0.8, help='target speed fraction of v_qss')
    ap.add_argument('--track', default='Catalunya')
    ap.add_argument('--out', default=None)
    ap.add_argument('--items', default=None, help='comma list of damper item names (default: all 16)')
    ap.add_argument('--no-qss', action='store_true', help='skip the QSS lap of each run')
    a = ap.parse_args(argv)
    cfg = ac_env_config(a.track)
    track = Track(a.track)
    prof, _ = qss_profile.compute(track, setups.get(cfg.setup), car=cfg.car, brake_torque_Nm=cfg.max_brake_torque_Nm)
    env = DrivingEnv(cfg, track=track, qss=prof)
    names = a.items.split(',') if a.items else list(DAMPER_ITEMS)
    res = {'f': a.f, 'track': a.track, 'brake_torque_Nm': cfg.max_brake_torque_Nm, 'qss_default_s': prof.lap_time_s, 'items': {}}
    t0 = time.time()
    base = flying_lap(env, a.f, {})
    res['default'] = base
    print(f'default: {base}', flush=True)
    # noise floor: 0.1 % change of one damper (the physics does not change measurably, the run is bit-different)
    nf = []
    for sgn in (+1, -1):
        name = 'damp_bump_front_Nspm'
        nf.append(flying_lap(env, a.f, damper_keys(name, DAMPER_ITEMS[name][4] * (1 + sgn * 1e-3))))
    res['noise_floor'] = nf
    for name in names:
        item, lo, hi, step, default = DAMPER_ITEMS[name]
        res['items'][name] = {'item': item, 'min': lo, 'max': hi, 'default': default, 'runs': {}}
        for end, v in (('min', lo), ('max', hi)):
            r = flying_lap(env, a.f, damper_keys(name, v))
            res['items'][name]['runs'][end] = r
            if not a.no_qss:
                res['items'][name].setdefault('qss', {})[end] = qss_lap_s(setups.get(cfg.setup), track, damper_keys(name, v))
            print(f'{name:36s} {end:3s} {v:6.0f}: ' + ('lap2 %.3f fz_hf_cv %.5f rh_hf %.4f mm pitch_hf %.5f roll_hf %.5f' % (r['lap2_s'], r['fz_hf_cv'], r['rh_hf_std_mm'], r['pitch_hf_std_deg'], r['roll_hf_std_deg']) if 'lap2_s' in r else str(r)), f'  [{time.time() - t0:.0f} s]', flush=True)
    analyse(res)
    print_ranking(res)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
