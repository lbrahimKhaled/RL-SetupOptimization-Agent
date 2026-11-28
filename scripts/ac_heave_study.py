"""What do the two heave-spring knobs (13-14, SPRING_RATE_HF / SPRING_RATE_HR) do on the AC SF70H? (docs/specs/AC_CAR_knobs.md, O2 revised 28 Nov)

Each knob is set to its setup.ini MIN, the AC default (120 N/mm) and MAX with every other knob at the AC default; plus both knobs at MIN and both at MAX.
For every setup:
  gate     ground-contact gate of the knob package (rlsetup.ac.car.ground_contact: dynamic front / rear ride height after a 4 s hold at 90 m/s) and pass / fail
  QSS      lap time of the Catalunya safe line (rlsetup.ac.qss.lap_time: g-g-v on OCD with the setup, TUM forward / backward pass), brake torque 7.8 kN m
  driven   the scripted DemoPolicy flying lap at fraction f of the DEFAULT setup's QSS speed profile (2 timed laps, deterministic): lap 2 time, the
           thesis F-term metrics (scripts/ac_damper_study.flying_lap: tyre-load CV, ride-height / pitch / roll variation, and the transient part above ~2 Hz)
           and the min / mean dynamic ride heights of the lap.
The driven runs use gate='record' (a setup the gate refuses is still driven and flagged); the gate result is reported either way.
f = 0.9 does not complete 2 laps even for the default setup (the scripted driver leaves the track, 1.1 m), so 0.8 and 0.7 are the usable fractions.

Usage (one process, ~2 min):  PYTHONPATH=<ocd_first_lap-f1> .venv/bin/python scripts/ac_heave_study.py --f 0.8 --out docs/results/ac_heave/study_f0.8.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocd_lap.track import Track                                                    # noqa: E402
from rlsetup import ac                                                             # noqa: E402
from rlsetup.ac import car as accar_mod, qss                                       # noqa: E402
from rlsetup.ac.data import AcCarConfig                                            # noqa: E402
from rlsetup.ac.env import ac_env_config                                           # noqa: E402
from rlsetup.ac.knobs import ACSetup, KNOB                                         # noqa: E402
from rlsetup.driving import qss_profile, setups                                    # noqa: E402
from rlsetup.driving.env import DrivingEnv                                         # noqa: E402
from ac_damper_study import flying_lap                                             # noqa: E402

FRONT, REAR = KNOB['heave_spring_front_kNpm'], KNOB['heave_spring_rear_kNpm']


def cases():
    """[(label, ACSetup)]: default; each knob at MIN and MAX; both at MIN; both at MAX."""
    d = ACSetup()
    return [('default', d),
            ('front MIN', d.replace(heave_spring_front_kNpm=FRONT.low)), ('front MAX', d.replace(heave_spring_front_kNpm=FRONT.high)),
            ('rear MIN', d.replace(heave_spring_rear_kNpm=REAR.low)), ('rear MAX', d.replace(heave_spring_rear_kNpm=REAR.high)),
            ('both MIN', d.replace(heave_spring_front_kNpm=FRONT.low, heave_spring_rear_kNpm=REAR.low)),
            ('both MAX', d.replace(heave_spring_front_kNpm=FRONT.high, heave_spring_rear_kNpm=REAR.high))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--f', type=float, default=0.8, help='target speed fraction of v_qss (default setup)')
    ap.add_argument('--track', default='Catalunya')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    cfg = AcCarConfig(gate='record')
    ac.register(cfg, strict=True)
    ecfg = ac_env_config(a.track, cfg=cfg)
    track = Track(a.track)
    prof, _ = qss_profile.compute(track, setups.get(ecfg.setup), car=ecfg.car, brake_torque_Nm=ecfg.max_brake_torque_Nm)
    env = DrivingEnv(ecfg, track=track, qss=prof)
    res = {'f': a.f, 'track': a.track, 'brake_torque_Nm': ecfg.max_brake_torque_Nm, 'qss_default_profile_s': prof.lap_time_s, 'gate_speed_mps': cfg.gate_speed_mps, 'runs': {}}
    t0 = time.time()
    for label, s in cases():
        g = accar_mod.ground_contact(s, cfg)
        q = qss.lap_time(s, track)['lap_time_s']
        r = flying_lap(env, a.f, {}, setup=s)
        res['runs'][label] = {'setup': {'heave_front_kNpm': s.heave_spring_front_kNpm, 'heave_rear_kNpm': s.heave_spring_rear_kNpm}, 'gate': g, 'qss_s': q, 'driven': r}
        print(f"{label:10s} HF {s.heave_spring_front_kNpm:5.0f} HR {s.heave_spring_rear_kNpm:5.0f}  gate {'PASS' if g['ok'] else 'FAIL'} (front {1e3 * g['front_m']:+.2f} mm, rear {1e3 * g['rear_m']:+.2f} mm)  "
              f"QSS {q:.3f} s  driven " + (f"lap2 {r['lap2_s']:.3f} s  fz_cv {r['fz_cv']:.4f}  rh_std {r['rh_std_mm']:.3f} mm  rh_min f/r {r['rh_front_min_mm']:.2f}/{r['rh_rear_min_mm']:.2f} mm  "
                                          f"pitch_std {r['pitch_std_deg']:.4f}  roll_std {r['roll_std_deg']:.4f}" if 'lap2_s' in r else str(r)) + f'  [{time.time() - t0:.0f} s]', flush=True)
    d = res['runs']['default']
    print('\nchange vs default (QSS s / driven lap 2 s):')
    for label, r in res['runs'].items():
        if label != 'default':
            nan = float('nan')           # a run that does not finish 2 laps (f too high for the scripted driver: off_track at f 0.9 already for the default) has no lap 2
            print(f"  {label:10s} QSS {r['qss_s'] - d['qss_s']:+.3f}   driven {r['driven'].get('lap2_s', nan) - d['driven'].get('lap2_s', nan):+.3f}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
