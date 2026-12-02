"""Build data/ac/replica_f1modell_v2.json: Jad's replica of the AC SF70H with the corrected aero curves, the R4 aero rule and the toe keys.

    .venv/bin/python scripts/ac_build_replica_v2.py [--out PATH] [--folder F1MODELL_DIR]

Calls Jad's functions only (`accar.to_ocd.build_replica` on the F1MODELL folder, pinned commit b51f7b4); nothing in ocd_first_lap or accar is edited.
Steps (docs/specs/AC_CAR_knobs.md §3 item 10):
  1. build_replica(AcCar(F1MODELL))              the 217 OCD keys of runs/ac_car_check/replica_f1modell.json
  2. add `ac_knobs`                              the car constants the translator needs, read from the same files
  3. ac_overrides(ACSetup()) through rlsetup.ac  regenerate the 21 aero keys with R4, add the 4 toe keys, set the default owned keys
     (the heave spring keys and the packer gaps are owned by the knobs: 2 x SPRING_RATE_H? of the default, which equals Jad's value; the dampers are not
     knobs and keep Jad's file values)
The output is written with sorted keys and its sha256 printed; running it twice gives byte-identical files.
Needs the ocd_lap with the AC CarSpec fields (PYTHONPATH=.../ocd_first_lap-f1) only for CarGeometry; no simulation runs.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np                                                       # noqa: E402

from rlsetup.ac import sources                                           # noqa: E402
from rlsetup.ac.data import AcCarConfig, REPLICA_V2_PATH, P             # noqa: E402


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def ac_knobs_section(car, ident, folder):
    """Car constants of the translator, read from the AC files with accar's own parser."""
    from accar.ini import num, vec
    susp = car.ini['suspensions']

    def steering_arm(axle):
        s = susp[axle]
        top, bottom, steer = vec(s['WBTYRE_TOP']), vec(s['WBTYRE_BOTTOM']), vec(s['WBTYRE_STEER'])
        return abs(steer[2] - 0.5 * (top[2] + bottom[2]))

    return {
        'schema': 1,
        'cg_location': num(susp['BASIC']['CG_LOCATION']),                       # share of the weight on the front axle (packer-gap expression)
        'hub_mass_kg': {'front': num(susp['FRONT']['HUB_MASS']), 'rear': num(susp['REAR']['HUB_MASS'])},
        'packer_range_m': {'front': num(susp['FRONT']['PACKER_RANGE']), 'rear': num(susp['REAR']['PACKER_RANGE'])},
        # |WBTYRE_STEER.z - mid(WBTYRE_TOP.z, WBTYRE_BOTTOM.z)|: the spec's simple arm formula atan(1e-5 / arm) = 0.0070 / 0.0049 deg per toe unit. Kept for the record;
        # the translator uses AcCarConfig.toe_deg_per_unit_* (kingpin-axis value 0.0067 / 0.0042, docs/research/AC_setup_units.md §2.5)
        'toe_arm_m': {'front': steering_arm('FRONT'), 'rear': steering_arm('REAR')},
        # measured static ride heights in the game (probe car_probe_20261129_194239, rake 17.8 mm), docs/research/AC_aero_balance.md; was 0.045 / 0.090 (accar default)
        'ride_height_ref_m': {'front': 0.0592, 'rear': 0.0770},
        'rod_ref_u': {'front': round(num(susp['FRONT']['ROD_LENGTH']) * 1e4, 6), 'rear': round(num(susp['REAR']['ROD_LENGTH']) * 1e4, 6)},  # file ROD_LENGTH in 0.1 mm
        'provenance': {'accar': ident, 'f1modell_dir': str(folder), 'f1modell_sha256': sources.f1modell_sha256(folder),
                       'builder': 'scripts/ac_build_replica_v2.py', 'config': AcCarConfig().to_dict()},
    }


def build(folder=None):
    ident = sources.ensure_accar()
    folder = Path(folder) if folder else sources.f1modell_dir()
    from accar.ac_files import AcCar
    from accar.to_ocd import build_replica
    car = AcCar(str(folder))
    if car.scrambled:
        raise SystemExit(f'{folder}: file names do not match contents (scrambled); use the correctly named F1MODELL folder')
    rep = jsonable(build_replica(car))
    rep['ac_knobs'] = jsonable(ac_knobs_section(car, ident, folder))
    # step 3: regenerate the owned keys for the default setup through the translator itself
    from rlsetup.ac import translate
    from rlsetup.ac.knobs import ACSetup
    draft = translate.AcCarModel(rep, 'draft')
    owned, warnings = translate._ac_overrides(ACSetup(), draft, AcCarConfig())
    before = {k: rep['ocd'].get(k) for k in owned}
    rep['ocd'].update(owned)
    rep['meta']['replica_version'] = 'v2'
    rep['meta']['v2_changes'] = {'regenerated_aero_keys': len(translate.AERO_KEYS), 'added_keys': sorted(k for k, v in before.items() if v is None),
                                 'changed_keys': sorted(k for k, v in before.items() if v is not None and v != owned[k]), 'warnings': warnings}
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=str(REPLICA_V2_PATH))
    ap.add_argument('--folder', default=None, help='F1MODELL folder (default: data/F1MODELL)')
    a = ap.parse_args(argv)
    rep = build(a.folder)
    text = json.dumps(rep, indent=1, sort_keys=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    ch = rep['meta']['v2_changes']
    print(f'wrote {out}  ({len(rep["ocd"])} OCD keys)  sha256 {hashlib.sha256(text.encode()).hexdigest()}')
    print(f'  aero keys regenerated {ch["regenerated_aero_keys"]}; keys added {len(ch["added_keys"])}; values changed {len(ch["changed_keys"])}; translator warnings {ch["warnings"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
