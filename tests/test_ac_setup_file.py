"""Setup-file reader (rlsetup/ac/setup_file.py) and the named setup `bcn_f1_best_ac` (docs/specs/AC_DRIVER_4b.md §8.1, §8.2).

Pure parsing: no ocd_lap, accar or game needed (the setup.ini bounds come from data/F1MODELL/setup.ini of this repo)."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from rlsetup.ac import setup_file as sf
from rlsetup.ac.knobs import ACSetup, KNOBS
from rlsetup.ac.sources import REPO_ROOT
from rlsetup.driving import setups

FILE = REPO_ROOT / 'data' / 'ac' / 'setups' / 'bcn_f1_best_ac.ini'
NON_KNOB = {'BRAKE_ENGINE', 'FUEL', 'MGUH_MODE', 'MGUK_DELIVERY', 'MGUK_RECOVERY', 'TYRES'}   # spec §10 Q3 / §11.3


def edited(tmp_path, **changes):
    """A copy of the committed file with `[SECTION] VALUE=` replaced (a value None drops the section's VALUE line, a section name not in the file is appended)."""
    text = FILE.read_text()
    for sec, v in changes.items():
        pat = re.compile(rf'(\[{sec}\]\nVALUE=)[^\n]*')
        if pat.search(text):
            text = pat.sub(lambda m: m.group(1) + str(v) if v is not None else f'[{sec}]', text, count=1)
        else:
            text += f'\n[{sec}]\nVALUE={v}\n'
    p = tmp_path / 'edited.ini'
    p.write_text(text)
    return p


# --- the committed file ------------------------------------------------------------------------------------------------
def test_committed_file_decodes_to_the_spec_values():
    s = sf.read_setup_ini(FILE)
    assert isinstance(s, ACSetup) and s.is_snapped()
    assert s.to_dict() == dict(spring_front_kNpm=40., spring_rear_kNpm=30., arb_front_Npm=48000., arb_rear_Npm=23000., rod_front_u=250., rod_rear_u=0.,
                               wing_front_deg=17., wing_rear_deg=13., brake_bias_front_pct=58., camber_front_u=0., camber_rear_u=0.,
                               toe_front_u=31., toe_rear_u=8., heave_spring_front_kNpm=120., heave_spring_rear_kNpm=120.)
    default = ACSetup()
    changed = {f for f, v in s.to_dict().items() if v != getattr(default, f)}
    assert changed == {'arb_front_Npm', 'arb_rear_Npm', 'wing_front_deg', 'wing_rear_deg', 'brake_bias_front_pct', 'toe_front_u', 'toe_rear_u'}   # spec §2


def test_saved_values_round_trip_the_file():
    s = sf.read_setup_ini(FILE)
    saved = s.saved_values()
    assert len(saved) == 24                                   # 15 knobs, the 9 left / right pairs counted twice
    text = FILE.read_text()
    for sec, v in saved.items():
        assert float(re.search(rf'\[{sec}\]\nVALUE=([^\n]*)', text).group(1)) == v, sec
    assert sf.read_setup_ini(FILE) == s and ACSetup.from_dict(s.to_dict()) == s


def test_report_lists_the_non_knob_problems_without_raising():
    r = sf.read_setup_report(FILE)
    assert r.sha256 == hashlib.sha256(FILE.read_bytes()).hexdigest() and r.n_knob_sections == 24
    assert len(r.non_knob_problems) == 6 and {re.match(r'\[(\w+)\]', p).group(1) for p in r.non_knob_problems} == NON_KNOB
    fuel = next(p for p in r.non_knob_problems if p.startswith('[FUEL]'))
    assert 'outside [5, 133]' in fuel and all('no such item' in p for p in r.non_knob_problems if not p.startswith('[FUEL]'))
    pv = r.provenance()
    assert json.loads(json.dumps(pv)) == pv and pv['path'] == 'data/ac/setups/bcn_f1_best_ac.ini' and pv['sha256'] == r.sha256
    assert pv['setup_digest'] == r.setup.digest() and pv['non_knob_problems'] == list(r.non_knob_problems)


def test_read_once_and_relative_path_is_from_the_repo_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                               # a spawn worker's cwd is not the repo
    a = sf.read_setup_report('data/ac/setups/bcn_f1_best_ac.ini')
    assert a.path == str(FILE) and sf.read_setup_report(FILE) is a and sf.resolve_path('x/y') == REPO_ROOT / 'x' / 'y'
    with pytest.raises(FileNotFoundError):
        sf.read_setup_ini(tmp_path / 'missing.ini')


# --- the hard rule on the 15 knobs: each failure raises -------------------------------------------------------------------
@pytest.mark.parametrize('changes, match', [
    ({'ARB_FRONT': 36}, r'\[ARB_FRONT\].*outside'),                 # index 36 -> 102000 N/m, above setup.ini MAX 100000
    ({'ARB_FRONT': -1}, r'\[ARB_FRONT\].*outside'),
    ({'ARB_REAR': 9.5}, r'\[ARB_REAR\].*not a whole number'),       # off the spinner grid
    ({'WING_3': 13.5}, r'\[WING_3\].*off the grid'),                # SHOW_CLICKS=0 item between two grid values
    ({'WING_3': 31}, r'\[WING_3\].*outside'),
    ({'FRONT_BIAS': 51}, r'\[FRONT_BIAS\].*outside'),
    ({'ROD_LENGTH_LR': 20}, r'\[ROD_LENGTH_LR\].*off the grid'),
    ({'TOE_OUT_LF': 101}, r'\[TOE_OUT_LF\].*outside'),
    ({'WING_2': 18}, r'left != right'),
    ({'SPRING_RATE_RR': 4}, r'left != right'),
    ({'CAMBER_LF': 5, 'CAMBER_RF': 5}, r'camber_front_u=5.0 outside the knob box'),  # inside setup.ini (MAX 1 deg = 10), above the knob box (0 deg)
    ({'WING_1': 'x'}, r'\[WING_1\] VALUE=x: not a number'),
    ({'WING_1': 'nan'}, r'\[WING_1\].*not a finite'),
    ({'SPRING_RATE_HF': None}, r'\[SPRING_RATE_HF\]: section or VALUE missing'),
])
def test_a_violating_knob_raises(tmp_path, changes, match):
    with pytest.raises(sf.SetupFileError, match=match):
        sf.read_setup_ini(edited(tmp_path, **changes))


def test_missing_section_and_duplicate_section_raise(tmp_path):
    text = FILE.read_text()
    p = tmp_path / 'nobias.ini'
    p.write_text(text.replace('[FRONT_BIAS]\nVALUE=58\n', ''))
    with pytest.raises(sf.SetupFileError, match=r'\[FRONT_BIAS\]: section or VALUE missing'):
        sf.read_setup_ini(p)
    p = tmp_path / 'dup.ini'
    p.write_text(text + '\n[FRONT_BIAS]\nVALUE=60\n')
    with pytest.raises(sf.SetupFileError, match=r'\[FRONT_BIAS\]: section appears 2 times'):
        sf.read_setup_ini(p)


def test_all_violations_are_listed_in_one_error(tmp_path):
    with pytest.raises(sf.SetupFileError) as e:
        sf.read_setup_ini(edited(tmp_path, ARB_FRONT=36, WING_3=13.5, WING_2=18))
    msg = str(e.value)
    assert '3 problem(s)' in msg and 'ARB_FRONT' in msg and 'WING_3' in msg and 'left != right' in msg


def test_non_knob_sections_are_reported_not_raised(tmp_path):
    r = sf.read_setup_report(edited(tmp_path, FUEL=200, PRESSURE_LF=99, DAMP_BUMP_LF=2, NEW_ITEM=3))
    probs = ' | '.join(r.non_knob_problems)
    assert 'FUEL] VALUE=200: item value 200 outside' in probs and '[NEW_ITEM] VALUE=3: no such item' in probs
    assert '[PRESSURE_LF]' in probs and r.setup == sf.read_setup_ini(FILE)
    good = sf.read_setup_report(edited(tmp_path, FUEL=55))
    assert len(good.non_knob_problems) == 5 and not any('[FUEL]' in p for p in good.non_knob_problems)


def test_every_knob_item_is_in_setup_ini_with_the_knob_table_grid():
    """The reader decodes with setup.ini's MIN / STEP / SHOW_CLICKS and cross-checks the knob table by the saved_values() round trip: the two must agree."""
    from rlsetup.assetto.car_probe.setups import SetupBounds
    b = SetupBounds.load()
    for k in KNOBS:
        for sec in k.sections:
            ib = b.item(sec)
            assert ib is not None and (ib.mode, ib.lo, ib.hi, ib.step) == (k.show_clicks, k.ac_min, k.ac_max, k.step), (k.name, sec, ib)


# --- the named setup -------------------------------------------------------------------------------------------------------
def test_named_setup_is_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = setups.get('bcn_f1_best_ac')
    assert s == sf.read_setup_ini(FILE) and isinstance(s, ACSetup) and s.is_snapped() and s != setups.get('ac_default')
    assert setups.FILE_SETUPS['bcn_f1_best_ac'] == 'data/ac/setups/bcn_f1_best_ac.ini'
    pv = setups.file_setup_provenance('bcn_f1_best_ac')
    assert pv['sha256'] == hashlib.sha256(FILE.read_bytes()).hexdigest() and pv['setup_digest'] == s.digest()
    assert setups.file_setup_provenance('ac_default') is None and setups.file_setup_provenance('p0') is None


def test_other_names_are_unchanged():
    assert setups.get('ac_default') == ACSetup()
    with pytest.raises(KeyError, match='bcn_f1_best_ac'):
        setups.get('nope')
