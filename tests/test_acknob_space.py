"""AC knob space: ACSetup, normalisation, AC-grid snapping, box vs setup.ini (docs/specs/AC_CAR_knobs.md T6, T11 AC part)."""
import dataclasses
import math
import numpy as np
import pytest

from ac_helpers import needs_ac, f1modell, setup_ini_range
from rlsetup.ac import knobs
from rlsetup.ac.knobs import ACSetup, KNOBS, KNOB, DAMPER_ITEMS
from rlsetup.ac.data import corner_sprung_mass_kg

pytestmark = needs_ac

SPEC_NORMALISED_DEFAULT = [-1.00, 0.00, -0.03, -0.17, -0.25, -0.14, -0.07, 0.07, -0.75, 1.00, 1.00, 0.00, 0.05]   # spec §2.2, slots 0-12


def rand_setups(n, seed=0, snap=True):
    rng = np.random.default_rng(seed)
    return [ACSetup.from_normalized(rng.uniform(-1, 1, knobs.N_KNOBS), snap=snap) for _ in range(n)]


def test_fifteen_slots_in_spec_order():
    assert knobs.N_KNOBS == 15 and len(KNOBS) == 15
    assert [k.name for k in KNOBS][:13] == ['ride_freq_front_hz', 'ride_freq_rear_hz', 'arb_front_Npm', 'arb_rear_Npm', 'ride_height_front_m',
                                            'ride_height_rear_m', 'front_wing_deg', 'rear_wing_deg', 'brake_bias_front', 'camber_front_deg',
                                            'camber_rear_deg', 'toe_front_deg', 'toe_rear_deg']
    assert [k.name for k in KNOBS][13:] == ['heave_spring_front_kNpm', 'heave_spring_rear_kNpm']              # O2 revised: the heave springs, not dampers
    assert [k.item for k in KNOBS][13:] == ['SPRING_RATE_HF', 'SPRING_RATE_HR'] and not any('damp' in k.name for k in KNOBS)
    assert [f.name for f in dataclasses.fields(ACSetup)] == [k.field for k in KNOBS]
    assert ACSetup.KNOBS is KNOBS


def test_default_normalised_values_match_the_spec_table():
    p = ACSetup().to_normalized()
    assert p.shape == (15,)
    assert np.allclose(p[:13], SPEC_NORMALISED_DEFAULT, atol=0.006)
    assert np.allclose(p[13:], [2 * (120 - 80) / (180 - 80) - 1, 2 * (120 - 70) / (150 - 70) - 1])      # heave springs: linear in N/mm, defaults 120 / 120
    assert np.all(np.abs(p) <= 1.0 + 1e-12)


def test_default_is_the_ac_car_default_setup():
    s = ACSetup()
    assert (s.spring_front_kNpm, s.spring_rear_kNpm, s.arb_front_Npm, s.arb_rear_Npm) == (40., 30., 64000., 15000.)
    assert (s.rod_front_u, s.rod_rear_u, s.wing_front_deg, s.wing_rear_deg, s.brake_bias_front_pct) == (250., 0., 14., 16., 54.)
    assert (s.camber_front_u, s.camber_rear_u, s.toe_front_u, s.toe_rear_u) == (0., 0., 50., 6.)
    assert ACSetup.from_dict(s.to_dict()) == s and s.digest() == ACSetup().digest()


def test_defaults_match_the_ac_files():
    susp, brk = f1modell('suspensions.ini'), f1modell('brakes.ini')
    s = ACSetup()
    assert s.spring_front_kNpm * 1e3 == float(susp['FRONT']['SPRING_RATE']) and s.spring_rear_kNpm * 1e3 == float(susp['REAR']['SPRING_RATE'])
    assert s.arb_front_Npm == float(susp['ARB']['FRONT']) and s.arb_rear_Npm == float(susp['ARB']['REAR'])
    assert s.rod_front_u * 1e-4 == pytest.approx(float(susp['FRONT']['ROD_LENGTH'])) and s.rod_rear_u * 1e-4 == pytest.approx(float(susp['REAR']['ROD_LENGTH']))
    assert s.brake_bias_front_pct == pytest.approx(100 * float(brk['DATA']['FRONT_SHARE']))
    assert s.toe_front_u * 1e-5 == pytest.approx(float(susp['FRONT']['TOE_OUT'])) and s.toe_rear_u * 1e-5 == pytest.approx(float(susp['REAR']['TOE_OUT']))
    aero = f1modell('aero.ini')
    assert (s.wing_front_deg, s.wing_rear_deg) == (float(aero['WING_1']['ANGLE']), float(aero['WING_3']['ANGLE']))
    assert s.heave_spring_front_kNpm * 1e3 == float(susp['HEAVE_FRONT']['SPRING_RATE']) and s.heave_spring_rear_kNpm * 1e3 == float(susp['HEAVE_REAR']['SPRING_RATE'])
    assert (s.heave_spring_front_kNpm, s.heave_spring_rear_kNpm) == (120., 120.)                        # both defaults are slider positions (80 + 4 x 10, 70 + 5 x 10)


def test_every_damper_item_matches_setup_ini_and_suspensions_ini():
    susp = f1modell('suspensions.ini')
    keymap = {'bump': 'DAMP_BUMP', 'fast_bump': 'DAMP_FAST_BUMP', 'rebound': 'DAMP_REBOUND', 'fast_rebound': 'DAMP_FAST_REBOUND'}
    for name, (item, lo, hi, step, default) in DAMPER_ITEMS.items():
        first = item.split('/')[0]                                  # 'DAMP_BUMP_LF/RF' -> setup.ini section DAMP_BUMP_LF
        assert setup_ini_range(first) == (lo, hi, step), name
        kind = next(k for k in ('fast_rebound', 'fast_bump', 'rebound', 'bump') if f'damp_{k}_' in name)
        sect = ('HEAVE_FRONT' if name.endswith('front_Nspm') else 'HEAVE_REAR') if name.startswith('heave_') else ('FRONT' if name.endswith('front_Nspm') else 'REAR')
        assert float(susp[sect][keymap[kind]]) == default, name


def test_box_is_inside_setup_ini_and_ends_on_the_grid():
    """T6: the box is a subset of the parsed setup.ini ranges (every run, item units = ini value / label); for every knob the box ends and default are grid points."""
    for k in KNOBS:
        first = k.item.split('/')[0]
        lo, hi, step = setup_ini_range(first)
        assert (round(lo / k.label, 6), round(hi / k.label, 6)) == (k.ac_min, k.ac_max), k.name
        assert k.step == step, k.name
        assert k.ac_min <= k.low <= k.default <= k.high <= k.ac_max, k.name
        for v in (k.low, k.high, k.default):
            assert (v - k.ac_min) % k.step == 0, (k.name, v)
    assert KNOB['arb_rear_Npm'].high == 29000.                                                      # 30000 is not a grid point of MIN 5000 / STEP 2000


def test_heave_spring_knobs_follow_setup_ini():
    """O2 revised (28 Nov): slots 13 / 14 are SPRING_RATE_HF 80-180 and SPRING_RATE_HR 70-150 N/mm, STEP 10, saved VALUE = index from MIN; linear in N/mm; the box is the
    whole AC range; grid snapping rounds to the 10 N/mm slider (ties up)."""
    kf, kr = KNOB['heave_spring_front_kNpm'], KNOB['heave_spring_rear_kNpm']
    assert [(k.ac_min, k.ac_max, k.step, k.low, k.high, k.default, k.kind, k.show_clicks, k.unit) for k in (kf, kr)] == \
        [(80., 180., 10., 80., 180., 120., 'linear', 2, 'N/mm'), (70., 150., 10., 70., 150., 120., 'linear', 2, 'N/mm')]
    assert setup_ini_range('SPRING_RATE_HF') == (80., 180., 10.) and setup_ini_range('SPRING_RATE_HR') == (70., 150., 10.)
    lo, hi = ACSetup.norm_bounds()
    assert (lo[13], hi[13], lo[14], hi[14]) == (80., 180., 70., 150.)                                  # no Hz transform
    s = ACSetup(heave_spring_front_kNpm=134., heave_spring_rear_kNpm=145.).snapped()
    assert (s.heave_spring_front_kNpm, s.heave_spring_rear_kNpm) == (130., 150.)                        # 145 is a tie between 140 and 150: up
    a = ACSetup.from_normalized(np.r_[np.zeros(13), -1., 1.])
    assert (a.heave_spring_front_kNpm, a.heave_spring_rear_kNpm) == (80., 150.)
    z = ACSetup.from_normalized(np.zeros(15))
    assert (z.heave_spring_front_kNpm, z.heave_spring_rear_kNpm) == (130., 110.)                        # box centres 130 / 110
    v = ACSetup(heave_spring_front_kNpm=80., heave_spring_rear_kNpm=150.).saved_values()
    assert (v['SPRING_RATE_HF'], v['SPRING_RATE_HR']) == (0, 8)
    with pytest.raises(ValueError):
        ACSetup(heave_spring_front_kNpm=190.)
    with pytest.raises(ValueError):
        ACSetup(heave_spring_rear_kNpm=60.)


def test_camber_grid_is_a_tenth_of_a_degree():
    """docs/research/AC_setup_units.md §2.4: the item counts in 0.1 deg, MIN / MAX are degrees / 0.1: 47 front and 26 rear levels (37 in the box)."""
    kf, kr = KNOB['camber_front_deg'], KNOB['camber_rear_deg']
    assert (kf.label, kf.ac_min, kf.ac_max, kf.step) == (0.1, -36., 10., 1.) and (kr.ac_min, kr.ac_max) == (-25., 0.)
    assert int(kf.ac_max - kf.ac_min) + 1 == 47 and int(kr.ac_max - kr.ac_min) + 1 == 26
    assert int(kf.high - kf.low) + 1 == 37 and int(kr.high - kr.low) + 1 == 26
    s = ACSetup(camber_front_u=-29.4, camber_rear_u=-18.6).snapped()
    assert (s.camber_front_u, s.camber_rear_u) == (-29., -19.)
    assert knobs.CAMBER_LIKELY_AC_DEFAULT_U == (-29., -19.) and ACSetup().camber_front_u == 0.        # placeholder default stays 0 until checked in game


def test_snapped_is_idempotent_and_on_the_grid():
    for s in rand_setups(300, snap=False):
        a = s.snapped()
        assert a.snapped() == a and a.is_snapped()
        for k in KNOBS:
            v = getattr(a, k.field)
            assert k.low <= v <= k.high
            if k.step is not None:
                assert (v - k.ac_min) % k.step == 0 and abs(v - getattr(s, k.field)) <= k.step / 2 + 1e-9, (k.name, v)


def test_grid_values_are_exact_floats():
    s = ACSetup.from_normalized(np.zeros(15)).snapped()
    for k in KNOBS:
        v = getattr(s, k.field)
        if k.step is not None:
            assert v == k.ac_min + round((v - k.ac_min) / k.step) * k.step
    # springs: the Hz -> kN/m round trip is not exact, the snapped value is
    for f in (2.554, 2.9, 3.4):
        p = ACSetup().to_normalized(); p[0] = 2 * (f - 2.553840366318012) / (3.6119 - 2.55384) - 1
        assert ACSetup.from_normalized(p).spring_front_kNpm in (40., 50., 60., 70., 80.)
    assert ACSetup(arb_front_Npm=64000.).arb_front_Npm * 2 == 128000.0
    assert ACSetup(spring_rear_kNpm=30.).spring_rear_kNpm * 1e3 == 30000.0     # not 29999.999999999996


def test_normalised_roundtrip_and_bounds():
    for s in rand_setups(100):                                    # snapped setups come back exactly
        assert ACSetup.from_normalized(s.to_normalized()) == s
    lo, hi = ACSetup.from_normalized(-np.ones(15), snap=False), ACSetup.from_normalized(np.ones(15), snap=False)
    for k in KNOBS:
        assert getattr(lo, k.field) == k.low and getattr(hi, k.field) == k.high, k.name      # no ulp overshoot of the box through Hz
    assert np.allclose(lo.to_normalized(), -1) and np.allclose(hi.to_normalized(), 1)
    over = ACSetup.from_normalized(np.full(15, 7.0))             # outside [-1, 1] is clipped
    assert over == hi.snapped()


def test_spring_knob_is_linear_in_hz():
    m_f, m_r = corner_sprung_mass_kg()
    f = lambda kNpm, m: math.sqrt(kNpm * 1e3 / m) / (2 * math.pi)
    lo, hi = ACSetup.norm_bounds()
    assert lo[0] == pytest.approx(f(40, m_f)) and hi[0] == pytest.approx(f(80, m_f))
    assert lo[1] == pytest.approx(f(15, m_r)) and hi[1] == pytest.approx(f(50, m_r))
    assert (round(lo[0], 3), round(hi[0], 3), round(lo[1], 3), round(hi[1], 3)) == (2.554, 3.612, 1.426, 2.604)     # spec §2.2
    mid = ACSetup.from_normalized(np.r_[0.0, np.zeros(14)], snap=False)
    assert f(mid.spring_front_kNpm, m_f) == pytest.approx(0.5 * (f(40, m_f) + f(80, m_f)))


def test_out_of_box_raises():
    for k in KNOBS:
        with pytest.raises(ValueError):
            ACSetup(**{k.field: k.high + abs(k.high - k.low) * 1e-3 + 1e-6})
        with pytest.raises(ValueError):
            ACSetup(**{k.field: k.low - abs(k.high - k.low) * 1e-3 - 1e-6})
    with pytest.raises(ValueError):
        ACSetup(wing_front_deg=float('nan'))
    with pytest.raises(ValueError):
        ACSetup(camber_front_u=5.)          # AC allows +1 deg (10 units), the box is cut at 0 (spec: no racing use)


def test_to_ac_ui_lies_on_the_game_grid():
    """T6: UI values lie inside setup.ini MIN/MAX and satisfy (v - MIN) % STEP == 0 for every knob (camber in its 0.1 deg item units)."""
    for s in rand_setups(100, seed=3, snap=False):
        rows = s.to_ac_ui()
        assert len(rows) == 15
        for row in rows:
            k = KNOB[row['knob']]
            lo, hi, step = setup_ini_range(k.item.split('/')[0])
            lo, hi = lo / k.label, hi / k.label
            assert round(lo, 6) <= row['value'] <= round(hi, 6) and row['typeable'] is True
            assert (row['value'] - round(lo, 6)) % step == 0, (k.name, row['value'])


def test_saved_values_follow_the_clicks_mode():
    """Saved VALUE = spinner index from MIN in STEP for SHOW_CLICKS=2 items, the item value for SHOW_CLICKS=0 items (research §2.1, checked on the saved
    SF70H file: DAMP_BUMP_LR 21 = 4990, SPRING_RATE_HF 4 = 120, ROD_LENGTH_LF 130, FRONT_BIAS 58, WING_1 17, CAMBER_LF -30)."""
    ini = f1modell('setup.ini')
    for k in KNOBS:                                   # the mode table in knobs.py is the file's
        assert int(ini[k.item.split('/')[0]]['SHOW_CLICKS']) == k.show_clicks, k.name
    d = ACSetup().saved_values()
    assert d['SPRING_RATE_HF'] == 4 and d['SPRING_RATE_HR'] == 5                     # heave springs 120 / 120: the indices of the saved SF70H file (research §2.1)
    assert d['SPRING_RATE_LF'] == 0 and d['SPRING_RATE_RF'] == 0 and d['SPRING_RATE_LR'] == 3 and d['ARB_FRONT'] == 17 and d['ARB_REAR'] == 5
    assert d['ROD_LENGTH_LF'] == 250 and d['ROD_LENGTH_LR'] == 0 and d['WING_1'] == d['WING_2'] == 14 and d['WING_3'] == 16 and d['FRONT_BIAS'] == 54
    assert d['TOE_OUT_LF'] == 50 and d['TOE_OUT_LR'] == 126 and d['CAMBER_LF'] == 0
    x = ACSetup(rod_front_u=130., brake_bias_front_pct=58., wing_front_deg=17., camber_front_u=-30.).saved_values()
    assert x['ROD_LENGTH_LF'] == x['ROD_LENGTH_RF'] == 130 and x['FRONT_BIAS'] == 58 and x['WING_1'] == x['WING_2'] == 17 and x['CAMBER_LF'] == x['CAMBER_RF'] == -30
    assert set(d) == {'SPRING_RATE_LF', 'SPRING_RATE_RF', 'SPRING_RATE_LR', 'SPRING_RATE_RR', 'ARB_FRONT', 'ARB_REAR', 'ROD_LENGTH_LF', 'ROD_LENGTH_RF', 'ROD_LENGTH_LR',
                      'ROD_LENGTH_RR', 'WING_1', 'WING_2', 'WING_3', 'FRONT_BIAS', 'CAMBER_LF', 'CAMBER_RF', 'CAMBER_LR', 'CAMBER_RR', 'TOE_OUT_LF', 'TOE_OUT_RF',
                      'TOE_OUT_LR', 'TOE_OUT_RR', 'SPRING_RATE_HF', 'SPRING_RATE_HR'}
    assert all(sec in ini for sec in d)                                              # every written section exists in setup.ini
    text = ACSetup().to_setup_ini_text()
    assert '[SPRING_RATE_HR]\nVALUE=5\n' in text and '[SPRING_RATE_HF]\nVALUE=4\n' in text and text.count('[') == 24 and 'DAMP' not in text


def test_derived_quantities():
    d = ACSetup().derived(aero=False)
    assert d['K_phi_Nm_per_rad'] == pytest.approx(303545.4, rel=1e-6) and d['chi_front_share'] == pytest.approx(0.7626, abs=2e-4)     # AC_CAR_check §6
    assert d['rake_m'] == pytest.approx(0.0178) and d['ride_height_m'] == {'front': 0.0592, 'rear': 0.077}      # measured static heights (change F1, 30 Nov)
    assert d['toe_per_wheel_deg']['front'] == pytest.approx(50 * 0.0067) and d['toe_per_wheel_deg']['rear'] == pytest.approx(-6 * 0.0042)     # rear: positive item = toe-in (TODO sign)
    assert d['ride_freq_hz']['front'] == pytest.approx(2.554, abs=1e-3)
    assert d['heave_rate_per_hub_Npm'] == {'front': 120000., 'rear': 120000.} and d['axle_heave_rate_Npm'] == {'front': 160000., 'rear': 150000.}
    bounds = {k.name: (ACSetup(**{k.field: k.low}).derived(aero=False), ACSetup(**{k.field: k.high}).derived(aero=False)) for k in KNOBS[2:4]}
    assert bounds['arb_front_Npm'][0]['bar_roll_rate_Nm_per_rad']['front'] == pytest.approx(30000 * 1.66 ** 2)      # K_b = k t^2 = 82.7 kN m/rad
    assert bounds['arb_rear_Npm'][1]['bar_roll_rate_Nm_per_rad']['rear'] == pytest.approx(29000 * 1.55 ** 2)
