"""A3 S2 (rlsetup/a3/s2.py): ablation setups, job list, bound table, QSS attribution, paired ablation table."""
import math
import numpy as np
import pytest

from rlsetup.a2 import config as C
from rlsetup.a3 import s2

ORDER = ['ride_freq_front_hz', 'ride_freq_rear_hz', 'roll_stiffness_Nm_per_rad', 'roll_stiffness_front_share',
         'ride_height_front_m', 'rake_m', 'aero_level', 'aero_front_share', 'brake_bias_front', 'camber_front_deg',
         'camber_rear_deg', 'toe_front_deg', 'toe_rear_deg', 'lsd_lock_drive', 'lsd_lock_coast']
NATIVE = [4.2347, 3.372, 400000, 0.4, 0.035, 0.05, 0.5, 0.5384, 0.58, 0, 0, 0, 0, 1, 0]
LOOKUP02 = [5.0, 2.75, 531777.975, 0.3779, 0.024, 0.021, 0.64, 0.4947, 0.52, -3.5, -2.0, 0, -0.1, 1, 0.2]
PERT4 = [4.643, 2.813, 559396.8, 0.3693, 0.02, 0.0122, 0.554, 0.5044, 0.544, -3.569, -2.056, -0.047, -0.112, 1, 0.177]
NAMED = {'native': NATIVE, 'lookup02': LOOKUP02, 'pert4': PERT4}
LO = [2.5, 2.5, 1.5e5, 0.35, 0.02, 0, 0, 0.35, 0.45, -4, -3, -0.5, -0.5, 0, 0]
HI = [8, 8, 1.5e6, 0.8, 0.08, 0.1, 1, 0.6, 0.7, 0, 0, 0.5, 0.5, 1, 1]


def test_ablation_setups():
    a = s2.ablation_setups(NAMED, ORDER)
    i = ORDER.index
    assert a['pert4_camber_native'][i('camber_front_deg')] == 0. and a['pert4_camber_native'][i('camber_rear_deg')] == 0.
    assert a['pert4_height_rake_native'][i('ride_height_front_m')] == 0.035
    assert a['pert4_height_rake_native'][i('rake_m')] == 0.05
    c = a['pert4_aero_bias_lookup02']
    assert c[i('aero_level')] == 0.64 and c[i('brake_bias_front')] == 0.52
    for n, x in a.items():                    # every other knob stays at pert4
        knobs = s2.ABLATIONS[n][0]
        assert all(x[k] == PERT4[k] for k in range(15) if ORDER[k] not in knobs)
    bad = dict(NAMED, native=[*NATIVE[:4], 0.03, *NATIVE[5:]])
    with pytest.raises(ValueError):
        s2.ablation_setups(bad, ORDER)       # (b) must be 35 mm as written in the spec


def test_ablation_specs_k_star():
    calls = []

    def spec_fn(group, name, x, seed, ft, cfg, src, tag):
        calls.append(cfg)
        return {'group': group, 'name': name, 'seed': seed, 'finetune': ft, 'tag': tag}
    specs = s2.ablation_specs(NAMED, ORDER, C.A2Config().to_dict(), spec_fn)
    assert len(specs) == 9 and {s['seed'] for s in specs} == set(s2.SEEDS) and all(s['finetune'] for s in specs)
    ft = calls[0]['finetune']
    assert ft['total_steps'] == 10_000 and list(ft['checkpoints']) == [10_000] and calls[0]['scoring'] is not None
    chk = s2.check_specs(NAMED, C.A2Config().to_dict(), spec_fn)
    assert len(chk) == 1 and chk[0]['name'] == 'pert4' and chk[0]['seed'] == 12


def test_bound_table():
    t = {r['knob']: r for r in s2.bound_table(PERT4, LO, HI, ORDER)}
    assert t['ride_height_front_m']['at_bound'] and t['ride_height_front_m']['nearer_bound'] == 'low'
    assert t['lsd_lock_drive']['at_bound'] and t['lsd_lock_drive']['nearer_bound'] == 'high'
    assert not t['aero_level']['at_bound']
    assert t['camber_front_deg']['distance'] == pytest.approx(0.431, abs=1e-9)


def test_attribution_both_directions():
    w = np.arange(1., 16.)
    lin = lambda x: float(w @ np.asarray(x))                                   # additive: add == remove
    a = s2.attribution(NATIVE, PERT4, lin, ORDER)
    for g, r in a['groups'].items():
        assert r['add_s'] == pytest.approx(r['remove_s'])
    disjoint = [g for g in s2.KNOB_GROUPS if g != 'ride_height_front']
    assert sum(a['groups'][g]['add_s'] for g in disjoint) == pytest.approx(a['total_s'])
    inter = lambda x: float(np.asarray(x)[9] * np.asarray(x)[4] * 100)           # camber x height interaction
    b = s2.attribution(NATIVE, PERT4, inter, ORDER)
    assert b['groups']['camber']['add_s'] != pytest.approx(b['groups']['camber']['remove_s'])


def test_ablation_table_pairs_by_seed():
    def row(setup, seed, m, rel=True):
        return {'setup': setup, 'seed': seed, 'step': 10_000, 'mean7_s': m if rel else math.nan, 'reliable': rel,
                'n_clean': 7 if rel else 2, 'attempts': 9 if rel else 30}
    ref = [row('pert4', s, 86.4 + 0.1 * k) for k, s in enumerate(s2.SEEDS)]
    ref += [row('lookup02', s, 86.8) for s in s2.SEEDS] + [row('native', s, 87.0) for s in s2.SEEDS]
    ref += [row('pert4', 15, 80.0)]                                              # other seed: ignored
    abl = [row(n, s, 86.7 + 0.1 * k) for n in s2.ABLATIONS for k, s in enumerate(s2.SEEDS)]
    abl[-1] = row('pert4_aero_bias_lookup02', 14, 0, rel=False)
    t = s2.ablation_table(abl, ref)
    a = t['ablations']['pert4_camber_native']
    assert a['minus_pert4']['mean_s'] == pytest.approx(0.3) and a['minus_pert4']['n'] == 3
    assert a['minus_lookup02']['mean_s'] == pytest.approx(0.0)
    c = t['ablations']['pert4_aero_bias_lookup02']
    assert c['n_reliable'] == 2 and c['minus_pert4']['n'] == 2
    assert t['references']['pert4']['mean_s'] == pytest.approx(86.5)
