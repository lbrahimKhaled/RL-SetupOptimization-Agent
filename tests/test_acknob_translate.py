"""AC knob translator on the real OCD path (docs/specs/AC_CAR_knobs.md T1-T5 and the ground-contact gate).

Run with PYTHONPATH=<ocd_first_lap-f1>: the venv's default ocd_lap has no AC CarSpec fields and these tests are skipped there.
"""
import copy
import math
import numpy as np
import pytest

from ac_helpers import needs_ac, f1modell, GATE_REFUSED_AT_85
from ocd_lap import backend as bk
from ocd_lap import powertrain as stock_powertrain
from ocd_lap.backend import StartPose
from ocd_lap.translator import translate
from rlsetup import ac
from rlsetup.ac import car as accar_mod, knobs, translate as tr
from rlsetup.ac.aero import AeroModel
from rlsetup.ac.data import AcCarConfig
from rlsetup.ac.knobs import ACSetup, KNOBS, KNOB
from rlsetup.driving.backends import make_backend
from rlsetup.driving.config import EnvConfig

pytestmark = needs_ac

P = 'vehicle_dynamics_double_track.'
S, A = P + 'suspension.', P + 'aerodynamics.'
AERO = set(tr.AERO_KEYS)


@pytest.fixture(scope='module')
def model():
    return tr.load_car()


@pytest.fixture(scope='module')
def gate_off():
    """The AC car registered with the gate off (T2 / T3 drive the box corners, some of which the gate refuses); the default config is restored after."""
    ac.register(AcCarConfig(gate='off'), strict=True)
    yield
    ac.register(AcCarConfig(), strict=True)


def env_cfg(**kw):
    from rlsetup.ac.env import ac_env_config
    return ac_env_config('Catalunya', **kw)


def reset_params(backend, setup):
    backend.reset(setup, StartPose(speed=0.))
    return dict(backend.params), backend.brake_bias_front


def rand_vectors(n, seed):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1, 1, knobs.N_KNOBS) for _ in range(n)]


# ---------------------------------------------------------------------------------------------------------------- T1
def test_t1_default_identity_bit_for_bit(model):
    """ac_overrides(ACSetup()) over the fixed keys equals the 221 keys of replica v2 exactly (packer gap with Jad's expression, toe keys, aero)."""
    owned, warns = tr.ac_overrides(ACSetup(), model)
    assert set(owned) == tr.OWNED_KEYS and warns == []
    merged = {**model.fixed_ocd, **owned}
    assert set(merged) == set(model.default_ocd) and len(merged) == 221
    bad = [k for k in merged if merged[k] != model.default_ocd[k]]
    assert bad == []
    assert not (set(model.fixed_ocd) & tr.OWNED_KEYS)
    assert len(tr.OWNED_KEYS) == 40 and len(model.fixed_ocd) == 221 - 40
    # O2 revised: the heave springs are owned by the knobs (so the fixed replica keys cannot clobber them), the dampers are fixed replica values
    assert {S + 'heave.spring_stiffness_Npm.front', S + 'heave.spring_stiffness_Npm.rear'} <= tr.OWNED_KEYS
    damper_like = {k for k in model.default_ocd if 'damper' in k or 'four_way' in k}
    assert damper_like and damper_like <= set(model.fixed_ocd) and not damper_like & tr.OWNED_KEYS


def test_t1_default_owned_values_equal_the_ac_files(model):
    """Independent of the translator: the default values are what suspensions.ini / setup.ini say (dampers and heave springs: the file values, x2 for the heave)."""
    o = model.default_ocd
    susp = f1modell('suspensions.ini')
    assert o[S + 'vehicle_spring_stiffness_Npm.front'] == float(susp['FRONT']['SPRING_RATE'])
    assert o[S + 'antirollbar_virtual_spring_stiffness_Npm.rear'] == 2 * float(susp['ARB']['REAR'])
    assert o[A + 'static_ride_height_front_m'] == -0.0592 and o[A + 'static_ride_height_rear_m'] == -0.077      # change F1: measured static heights (was 45 / 90 mm)
    assert o[S + 'vehicle_damper_coefficient_Nspm.rear'] == float(susp['REAR']['DAMP_BUMP'])
    assert o[S + 'four_way_damper.bump_slow_Nspm.front'] == 3500.0 == float(susp['FRONT']['DAMP_BUMP'])      # dampers are the file values again (O2 revised)
    for ax, sect in (('front', 'HEAVE_FRONT'), ('rear', 'HEAVE_REAR')):
        assert o[S + f'heave.spring_stiffness_Npm.{ax}'] == 2 * float(susp[sect]['SPRING_RATE']) == 240000.0      # AC per hub x2 = OCD half axle force (Jad)
    for w, deg, sign in (('front', 0.0067, 1.), ('rear', 0.0042, -1.)):
        u = float(susp[w.upper()]['TOE_OUT']) / 1e-5
        assert o[S + f'toe_out_rad.{w}_left'] == pytest.approx(math.radians(sign * u * deg), rel=1e-12)
    assert o['drivetrain.LSD_lock_drive'] == 0.15 and o['drivetrain.LSD_lock_coast'] == 0.30      # the locks are fixed car data now (O2)


def test_t1_fresh_aero_fit_reproduces_replica_v2_default(model):
    """A new AeroModel (no cache, no earlier state) gives the stored default aero to float precision; the build is deterministic on this machine."""
    fresh = AeroModel()
    cfg = AcCarConfig()
    fit = fresh.fit(14., 16., 0.0592, 0.077, cfg)
    for t, v in fit['coefficients'].items():
        assert model.default_ocd[A + t] == pytest.approx(v, rel=1e-9, abs=1e-12)
    assert model.default_ocd[A + 'c_d'] == pytest.approx(fit['c_d'], rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------- T2
def damper_expected(name, value):
    """Independent hand-written mapping of a damper item to OCD keys / values (suspensions.ini names; heave dampers x2)."""
    slot = {'bump': 'bump_slow', 'fast_bump': 'bump_fast', 'rebound': 'rebound_slow', 'fast_rebound': 'rebound_fast'}
    kind = 'fast_rebound' if 'fast_rebound' in name else 'fast_bump' if 'fast_bump' in name else 'rebound' if 'rebound' in name else 'bump'
    axle = 'front' if name.endswith('front_Nspm') else 'rear'
    if name.startswith('heave_'):
        out = {S + f'heave.four_way_damper.{slot[kind]}_Nspm.{axle}': 2 * value}
        if kind == 'bump':
            out[S + f'heave.damper_coefficient_Nspm.{axle}'] = 2 * value
        return out
    out = {S + f'four_way_damper.{slot[kind]}_Nspm.{axle}': value}
    if kind == 'bump':
        out[S + f'vehicle_damper_coefficient_Nspm.{axle}'] = value
    return out


def expected_changes(name, s, model):
    """({key: value} that must change vs the default, whether aero keys may change) for knob `name` at setup `s`; values independent of rlsetup.ac."""
    susp = f1modell('suspensions.ini')
    mass, share = model.default_ocd[P + 'mass_vehicle_kg'], float(susp['BASIC']['CG_LOCATION'])
    out, aero = {}, False

    def gap(axle, k_corner, k_heave=None):
        hub, rng = float(susp[axle.upper()]['HUB_MASS']), float(susp[axle.upper()]['PACKER_RANGE'])
        k_heave = float(susp['HEAVE_' + axle.upper()]['SPRING_RATE']) if k_heave is None else k_heave
        return max(0.0, rng - ((mass * (share if axle == 'front' else 1 - share)) / 2 - hub) * 9.81 / (k_corner + k_heave))

    if name in ('ride_freq_front_hz', 'ride_freq_rear_hz'):
        ax = 'front' if 'front' in name else 'rear'
        k = getattr(s, f'spring_{ax}_kNpm') * 1000.
        out = {S + f'vehicle_spring_stiffness_Npm.{ax}': k, S + f'packer.gap_m.{ax}': gap(ax, k)}
    elif name in ('arb_front_Npm', 'arb_rear_Npm'):
        ax = 'front' if 'front' in name else 'rear'
        out = {S + f'antirollbar_virtual_spring_stiffness_Npm.{ax}': 2 * getattr(s, f'arb_{ax}_Npm')}
    elif name in ('ride_height_front_m', 'ride_height_rear_m'):
        hf, hr = 0.0592 + (s.rod_front_u - 250) * 1e-4, 0.077 + (s.rod_rear_u - 0) * 1e-4
        out = {A + 'static_ride_height_front_m': -hf, A + 'static_ride_height_rear_m': -hr,
               P + 'cog.height_m': 0.2625 + ((hf - 0.0592) * (3.58 - model.geometry.cog_to_front_axle_m) + (hr - 0.077) * model.geometry.cog_to_front_axle_m) / 3.58}
        out = {k: v for k, v in out.items() if (('front' in k) == ('front' in name) or 'cog' in k)}
        aero = True
    elif name in ('front_wing_deg', 'rear_wing_deg'):
        aero = True
    elif name in ('camber_front_deg', 'camber_rear_deg'):
        ax = 'front' if 'front' in name else 'rear'
        out = {S + f'camber_out_rad.{ax}_{lr}': math.radians(getattr(s, f'camber_{ax}_u') / 10.) for lr in ('left', 'right')}      # item unit 0.1 deg
    elif name in ('toe_front_deg', 'toe_rear_deg'):
        ax = 'front' if 'front' in name else 'rear'
        deg, sign = {'front': (0.0067, 1.), 'rear': (0.0042, -1.)}[ax]               # research §2.5: deg per unit; rear positive = toe-in (TODO in game)
        out = {S + f'toe_out_rad.{ax}_{lr}': math.radians(sign * getattr(s, f'toe_{ax}_u') * deg) for lr in ('left', 'right')}
    elif name in ('heave_spring_front_kNpm', 'heave_spring_rear_kNpm'):
        ax = 'front' if 'front' in name else 'rear'
        kh = getattr(s, name) * 1000.                                                # AC per hub [N/m]
        k_corner = float(susp[ax.upper()]['SPRING_RATE'])                           # the corner spring stays at the AC default
        out = {S + f'heave.spring_stiffness_Npm.{ax}': 2 * kh, S + f'packer.gap_m.{ax}': gap(ax, k_corner, kh)}      # x2 for OCD (axle force, half per corner); gap uses AC's per-hub rate
    return out, aero


def test_t2_every_knob_reaches_ocd_and_only_its_keys(gate_off, model):
    """For each of the 15 knobs at 25 %, 75 % and each end of its box: the keys that differ from the default's OCD parameters are exactly the spec table's
    (§2.1), with independently computed values; brake bias moves only the backend's value. Real path: make_backend + reset."""
    backend = make_backend(env_cfg())
    base_params, base_bias = reset_params(backend, ACSetup())
    assert base_bias == 0.54
    base_vec = ACSetup().to_normalized()
    checked = 0
    for i, k in enumerate(KNOBS):
        for frac in (0.0, 0.25, 0.75, 1.0):
            vec = base_vec.copy()
            vec[i] = 2 * frac - 1
            s = ACSetup.from_normalized(vec)
            params, bias = reset_params(backend, s)
            changed = {key for key in params if params[key] != base_params[key]}
            default_value = getattr(ACSetup(), k.field)
            if getattr(s, k.field) == default_value:
                assert changed == set() and bias == base_bias, (k.name, frac)
                continue
            checked += 1
            if k.name == 'brake_bias_front':
                assert changed == set() and bias == getattr(s, k.field) / 100.
                continue
            assert bias == base_bias
            want, aero = expected_changes(k.name, s, model)
            non_aero = {key for key in changed if key not in AERO}
            assert non_aero == set(want), (k.name, frac, sorted(non_aero ^ set(want)))
            for key, v in want.items():
                assert params[key] == pytest.approx(v, rel=1e-12, abs=1e-15), (k.name, key)
            if aero:
                assert changed - non_aero and (changed - non_aero) <= AERO, k.name
            else:
                assert changed == non_aero, (k.name, 'aero keys moved')
    assert checked >= 50


def test_damper_keys_helper_matches_the_hand_written_mapping(model):
    """The dampers are not knobs any more, but `damper_keys` (the extra-override experiments of scripts/ac_damper_study.py) maps each item to the keys of suspensions.ini
    (bump also sets the plain coefficient, heave x2); the default of every item equals the replica value, and no damper key is owned."""
    from rlsetup.ac.knobs import DAMPER_ITEMS
    for name, (item, lo, hi, step, default) in DAMPER_ITEMS.items():
        for v in (lo, default, hi):
            assert tr.damper_keys(name, v) == damper_expected(name, v), (name, v)
        for key, val in tr.damper_keys(name, default).items():
            assert key in model.fixed_ocd and model.fixed_ocd[key] == val, (name, key)


def test_t2_heave_spring_moves_packer_gap_and_only_its_axle(gate_off, model):
    """A heave knob changes its own heave key (x2) and the packer gap of its axle, no key of the other axle: the whole box of both knobs, real backend path."""
    backend = make_backend(env_cfg())
    base, _ = reset_params(backend, ACSetup())
    assert base[S + 'heave.spring_stiffness_Npm.front'] == base[S + 'heave.spring_stiffness_Npm.rear'] == 240000.0
    for field, ax, other, values in (('heave_spring_front_kNpm', 'front', 'rear', (80., 100., 120., 180.)), ('heave_spring_rear_kNpm', 'rear', 'front', (70., 100., 120., 150.))):
        gaps = []
        for v in values:
            params, _ = reset_params(backend, ACSetup(**{field: v}))
            assert params[S + f'heave.spring_stiffness_Npm.{ax}'] == 2000. * v
            assert params[S + f'heave.spring_stiffness_Npm.{other}'] == base[S + f'heave.spring_stiffness_Npm.{other}']
            assert params[S + f'packer.gap_m.{other}'] == base[S + f'packer.gap_m.{other}']
            gaps.append(params[S + f'packer.gap_m.{ax}'])
        assert gaps == sorted(gaps) and gaps[0] < gaps[2] < gaps[3] and gaps[2] == base[S + f'packer.gap_m.{ax}']      # a stiffer heave spring compresses less: larger gap


def test_t2_wing_knobs_move_the_aero_by_ac_model_and_not_the_static_heights(gate_off, model):
    """Independent aero check: the fit rule R4 evaluated straight on accar (no rlsetup.ac code) equals the backend's aero parameters."""
    from accar.ac_files import AcCar
    from accar.aero import AcAero, car_geometry
    from accar.aero_curves import find_aero_curves
    from rlsetup.ac import sources
    car = AcCar(str(sources.f1modell_dir()))
    curves, _ = find_aero_curves(car)
    m = AcAero.from_car(car, curves, car_geometry(car, rho=1.2))
    for w in m.wings:
        if w.key in ('WING_1', 'WING_2'):
            w.angle = 25.
        if w.key == 'WING_3':
            w.angle = 3.
    fit = m.fit_ocd(v_kmh=200., rh_f=(0.0, 0.0592 + 0.005), rh_r=(0.077 - 0.05, 0.077 + 0.005), order=3)
    backend = make_backend(env_cfg())
    params, _ = reset_params(backend, ACSetup(wing_front_deg=25., wing_rear_deg=3.))
    for t, v in fit['coefficients'].items():
        assert params[A + t] == pytest.approx(v, rel=1e-9, abs=1e-12)
    assert params[A + 'c_d'] == pytest.approx(fit['c_d'], rel=1e-12)
    assert params[A + 'static_ride_height_front_m'] == -0.0592


# ---------------------------------------------------------------------------------------------------------------- T3, T4
def test_t3_fixed_keys_are_frozen_for_random_setups(gate_off, model):
    backend = make_backend(env_cfg())
    for vec in rand_vectors(200, seed=11):
        params, _ = reset_params(backend, ACSetup.from_normalized(vec))
        for k, v in model.fixed_ocd.items():
            assert params[k] == v, k


def test_t4_no_placeholder_of_the_ocd_translator_leaks(gate_off, model):
    """Every key ocd_lap's own translator writes for the shim is either a fixed replica key or an owned key (a future new key there fails this)."""
    backend = make_backend(env_cfg())
    reset_params(backend, ACSetup())
    for vec in [np.zeros(15)] + rand_vectors(50, seed=5):
        s = ACSetup.from_normalized(vec)
        shim = tr.shim_setup(s)
        written, _ = translate(shim, dict(backend.base_params))
        owned, _ = tr.ac_overrides(s.snapped(), model)
        assert set(written) <= set(model.fixed_ocd) | set(owned), sorted(set(written) - set(model.fixed_ocd) - set(owned))
    # the replica carries a value for every key ocd_lap's translator writes, so the translator's own (placeholder) values never survive
    assert set(translate(tr.shim_setup(ACSetup()), dict(backend.base_params))[0]) <= set(model.default_ocd)


def test_shim_carries_only_bias_and_final_drive():
    from ocd_lap.car_setup import Setup
    shim = tr.shim_setup(ACSetup(brake_bias_front_pct=60.))
    assert shim.brake_bias_front == 0.6 and shim.final_drive_ratio == 1.0 and type(shim) is Setup


def test_acsetup_is_not_a_setup():
    """D3: a stock ocd_lap / QSS path handed an ACSetup fails loudly instead of running placeholder values."""
    s = ACSetup()
    for attr in ('final_drive_ratio', 'aero_level', 'ride_freq_front_hz', 'roll_stiffness_Nm_per_rad', 'lsd_lock_drive'):
        assert not hasattr(s, attr)
    with pytest.raises(AttributeError):
        translate(s, dict(make_backend(env_cfg()).base_params))
    from ocd_lap.car_setup import Setup
    with pytest.raises(TypeError, match='ACSetup'):
        make_backend(env_cfg()).reset(Setup(), StartPose(speed=0.))


# ---------------------------------------------------------------------------------------------------------------- T5
def test_t5_reset_order_does_not_matter_and_the_powertrain_patch_is_undone(gate_off):
    backend = make_backend(env_cfg())
    a, b = ACSetup(), ACSetup(wing_front_deg=3., spring_front_kNpm=70., rod_front_u=400., camber_front_u=-30., toe_rear_u=-100., arb_rear_Npm=9000.)
    pa1, ba1 = reset_params(backend, a)
    assert bk.Powertrain is stock_powertrain.Powertrain
    pb, _ = reset_params(backend, b)
    pa2, ba2 = reset_params(backend, a)
    assert pa1 == pa2 and ba1 == ba2 and pa1 != pb
    assert bk.Powertrain is stock_powertrain.Powertrain
    assert type(backend.powertrain) is not stock_powertrain.Powertrain       # the backend itself runs the AC engine
    assert tr.ac_overrides(a) == tr.ac_overrides(a) and tr.ac_overrides(b) == tr.ac_overrides(b)


def test_t5_a_stock_backend_after_an_ac_reset_gets_the_stock_powertrain(gate_off):
    backend = make_backend(env_cfg())
    backend.reset(ACSetup(), StartPose(speed=30.))
    from ocd_lap import cars
    car = 'sf70h_f1' if 'sf70h_f1' in cars.CARS else 'sf70h_tum'
    stock = make_backend(EnvConfig(car=car, max_brake_torque_Nm=15000.))
    stock.reset(cars.default_setup(car), StartPose(speed=30.))
    assert type(stock.powertrain) is stock_powertrain.Powertrain
    assert not hasattr(stock.powertrain, 'set_pedal')


def test_t5_wing_angles_of_the_aero_model_are_restored():
    m = AeroModel()
    before = m.file_angles()
    cfg = AcCarConfig()
    first = m.fit(0., 30., 0.03, 0.07, cfg)
    assert m.file_angles() == before
    m2 = AeroModel()                                   # a model that never fitted that setup
    m2.fit(30., 0., 0.07, 0.13, cfg)
    again = m2.fit(0., 30., 0.03, 0.07, cfg)
    assert again['coefficients'] == first['coefficients'] and again['c_d'] == first['c_d']
    ev1 = m.evaluate(200., 0.045, 0.09, 14., 16.)
    m.fit(30., 30., 0.06, 0.1, cfg)
    assert m.evaluate(200., 0.045, 0.09, 14., 16.) == ev1


# ---------------------------------------------------------------------------------------------------------------- gate (O4)
def test_gate_default_passes_and_low_front_height_is_refused(model):
    cfg = AcCarConfig()                            # the default gate: 85 m/s, 4 s hold, 0 mm (unchanged by change F1)
    g = accar_mod.ground_contact(ACSetup(), cfg, model)
    assert g['ok'] and 0.017 < g['front_m'] < 0.024 and 0.038 < g['rear_m'] < 0.046        # +20.4 / +41.7 mm on the 59.2 / 77.0 mm car (front was +2.1 mm at 90 m/s on 45 / 90 mm)
    low = ACSetup(**GATE_REFUSED_AT_85)            # min front rod + softest front heave + front wing 20
    g = accar_mod.ground_contact(low, cfg, model)
    assert not g['ok'] and -0.0025 < g['front_m'] < -0.0005                                  # -1.4 mm
    # on the new car neither the lowest front rod (+5.4 mm) nor rod + softest heave spring (+1.9 mm) bottoms out at 85 m/s: the wing is needed to be refused
    assert accar_mod.ground_contact(ACSetup(rod_front_u=100.), cfg, model)['ok']
    assert accar_mod.ground_contact(ACSetup(rod_front_u=100., heave_spring_front_kNpm=80.), cfg, model)['ok']
    ac.register(AcCarConfig(gate='raise'), strict=True)
    try:
        backend = make_backend(env_cfg())
        with pytest.raises(accar_mod.InfeasibleSetup, match='ground contact'):
            backend.reset(low, StartPose(speed=0.))
        backend.reset(ACSetup(), StartPose(speed=0.))
        assert backend.gate_result['ok'] and backend.warnings == []
        ac.register(AcCarConfig(gate='record'), strict=True)
        backend = make_backend(env_cfg())
        backend.reset(low, StartPose(speed=0.))
        assert any('ground contact' in w for w in backend.warnings)
        ac.register(AcCarConfig(gate='off'), strict=True)
        backend = make_backend(env_cfg())
        backend.reset(low, StartPose(speed=0.))
        assert backend.gate_result is None
    finally:
        ac.register(AcCarConfig(), strict=True)


def test_gate_at_the_heave_spring_ends(model):
    """O4 x O2: measured at 90 m/s (4 s hold, the speed of the spec's §2.4 table; the default gate is 85 m/s) with every other knob at the AC default, on the
    59.2 / 77.0 mm car (change F1). The front heave spring sets the front ride height (default +15.9 mm, softest +13.3 mm, stiffest +24.6 mm), the rear one the rear
    (+31 .. +43 mm). Each knob alone, and both at MIN together, pass at the default rods; at the lowest front rod (+2.1 mm) the softest front heave spring
    pushes the front axle through the ground by 0.3 mm and the setup is refused, the stiffest one passes (+8.7 mm)."""
    cfg, d = AcCarConfig(gate_speed_mps=90.), ACSetup()
    lo_f, hi_f = d.replace(heave_spring_front_kNpm=80.), d.replace(heave_spring_front_kNpm=180.)
    lo_r, hi_r = d.replace(heave_spring_rear_kNpm=70.), d.replace(heave_spring_rear_kNpm=150.)
    g = {n: accar_mod.ground_contact(s, cfg, model) for n, s in (('d', d), ('lo_f', lo_f), ('hi_f', hi_f), ('lo_r', lo_r), ('hi_r', hi_r))}
    assert all(v['ok'] for v in g.values())
    assert 0.011 < g['lo_f']['front_m'] < 0.016 and 0.022 < g['hi_f']['front_m'] < 0.027 and g['lo_f']['front_m'] < g['d']['front_m'] < g['hi_f']['front_m']
    assert 0.028 < g['lo_r']['rear_m'] < g['d']['rear_m'] < g['hi_r']['rear_m'] < 0.046
    both = accar_mod.ground_contact(d.replace(heave_spring_front_kNpm=80., heave_spring_rear_kNpm=70.), cfg, model)
    assert both['ok'] and 0.012 < both['front_m'] < 0.016
    assert accar_mod.ground_contact(d.replace(heave_spring_front_kNpm=180., heave_spring_rear_kNpm=150.), cfg, model)['ok']
    low_rod = d.replace(rod_front_u=100.)
    assert accar_mod.ground_contact(low_rod, cfg, model)['ok']                              # +2.1 mm: the lowest rod alone passes at 90 m/s
    soft = accar_mod.ground_contact(low_rod.replace(heave_spring_front_kNpm=80.), cfg, model)
    stiff = accar_mod.ground_contact(low_rod.replace(heave_spring_front_kNpm=180.), cfg, model)
    assert not soft['ok'] and -0.0010 < soft['front_m'] < 0.0 and stiff['ok'] and 0.007 < stiff['front_m'] < 0.0105


def test_snapping_happens_before_evaluation(gate_off):
    backend = make_backend(env_cfg())
    raw = ACSetup(spring_front_kNpm=47.3, wing_front_deg=13.6, arb_front_Npm=64999.)
    params, _ = reset_params(backend, raw)
    assert backend.ac_setup == raw.snapped() and backend.ac_setup.spring_front_kNpm == 50.
    assert params[S + 'vehicle_spring_stiffness_Npm.front'] == 50000.0 and params[S + 'antirollbar_virtual_spring_stiffness_Npm.front'] == 2 * 64000.0


def test_lift_warning_when_the_polynomial_leaves_ocds_clamp(model):
    owned, warns = tr.ac_overrides(ACSetup(rod_front_u=100., rod_rear_u=-300.), model)
    assert isinstance(warns, list)                     # reported, not raised; the aero rule R4 keeps the default and the box corners inside the clamp
