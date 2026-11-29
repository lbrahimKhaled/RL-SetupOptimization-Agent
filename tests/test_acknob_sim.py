"""Sim-level checks of the AC translator (docs/specs/AC_CAR_knobs.md T9, T10). Slow (about 25 s together): `pytest -m slow tests/test_acknob_sim.py`."""
import itertools
import numpy as np
import pytest

from ac_helpers import needs_ac
from ocd_lap import qss_lap
from ocd_lap.backend import OCDBackend, StartPose, Inputs
from ocd_lap.manoeuvres import DT_CONTROL, STEPS, _speed_pedals
from ocd_lap.track import Track
from rlsetup import ac
from rlsetup.ac import aero, car as accar_mod, qss, translate as tr
from rlsetup.ac.data import AcCarConfig
from rlsetup.ac.knobs import ACSetup

pytestmark = [needs_ac, pytest.mark.slow]


@pytest.fixture
def cfg_156():
    """The spec's §1 table was measured with 15.6 kN m of brake torque and Jad's turbo law 'ac' (758 kW), gate off for the box corners; the default
    config is restored. The table checks the translator, so it keeps the conditions it was measured under."""
    cfg = AcCarConfig(brake_torque_total_Nm=15600., gate='off', turbo='ac')
    ac.register(cfg, strict=True)
    yield cfg
    ac.register(AcCarConfig(), strict=True)


def hold_heights(setup, v, cfg, model):
    overrides, _ = tr.merged_overrides(setup, model, cfg)
    b = OCDBackend(powertrain='direct', max_drive_torque_Nm=8000., max_brake_torque_Nm=cfg.brake_torque_total_Nm, overrides=overrides, car=accar_mod.spec())
    st, integral = b.reset(tr.shim_setup(setup), StartPose(0., 0., 0., v)), 0.
    for _ in range(int(4.0 / DT_CONTROL)):
        err = v - st['vx']
        integral = float(np.clip(integral + err * DT_CONTROL, -5., 5.))
        st = b.step(Inputs(0., *_speed_pedals(err, integral)), STEPS)
    t = b.get_telemetry()
    return float(t['ride_height_front_m']), float(t['ride_height_rear_m'])


# Known misses of the fit rule R4 at 60 / 75 m/s (measured): front wing 30 with the lowest front rod and the highest rear rod: the front axle runs at 5-10 mm,
# where AC's front-wing height table is steep and the cubic cannot follow. They pass the ground-contact gate, so they are listed here (value = measured %, +-1.5).
KNOWN_FIT_MISSES = {(30., 0., 100., 400., 60.): -6.9, (30., 30., 100., 400., 60.): -4.6, (30., 30., 100., 400., 75.): -3.3}


def test_t9_polynomial_follows_ac_wing_model_where_the_car_drives():
    """4 wing corners x 5 ride-height corners, holds at 30 / 60 / 75 / 90 m/s: |OCD polynomial / AC wing model - 1| <= 3 % at 60 and 75 m/s (90 m/s: for the
    setups the gate lets through); failures must coincide with the ground-contact gate or be in KNOWN_FIT_MISSES."""
    cfg, model, m = AcCarConfig(gate_speed_mps=90.), tr.load_car(), aero.get_model()   # gate at 90 m/s, as when the table was measured
    seen, report = {}, []
    for fw, rw in itertools.product((0., 30.), (0., 30.)):
        for rf, rr in ((250., 0.), (100., -300.), (100., 400.), (500., -300.), (500., 400.)):
            s = ACSetup(wing_front_deg=fw, wing_rear_deg=rw, rod_front_u=rf, rod_rear_u=rr)
            owned, _ = tr.ac_overrides(s, model, cfg)
            coef = {t: owned[tr.A + t] for t in aero.COEFF_TERMS}
            gate_ok = accar_mod.ground_contact(s, cfg, model)['ok']
            for v in (30., 60., 75., 90.):
                hf, hr = hold_heights(s, v, cfg, model)
                lf, lr = aero.ocd_lift_unclamped(coef, hf, hr)
                lf, lr = min(max(lf, 0.), 5.), min(max(lr, 0.), 5.)
                ev = m.evaluate(200., hf, hr, fw, rw)
                err = 100 * ((lf + lr) / (ev['front'] + ev['rear']) - 1)
                report.append(((fw, rw, rf, rr, v), gate_ok, err))
                if v in (60., 75.) or (v == 90. and gate_ok):
                    if abs(err) > 3.0 and gate_ok:
                        seen[(fw, rw, rf, rr, v)] = err
    print('\nT9 at 90 m/s (gate-passing setups): ' + ', '.join(f'{k[:4]}: {e:+.1f} %' for k, g, e in report if k[4] == 90. and g))
    assert set(seen) == set(KNOWN_FIT_MISSES), seen
    for k, e in seen.items():
        assert e == pytest.approx(KNOWN_FIT_MISSES[k], abs=1.5), k
    refused = {k[:4] for k, g, e in report if not g}
    assert (30., 0., 250., 0.) in refused                  # the default heights with the front wing at 30 touch the ground at 90 m/s (gate, O4)
    assert (0., 0., 250., 0.) not in refused and (0., 0., 100., -300.) not in refused


# spec §1 table (Catalunya safe line, corrected replica + R4, brake 15.6 kN m, default 85.514 s) as AC-unit changes; the rear-toe rows are the measured values
# after the units research (docs/research/AC_setup_units.md §2.5): rear positive = toe-in and 0.0042 deg per unit mirror the spec's old rows.
T10_ROWS = [('wing_front_deg', 0, 5.03), ('wing_front_deg', 30, -0.37), ('wing_rear_deg', 0, 0.70), ('wing_rear_deg', 30, 1.09), ('rod_front_u', 100, -0.40),
            ('rod_front_u', 500, 0.70), ('rod_rear_u', -300, -0.50), ('rod_rear_u', 400, 0.67), ('camber_front_u', -36, -0.68), ('camber_rear_u', -25, -0.01),
            ('arb_front_Npm', 30000, -0.29), ('arb_front_Npm', 100000, 0.17), ('arb_rear_Npm', 5000, 0.27), ('arb_rear_Npm', 29000, -0.27),
            ('spring_rear_kNpm', 15, 0.20), ('spring_rear_kNpm', 50, -0.20), ('spring_front_kNpm', 80, 0.12), ('brake_bias_front_pct', 52, 0.08),
            ('brake_bias_front_pct', 68, 0.26), ('toe_rear_u', -120, -0.16), ('toe_rear_u', 120, 0.16), ('toe_front_u', 0, 0.03),
            # O2 revised (28 Nov): the heave springs replace the dampers; measured here. The rear MIN end (70) is left out on purpose: at 15.6 kN m it is a g-g-v outlier
            # (-0.093 s, while 80..150 give 0.000 +-0.001 and 70 at 7.8 kN m gives +0.001); the front sweep 80..180 is smooth: -0.018 .. +0.016 s
            ('heave_spring_front_kNpm', 80, -0.02), ('heave_spring_front_kNpm', 180, 0.02), ('heave_spring_rear_kNpm', 80, 0.0), ('heave_spring_rear_kNpm', 150, 0.0)]


def test_t10_knob_effects_on_the_qss_lap_reproduce_the_spec_table(cfg_156):
    """The QSS effect of each knob moved to an AC end reproduces the spec's §1 table within 0.05 s (the g-g-v jitter level); a larger change means the translator changed."""
    track = Track('Catalunya')
    base = qss.lap_time(ACSetup(), track)['lap_time_s']
    assert base == pytest.approx(85.53, abs=0.05)                                        # 85.514 with the old toe scale, 85.533 with 0.0067 / 0.0042 deg per unit
    for field, value, expected in T10_ROWS:
        got = qss.lap_time(ACSetup(**{field: float(value)}), track)['lap_time_s'] - base
        assert got == pytest.approx(expected, abs=0.05), (field, value, got)
