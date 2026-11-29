"""The 'ctrl_turbo0' turbo law of the AC car (rlsetup.ac.turbo): default since 29 Nov 2026, about 531 kW at the wheels, well below Jad's 'ac' law (758 kW)."""
import numpy as np
import pytest

from ac_helpers import needs_ac
from rlsetup.ac.data import AcCarConfig, TURBO_LAWS


def test_config_default_and_accepted_laws():
    assert AcCarConfig().turbo == 'ctrl_turbo0'
    for law in ('ctrl_turbo0', 'ac', 'steady', 'linear'):
        assert AcCarConfig(turbo=law).turbo == law and law in TURBO_LAWS
    with pytest.raises(ValueError):
        AcCarConfig(turbo='nope')
    assert AcCarConfig(turbo='ac').digest() != AcCarConfig().digest()            # the law enters every cache key


def peak_wheel_power(backend):
    """(peak rear-axle power [kW], rpm at the peak) at full pedal and the steady boost target, over all gears and 4500 rpm .. limiter, of the backend's powertrain."""
    pt = backend.powertrain
    best = (0., 0.)
    for g in range(len(pt.ratios)):
        for rpm in np.arange(4500., pt.limiter, 50.):
            pt.gear, pt.pedal = g, 1.
            omega = rpm * 2 * np.pi / 60 / pt.ratios[g]
            pt.boost = pt._boost_target(rpm)
            p = pt.axle_torque_capacity_Nm(omega) * omega
            if p > best[0]:
                best = (p, float(rpm))
    return best[0] / 1e3, best[1]


def reset_backend(law):
    from ocd_lap.backend import StartPose
    from rlsetup.ac.car import make_ac_backend
    from rlsetup.ac.knobs import ACSetup
    b = make_ac_backend(max_brake_torque_Nm=7800., cfg=AcCarConfig(turbo=law, gate='off'))
    b.reset(ACSetup(), StartPose(0., 0., 0., 50.))
    return b


@needs_ac
def test_ctrl_turbo0_wheel_power_peaks_near_531_kw_at_10000_rpm_and_is_below_the_ac_law():
    b = reset_backend('ctrl_turbo0')
    assert b.ac_turbo == 'ctrl_turbo0'
    p, rpm = peak_wheel_power(b)
    assert p == pytest.approx(531., abs=10.) and rpm == pytest.approx(10000., abs=500.)
    p_ac, _ = peak_wheel_power(reset_backend('ac'))
    assert p_ac > 740. and p < p_ac - 150.
    # the powertrain is re-created by every reset: the law must be installed again (a fresh powertrain has Jad's target)
    from ocd_lap.backend import StartPose
    from rlsetup.ac.knobs import ACSetup
    old = b.powertrain
    b.reset(ACSetup(), StartPose(0., 0., 0., 50.))
    assert b.powertrain is not old
    p2, rpm2 = peak_wheel_power(b)
    assert (p2, rpm2) == (p, rpm)


@needs_ac
def test_the_laws_come_from_the_f1modell_file_and_the_probe_shares_them():
    from rlsetup.ac import sources
    from rlsetup.ac.turbo import ctrl_turbo0_laws
    from rlsetup.assetto.car_probe import replica
    rpm_lut, gear_lut = ctrl_turbo0_laws()
    assert (sources.f1modell_dir() / 'ctrl_turbo0.ini').is_file() and rpm_lut.shape[1] == 2 and gear_lut.shape[1] == 2 and len(rpm_lut) > 2
    assert not rpm_lut.flags.writeable
    other = replica.ctrl_turbo0_laws()
    assert np.array_equal(other[0], rpm_lut) and np.array_equal(other[1], gear_lut)


def test_qss_engine_limit_follows_turbo_law():
    from rlsetup.ac import qss, sources
    from rlsetup.ac.translate import load_car
    sources.ensure_accar()
    pt = load_car().powertrain
    params = {qss.P + 'mass_vehicle_kg': 800.}
    v = [20., 40., 60., 80.]
    ctrl = qss.machine_limit(pt, params, v, turbo='ctrl_turbo0')
    jad = qss.machine_limit(pt, params, v, turbo='ac')
    assert (ctrl > 0).all() and (ctrl < jad).all()
    p_kw = ctrl[-1] * 800. * 80. / 1e3          # wheel power at 80 m/s, best gear
    assert 400. < p_kw < 560.
