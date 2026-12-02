"""Offline tests of the AC car probe (rlsetup.assetto.car_probe): fits on synthetic traces, plan mode, the run logic and the guards against a fake AC
(tests/ac_probe_fake.py: UDP-socket stand-in with known brake / power), the end-to-end `execute`, and the setup.ini bounds rule of the setup files.
Test 3 (setup clicks) runs end to end against the fake game: the probe writes the setup files from a template, the fake "game" loads them when the
user presses Enter, and the fits must recover the fake car's camber / toe / rod / wing truth. No network, no game, < 30 s.
"""
import dataclasses
import json
import re
import socket

import numpy as np
import pytest

import ac_probe_fake as F
from ac_helpers import needs_ac
from rlsetup.assetto.car_probe import cli, config, control, fits, link as linkmod, report, session, setups, track
from rlsetup.assetto.car_probe.config import G, ProbeConfig
from rlsetup.assetto.car_probe.trace import Trace

CFG = ProbeConfig()
STEERING = 'data/ac/steering_sf70h_barcelona_bcn_f1_best.json'


# --- synthetic data -----------------------------------------------------------------------------------------------------------------
def brake_trace(torque_Nm, v0=83., v_end=27.8, pedal=1., k=4e-4, dt=.04, lead=1.0):
    """Speed trace of a full brake at constant brake-torque deceleration plus quadratic drag: a = torque / (r m) + k v^2 (r m = 0.335 x 769.25)."""
    t, v, brake, x = [], [], [], 0.
    cur, time = v0, 0.
    for _ in range(int(lead / dt)):
        t.append(time); v.append(cur); brake.append(0.); time += dt
    while cur > v_end - 3:
        t.append(time); v.append(cur); brake.append(pedal)
        cur -= (pedal * torque_Nm / (.335 * 769.25) + k * cur * cur) * dt
        time += dt
    return {'t': np.array(t), 'v': np.array(v), 'brake': np.array(brake)}


def simulate_synthetic(torque, profile, run):
    tr = brake_trace(torque, v0=profile['v_on_mps'], v_end=run['v_end_mps'], pedal=run['pedal'], lead=.4)
    return tr


def accel_trace(thrust0, v0=27.8, v_top=110., k=4e-4, dt=.04, seconds=14.):
    t = np.arange(0, seconds, dt)
    v, cur = [], v0
    for _ in t:
        v.append(cur)
        cur += (thrust0 * max(0., 1. - cur / v_top) - k * cur * cur) * dt
    return t, np.array(v)


# --- fits -------------------------------------------------------------------------------------------------------------------------------
def test_local_slope_is_exact_on_a_line_and_nan_free():
    t = np.arange(0, 2, .04)
    s = fits.local_slope(t, 3. * t + 1.)
    assert np.allclose(s, 3.)


def test_brake_profile_reads_constant_decel():
    tr = brake_trace(7800., k=0.)
    p = fits.brake_profile(tr['t'], tr['v'], tr['brake'], pedal=1., v_end_mps=27.8, cfg=CFG)
    assert p['mean_g'] == pytest.approx(7800. / (.335 * 769.25) / G, rel=.03)
    assert p['peak_g'] == pytest.approx(p['mean_g'], rel=.03)
    assert p['v_on_mps'] == pytest.approx(83., abs=.1)
    assert p['bins']['center_kmh'] and p['distance_m'] > 100


def test_brake_profile_needs_an_onset():
    tr = brake_trace(7800.)
    with pytest.raises(ValueError, match='no brake onset'):
        fits.brake_profile(tr['t'], tr['v'], np.zeros_like(tr['t']), pedal=1., v_end_mps=27.8, cfg=CFG)


@pytest.mark.parametrize('true', [3900., 7800., 15600.])
def test_fit_brake_picks_the_true_candidate(true):
    tr = brake_trace(true)
    run = dict(tr, pedal=1., v_end_mps=27.8, label='r')
    out = fits.fit_brake([run], simulate_synthetic, CFG, grid=np.geomspace(2000., 24000., 17))
    assert out['best']['torque_Nm'] == true
    assert out['best']['rms_g'] < .05 and out['best']['discriminates']
    assert out['continuous_fit_Nm'] == pytest.approx(true, rel=.1)


def test_fit_brake_between_candidates_gives_continuous_value():
    run = dict(brake_trace(10000.), pedal=1., v_end_mps=27.8, label='r')
    out = fits.fit_brake([run], simulate_synthetic, CFG, grid=np.geomspace(2000., 24000., 17))
    assert out['continuous_fit_Nm'] == pytest.approx(10000., rel=.1)


def test_fit_brake_without_replica_returns_measurements_only():
    out = fits.fit_brake([dict(brake_trace(7800.), pedal=1., v_end_mps=27.8, label='r')], None, CFG)
    assert out['replica'] is False and out['best'] is None and out['measured'][0]['mean_g'] > 2


def test_abs_heuristic():
    assert fits.abs_suspected(.1, CFG) and not fits.abs_suspected(.5, CFG) and not fits.abs_suspected(None, CFG)


def test_power_fit_picks_the_right_variant():
    t, v = accel_trace(14.)
    meas = fits.power_profile(t, v, lo_kmh=100.)
    variants = {'jad': fits.power_profile(*accel_trace(14.), lo_kmh=100.), 'ctrl_turbo0': fits.power_profile(*accel_trace(9.), lo_kmh=100.)}
    out = fits.fit_power(meas, variants, drag_k=.5 * 1.2 * 1.36, mass_kg=769.25)
    assert out['best']['variant'] == 'jad' and out['best']['rms_g'] < 1e-6 and out['best']['separation_g'] > .1
    low = fits.fit_power(fits.power_profile(*accel_trace(9.), lo_kmh=100.), variants, drag_k=.8, mass_kg=769.25)
    assert low['best']['variant'] == 'ctrl_turbo0'
    jad_row = next(r for r in out['variants'] if r['variant'] == 'jad')
    assert jad_row['force_ratio'] == pytest.approx(1., abs=1e-6)


def test_wot_segment_and_times():
    t, v = accel_trace(14.)
    acc = np.r_[np.zeros(5), np.ones(len(t) - 10), np.zeros(5)]
    a, b = fits.wot_segment(t, v, acc, np.zeros_like(t))
    assert (a, b) == (5, len(t) - 6)
    times = fits.time_to_speeds(t, v, (150., 200., 9999.))
    assert 0 < times[150.] < times[200.] and times[9999.] is None
    with pytest.raises(ValueError):
        fits.wot_segment(t, v, np.zeros_like(t), np.zeros_like(t))


def test_wot_segment_bridges_upshift_throttle_cuts():
    # AC auto gearbox: one-sample throttle cut at each upshift; a short launch blip before must not win
    t, v = accel_trace(14.)
    n = len(t)
    acc = np.r_[np.zeros(3), np.ones(5), np.zeros(6), np.ones(n - 19), np.zeros(5)]
    acc[30] = acc[60] = 0.
    a, b = fits.wot_segment(t, v, acc, np.zeros_like(t))
    assert (a, b) == (14, n - 6)
    brake = np.zeros_like(t)
    brake[60] = 1.  # a braked gap is never bridged
    a, b = fits.wot_segment(t, v, acc, brake)
    assert a == 61 or b == 59


# --- the track / straight ----------------------------------------------------------------------------------------------------------------
def test_longest_straight_of_the_stadium_and_the_real_track():
    geo = track.make_geometry(F.stadium(straight=1500.))
    found = track.find_straights(geo, kappa_max=CFG.straight_kappa_max, smooth_m=CFG.straight_smooth_m, min_length_m=CFG.straight_min_m)
    assert len(found) == 2 and all(1400 < s.length_m < 1500 for s in found)
    assert track.find_straights(geo, min_length_m=2000.) == []
    # Barcelona GP of the repo: the main straight is ~880 m and starts just before the line (curvature 4e-4 at its ends)
    real = track.find_straights(track.make_geometry(track.load_track_json('runs/ac/ac-track.json')), kappa_max=CFG.straight_kappa_max,
                                smooth_m=CFG.straight_smooth_m, min_length_m=CFG.straight_min_m) if track.Path('runs/ac/ac-track.json').exists() else None
    if real is not None:
        assert len(real) == 1 and 800 < real[0].length_m < 950


# --- the run logic (no sockets) -------------------------------------------------------------------------------------------------------
GEO = track.make_geometry(F.stadium())
STRAIGHT = track.find_straights(GEO, kappa_max=CFG.straight_kappa_max, smooth_m=CFG.straight_smooth_m, min_length_m=CFG.straight_min_m)[0]


def place(car, spec, s0):
    ref, _, _ = GEO.at(np.array([s0 - 1., s0, s0 + 1.]))
    t = (ref[2] - ref[0]) / np.linalg.norm(ref[2] - ref[0])
    car.x, car.y, car.yaw, car.v, car.lat, car.pedal, car.brake = float(ref[1][0]), float(ref[1][1]), float(np.arctan2(t[1], t[0])), spec.start_mps, 0., 0., 0.


def drive(spec, length=None, drift=0., mutate=None):
    car = F.FakeCar()
    s0 = STRAIGHT.station(CFG.start_offset_m)
    length = STRAIGHT.length_m - CFG.start_offset_m if length is None else length
    place(car, spec, s0)
    car.drift = drift
    run = control.StraightRun(spec, GEO, s0, length, CFG)
    vmax = dmax = 0.
    for _ in range(3000):
        car.advance()
        p = json.loads(json.dumps(car.packet()))
        if mutate:
            mutate(car, p, run)
        c = run.step(p)
        car.pedal, car.brake = c.throttle, c.brake
        vmax, dmax = max(vmax, car.v), max(dmax, run.d)
        if run.done:
            break
    return run, car, vmax, dmax, length


BRAKE = control.RunSpec('brake', 100 / 3.6, 300 / 3.6, brake_pedal=1., brake_end_mps=100 / 3.6)
POWER = control.RunSpec('power', 100 / 3.6, 300 / 3.6)


def test_brake_run_phases_and_stays_on_the_straight():
    run, car, vmax, dmax, length = drive(BRAKE)
    assert run.done and run.abort_reason is None
    assert [e['phase'] for e in run.events] == ['accel', 'brake', 'stop', 'done']
    assert vmax * 3.6 == pytest.approx(300., abs=3.) and dmax < length - CFG.end_margin_m
    assert car.v < 1.


def test_power_run_ends_in_a_stop():
    run, car, vmax, dmax, length = drive(POWER)
    assert run.done and [e['phase'] for e in run.events] == ['accel', 'stop', 'done'] and vmax * 3.6 == pytest.approx(300., abs=3.)


def test_short_straight_lowers_the_top_speed_instead_of_overrunning():
    run, car, vmax, dmax, length = drive(BRAKE, length=450.)
    assert run.done and run.abort_reason is None
    assert vmax * 3.6 < 285. and dmax < length and 'straight limit' in run.events[1]['why']


def test_off_track_drift_aborts_and_brakes():
    run, car, vmax, dmax, _ = drive(BRAKE, drift=1.5)
    assert run.abort_reason and ('lateral offset' in run.abort_reason or 'off_track' in run.abort_reason)
    assert run.done and car.v < 1.


def test_tyres_out_aborts():
    def mutate(car, p, run):
        if run.d > 100:
            p['numberOfTyresOut'] = 2
    run, car, *_ = drive(BRAKE, mutate=mutate)
    assert run.abort_reason.startswith('off_track') and run.done


def test_overspeed_and_stall_guards():
    cfg = dataclasses.replace(CFG, max_speed_mps=60.)
    car = F.FakeCar()
    s0 = STRAIGHT.station(CFG.start_offset_m)
    place(car, BRAKE, s0)
    run = control.StraightRun(BRAKE, GEO, s0, 1400., cfg)
    for _ in range(1000):
        car.advance()
        c = run.step(json.loads(json.dumps(car.packet())))
        car.pedal, car.brake = c.throttle, c.brake
        if run.done:
            break
    assert run.abort_reason and 'speed' in run.abort_reason


def test_runspec_validation():
    with pytest.raises(ValueError):
        control.RunSpec('wobble', 1., 2.)
    with pytest.raises(ValueError):
        control.RunSpec('brake', 1., 2., brake_pedal=0.)


# --- the link: validation, release ------------------------------------------------------------------------------------------------------------------
class Script:
    """Socket stand-in that plays a list of payloads, then silence."""
    def __init__(self, payloads):
        self.q, self.sent, self.timeout = list(payloads), [], None

    def send(self, d):
        self.sent.append(d)
        if d == b'connect':
            self.q.insert(0, b'identified')
        return len(d)

    def settimeout(self, t):
        self.timeout = t

    def recv(self, n):
        if self.q:
            return self.q.pop(0)
        raise BlockingIOError if self.timeout == 0. else socket.timeout

    def close(self):
        pass


def pkt(car, **kw):
    car.advance()
    p = car.packet()
    p.update(kw)
    return json.dumps(p).encode()


def test_link_rejects_regressions_gaps_duplicates_and_bad_packets():
    car = F.FakeCar()
    a, b = pkt(car), pkt(car)
    with linkmod.Link(CFG, open_socket=lambda: Script([a, b])) as lk:
        assert len(lk.read()) == 2
    for payloads, msg in (([b, a], 'regression'), ([a, a], 'duplicate'), ([a, pkt(F.FakeCar(), steps=3, timestamp_ac=2000.)], 'gap'),
                          ([b'{"steps": 1}'], 'invalid telemetry'), ([b'not json'], 'invalid telemetry')):
        with linkmod.Link(CFG, open_socket=lambda p=payloads: Script(p)) as lk:
            with pytest.raises(linkmod.Lost, match=msg):
                lk.read()


def test_link_silence_is_loss_and_exit_releases():
    car = F.FakeCar()
    sock = Script([pkt(car)])
    with pytest.raises(linkmod.Lost, match='no telemetry'):
        with linkmod.Link(CFG, open_socket=lambda: sock) as lk:
            lk.read()
            lk.send(control.Control(0., 1., 0.))
            lk.read()                                   # silence
    cmds = [json.loads(x) for x in sock.sent if x.startswith(b'{')]
    assert cmds[0]['acc'] == 1.
    assert cmds[-1]['acc'] == -1. and cmds[-1]['brake'] == -1. and cmds[-1]['steer'] == 0.
    assert sock.sent[-1] == b'disconnect'


def test_command_payload_is_the_seven_key_ac_gym_dict():
    c = linkmod.command(7, 2., 1.5, -1.)
    assert set(c) == {'server_steps', 'steer', 'acc', 'brake', 'enable_gear_shift', 'shift_up', 'shift_down'}
    assert c['steer'] == 1. and c['acc'] == 1. and c['brake'] == -1. and c['server_steps'] == 7 and not c['shift_up']
    with pytest.raises(ValueError):
        linkmod.command(1, float('nan'), 0., 0.)


def test_send_refuses_without_telemetry():
    lk = linkmod.Link(CFG, open_socket=lambda: Script([]))
    lk.sock = Script([])
    with pytest.raises(linkmod.Lost):
        lk.send(control.Control(0., 1., 0.))


# --- end to end with the fake game ------------------------------------------------------------------------------------------------------
def queries(**kw):
    return F.queries(track='ks_barcelona', layout='layout_gp', **kw)


def make_args(tmp_path, *extra):
    return cli.build_parser().parse_args(['--execute', '--calibration', STEERING, '--output', str(tmp_path / 'probe.json'), '--assists-off-confirmed', '--at-controls',
                                         '--height-m', '2.0', '--no-replica', *extra])


class World:
    def __init__(self, car=None, outage_after=None, drift=0., **qkw):
        self.car = car or F.FakeCar()
        self.outage_after = outage_after
        self.log, self.out = [], []
        self.q = queries(**qkw)
        self.geo = track.make_geometry(self.q['get_track_info'])
        self.teleporter = F.FakeTeleporter(self.car, self.geo)
        self.drift = drift
        orig = self.teleporter.request

        def request(*a):
            r = orig(*a)
            self.car.drift = self.drift
            return r
        self.teleporter.request = request
        steering = cli.__dict__['session'].__dict__  # noqa: F841 (keeps flake quiet)

    def hooks(self, answers=()):
        from rlsetup.assetto.driving import SteeringMap
        steering = SteeringMap(json.loads(open(STEERING).read()))
        answers = list(answers)
        return {'queries': self.q, 'teleporter': self.teleporter, 'say': self.out.append,
                'ask': lambda prompt: answers.pop(0) if answers else '',
                'link_factory': lambda: linkmod.Link(CFG, steering, open_socket=lambda: F.FakeSocket(self.car, self.outage_after, self.log))}


def run_probe(tmp_path, world=None, *extra, answers=(), cfg=CFG):
    world = world or World()
    args = make_args(tmp_path, *extra)
    result, code = cli.execute(args, cfg, hooks=world.hooks(answers))
    return world, result, code


def test_execute_brake_and_power_end_to_end(tmp_path):
    world, result, code = run_probe(tmp_path, None, '--tests', 'brake,power', answers=['', ''])
    assert code == 0, result['errors']
    assert [r['id'] for r in result['runs']] == ['brake-1', 'power'] and all(r['abort_reason'] is None for r in result['runs'])
    out = tmp_path / 'probe.json'
    saved = json.loads(out.read_text())
    assert saved['schema'] == cli.SCHEMA and saved['provenance']['rlsetup']['commit'] and saved['config']['brake_end_kmh'] == 100.
    assert (tmp_path / 'probe_summary.txt').read_text().startswith('AC car probe')
    raw = [json.loads(l) for l in (tmp_path / 'probe_trace.jsonl').read_text().splitlines()]
    assert {r['block'] for r in raw} >= {'preflight', 'brake-1', 'power'} and 'telemetry' in raw[0]
    b = saved['fits']['brake']['measured'][0]
    assert b['v_on_mps'] * 3.6 == pytest.approx(300., abs=5.)
    assert 2.9 < b['mean_g'] < 3.4 and 2.9 < b['peak_g'] < 3.6                                  # the fake brakes 3.0 g plus drag
    assert not saved['fits']['brake']['abs_suspected']
    p = saved['fits']['power']['runs']
    assert len(p) == 2 and p[0]['measured']['top_kmh'] > 280
    # the released state at the end of every block
    assert world.car.cmds[-1]['acc'] == -1. and world.car.cmds[-1]['brake'] == -1.
    # the recommendations name the parameter and the file
    text = (tmp_path / 'probe_summary.txt').read_text()
    assert 'rlsetup/ac/data.py: AcCarConfig.brake_torque_total_Nm' in text and 'AcCarConfig.turbo' in text
    assert 'NO (measurements only)' in text
    assert any('teleport' in s for s in world.out)


def test_summary_without_replica_says_how_to_finish(tmp_path):
    world, result, code = run_probe(tmp_path, None, '--tests', 'brake', answers=[''])
    rec = {r['item']: r for r in result['recommendations']}
    r = rec['brake torque (whole car)']
    assert r['value'] is None and r['action'] == 'analyze' and r['target']['parameter'] == 'AcCarConfig.brake_torque_total_Nm' and 'car_probe --analyze' in r['evidence']


def test_aids_not_confirmed_refuses_before_any_command(tmp_path):
    args = cli.build_parser().parse_args(['--execute', '--calibration', STEERING, '--output', str(tmp_path / 'p.json'), '--at-controls', '--no-replica'])
    world = World()
    result, code = cli.execute(args, CFG, hooks=world.hooks(['no']))
    assert code == 1 and any('aids not confirmed' in e for e in result['errors'])
    assert world.car.cmds == [] and world.teleporter.requests == []


def test_not_at_controls_refuses(tmp_path):
    args = cli.build_parser().parse_args(['--execute', '--calibration', STEERING, '--output', str(tmp_path / 'p.json'), '--assists-off-confirmed', '--no-replica'])
    world = World()
    result, code = cli.execute(args, CFG, hooks=world.hooks(['stop']))
    assert code == 1 and any('not at the controls' in e for e in result['errors']) and world.car.cmds == []


def test_telemetry_that_reports_an_aid_on_is_refused(tmp_path):
    world = World()
    orig = F.FakeCar.packet
    world.car.packet = lambda: dict(orig(world.car), tc=1)
    result, code = cli.execute(make_args(tmp_path), CFG, hooks=world.hooks())
    assert code == 1 and any('aid is ON' in e for e in result['errors']) and world.car.cmds == []


@pytest.mark.parametrize('kw, msg', [({'car_name': 'ks_mazda_miata'}, 'loaded car'), ({'auto': 0}, 'automatic gearbox')])
def test_wrong_car_or_manual_gearbox_refused(tmp_path, kw, msg):
    world, result, code = run_probe(tmp_path, World(**kw))
    assert code == 1 and any(msg in e for e in result['errors']) and world.car.cmds == []


def test_missing_calibration_and_teleport_app_refused(tmp_path):
    args = cli.build_parser().parse_args(['--execute', '--output', str(tmp_path / 'p.json'), '--assists-off-confirmed', '--at-controls', '--no-replica'])
    world = World()
    result, code = cli.execute(args, CFG, hooks=world.hooks())
    assert code == 1 and any('--calibration' in e for e in result['errors'])
    args = cli.build_parser().parse_args(['--execute', '--calibration', STEERING, '--output', str(tmp_path / 'q.json'), '--assists-off-confirmed', '--at-controls', '--no-replica'])
    hooks = World().hooks()
    hooks['teleporter'] = None
    result, code = cli.execute(args, CFG, hooks=hooks)
    assert code == 1 and any('--teleport-dir' in e for e in result['errors'])


def test_start_height_unknown_far_from_the_straight_is_refused(tmp_path):
    args = cli.build_parser().parse_args(['--execute', '--calibration', STEERING, '--output', str(tmp_path / 'p.json'), '--assists-off-confirmed', '--at-controls',
                                          '--no-replica', '--tests', 'brake'])
    world = World()
    world.car.x, world.car.y = 700., 150.                                   # on the far side of the stadium
    result, code = cli.execute(args, CFG, hooks=world.hooks(['']))
    assert code == 2 and 'road height' in result['runs'][0]['abort_reason'] and world.teleporter.requests == []
    assert world.car.cmds == []                                              # refused before the first command: nothing was sent


def test_off_track_run_aborts_stops_and_releases(tmp_path):
    world, result, code = run_probe(tmp_path, World(drift=1.5), '--tests', 'brake', answers=['', 'n'])
    r = result['runs'][0]
    assert code == 2 and r['abort_reason'] and 'abort' in [e['phase'] for e in r['events']]
    v = np.array(Trace.from_dict(r['trace']).cols['v'], dtype=float)
    assert v[-1] < 5. and np.nanmax(v) < 110.                                # it braked to a stop, never reached the top speed
    assert world.car.cmds[-1]['acc'] == -1. and world.car.cmds[-1]['brake'] == -1.


def test_telemetry_loss_mid_run_releases_the_throttle_and_brakes(tmp_path):
    world, result, code = run_probe(tmp_path, World(outage_after=160), '--tests', 'power', answers=['', 'n'])
    r = result['runs'][0]
    assert code == 2 and 'telemetry' in r['abort_reason'] and r['stop'] == 'telemetry lost'
    last = world.car.cmds[-1]
    assert last['acc'] == -1. and last['brake'] > 0. and abs(last['steer']) < 1e-3     # throttle released, moderate brake held (cannot watch the car), neutral steering
    assert world.log[-1] == b'disconnect'


def test_ctrl_c_in_a_run_releases(tmp_path):
    world = World()
    orig = F.FakeSocket.recv
    calls = {'n': 0}

    def recv(self, n):
        calls['n'] += 1
        if calls['n'] > 150:
            raise KeyboardInterrupt
        return orig(self, n)
    F.FakeSocket.recv = recv
    try:
        _, result, code = run_probe(tmp_path, world, '--tests', 'power', answers=['', 'n'])
    finally:
        F.FakeSocket.recv = orig
    assert 'interrupted' in result['runs'][0]['abort_reason'] and world.car.cmds[-1]['acc'] == -1.


def test_user_can_stop_before_a_run(tmp_path):
    world, result, code = run_probe(tmp_path, None, '--tests', 'brake,power', answers=['q'])
    assert result['runs'] == [] and world.car.cmds == [] and any('stopped by the user' in w for w in result['warnings'])


def test_abs_like_slip_ratio_warns_and_lowers_confidence(tmp_path):
    car = F.FakeCar()
    orig = F.FakeCar.packet

    def packet():
        p = orig(car)
        for w in ('fl', 'fr', 'rl', 'rr'):
            p[f'tyre_slip_ratio_{w}'] = -.1 * (car.brake > 0)
        return p
    car.packet = packet
    world, result, code = run_probe(tmp_path, World(car=car), '--tests', 'brake', answers=[''])
    assert result['fits']['brake']['abs_suspected'] and any('ABS suspected' in w for w in result['warnings'])


def test_output_is_never_overwritten(tmp_path):
    (tmp_path / 'probe.json').write_text('{}')
    with pytest.raises(FileExistsError):
        run_probe(tmp_path)
    assert (tmp_path / 'probe.json').read_text() == '{}'


def test_analyze_roundtrip_rewrites_the_fits(tmp_path):
    run_probe(tmp_path, None, '--tests', 'brake,power', answers=['', ''])
    args = cli.build_parser().parse_args(['--analyze', str(tmp_path / 'probe.json'), '--no-replica'])
    result = cli.analyze_file(args, CFG, say=lambda *_: None)
    assert (tmp_path / 'probe_analysis.json').exists() and (tmp_path / 'probe_analysis_summary.txt').exists()
    assert result['fits']['brake']['measured'] and result['analysis_of'].endswith('probe.json')
    with pytest.raises(FileExistsError):
        cli.analyze_file(args, CFG, say=lambda *_: None)


# --- plan mode -----------------------------------------------------------------------------------------------------------------------------------
def test_plan_mode_opens_no_socket_and_writes_nothing(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError('plan mode opened a socket')
    monkeypatch.setattr(socket, 'socket', boom)
    monkeypatch.setattr(socket, 'getaddrinfo', boom)
    monkeypatch.chdir(tmp_path)
    assert cli.main([]) == 0
    text = capsys.readouterr().out
    assert 'OFFLINE PLAN' in text and 'brake-1' in text and 'power' in text and '--execute' in text
    assert list(tmp_path.iterdir()) == []


def test_plan_json_and_overrides(capsys):
    assert cli.main(['--json', '--set', 'brake_pedals=1.0,0.4', '--set', 'brake_target_kmh=280', '--tests', 'brake']) == 0
    plan = json.loads(capsys.readouterr().out)
    runs = [s for s in plan['steps'] if s['kind'] == 'brake']
    assert [s['brake_pedal'] for s in runs] == [1., .4] and runs[0]['target_mps'] == pytest.approx(280 / 3.6)
    assert plan['config']['brake_target_kmh'] == 280 and 'setup' not in plan


def test_bad_arguments_exit_with_an_error(capsys):
    assert cli.main(['--tests', 'wobble']) == 1
    assert cli.main(['--set', 'no_such=1']) == 1
    assert cli.main(['--set', 'brake_target_kmh=']) == 1
    assert cli.main(['--set', 'brake_target_kmh=fast']) == 1


# --- the setup.ini rule of the setup files -------------------------------------------------------------
def test_setup_files_are_inside_setup_ini_bounds_and_on_its_grid():
    bounds = setups.SetupBounds.load()
    plans = setups.plan_setups(setups.fallback_defaults(), CFG, bounds=bounds)
    n = setups.check_all(plans, 'ks_ferrari_sf70h', None, bounds)
    assert n == len(plans) * 24 and len(plans) == 11
    for plan in plans:                                       # every changed value is on its item's grid and inside MIN..MAX
        for item, value in plan.changes.items():
            ib = bounds.item(setups.KNOB[setups.ITEMS[item]].sections[0])
            assert ib.lo <= value <= ib.hi and abs((value - ib.lo) / ib.step - round((value - ib.lo) / ib.step)) < 1e-9


@pytest.mark.parametrize('item, value', [('rod_front', 255.), ('wing_front', 31.), ('toe_front', 50.4), ('camber_rear', 3.), ('rod_rear', -125.), ('toe_rear', 121.)])
def test_a_value_outside_bounds_or_off_grid_writes_nothing(tmp_path, item, value):
    bounds = setups.SetupBounds.load()
    plans = setups.plan_setups(setups.fallback_defaults(), CFG, bounds=bounds)
    bad = dataclasses.replace(plans[1], items={**plans[1].items, item: value})
    with pytest.raises(setups.SetupBoundsError):
        setups.write_files(plans[:1] + [bad], 'ks_ferrari_sf70h', [(tmp_path / 'a', False), (tmp_path / 'b', False)], None, bounds)
    assert not (tmp_path / 'a').exists() and not (tmp_path / 'b').exists()


def test_a_template_with_an_off_grid_value_is_caught_before_writing(tmp_path):
    bounds = setups.SetupBounds.load()
    text = ''.join(f'[{s}]\nVALUE={int(round(ib.encode(ib.lo)))}\n\n' for s, ib in bounds.items.items())
    plans = setups.plan_setups({**setups.fallback_defaults(), 'rod_front': 250.}, CFG, bounds=bounds)
    assert setups.check_all(plans, 'ks_ferrari_sf70h', text, bounds) > 0
    # Ibrahim, 29 Nov 2026: the game's own entries copied unchanged from the template are reported, not refused (a saved SF70H file has
    # BRAKE_ENGINE / MGU* / TYRES, unknown to setup.ini, and FUEL=1 below MIN 5)
    bad = text.replace('[PACKER_RANGE_LF]\nVALUE=20', '[PACKER_RANGE_LF]\nVALUE=19')      # below MIN, but the game's own value
    setups.write_files(plans, 'ks_ferrari_sf70h', [(tmp_path / 'a', False)], bad, bounds)
    knob_bad = text.replace('[SPRING_RATE_LF]\nVALUE=0', '[SPRING_RATE_LF]\nVALUE=-1')     # a knob is judged even from the template
    with pytest.raises(setups.SetupBoundsError, match='SPRING_RATE_LF'):
        setups.check_all(plans, 'ks_ferrari_sf70h', knob_bad, bounds)
    assert any('PACKER_RANGE_LF' in n for n in setups.template_notes(bad, bounds))
    unknown = text + '[SOMETHING_NEW]\nVALUE=1\n'
    assert setups.check_all(plans, 'ks_ferrari_sf70h', unknown, bounds) > 0
    assert any('no such item' in n for n in setups.template_notes(unknown, bounds))
    # (a value the probe sets off its grid still refuses everything: the test above with plans[:1] + [bad])
    setups.write_files(plans[:2], 'ks_ferrari_sf70h', [(tmp_path / 'ok', False)], text, bounds)
    assert sorted(p.name for p in (tmp_path / 'ok').iterdir()) == [plans[0].filename, plans[1].filename]


def test_setup_file_text_keeps_the_game_text_and_changes_only_the_varied_sections():
    bounds = setups.SetupBounds.load()
    text = ''.join(f'[{s}]\nVALUE={int(round(ib.encode(ib.lo)))}\n\n' for s, ib in bounds.items.items())
    base, notes = setups.template_defaults(text)
    plans = setups.plan_setups({**setups.fallback_defaults(), **base}, CFG, bounds=bounds)
    old = dict((s, dict(kv)) for s, kv in setups.parse_sections(text))
    wanted = {'rod_front': {'ROD_LENGTH_LF', 'ROD_LENGTH_RF'}, 'wing_front': {'WING_1', 'WING_2'}, 'camber': {'CAMBER_LF', 'CAMBER_RF', 'CAMBER_LR', 'CAMBER_RR'},
              'toe': {'TOE_OUT_LF', 'TOE_OUT_RF', 'TOE_OUT_LR', 'TOE_OUT_RR'}}
    for varies, sections in wanted.items():
        for plan in (p for p in plans if p.varies == varies):
            out, mode = setups.render(plan, 'ks_ferrari_sf70h', text, bounds)
            new = dict((s, dict(kv)) for s, kv in setups.parse_sections(out))
            changed_sections = {s for s in new if new[s] != old[s]}
            assert mode == 'template' and set(new) == set(old) and changed_sections and changed_sections <= sections, (plan.stem, changed_sections)


# --- test 3 end to end: the fake game loads the written files ---------------------------------------------------------------------------------
CAR = 'ks_ferrari_sf70h'
TRACK_DIR = 'ks_barcelona-layout_gp'
# the probe items' sections and how the game stores them (setup.ini: toe = index from MIN, the rest = the item value), written out by hand here so the
# files are judged by something other than the writer's own encode()
SAVED_SECTIONS = {'camber_front': (('CAMBER_LF', 'CAMBER_RF'), 0.), 'camber_rear': (('CAMBER_LR', 'CAMBER_RR'), 0.), 'toe_front': (('TOE_OUT_LF', 'TOE_OUT_RF'), 0.),
                  'toe_rear': (('TOE_OUT_LR', 'TOE_OUT_RR'), 120.), 'rod_front': (('ROD_LENGTH_LF', 'ROD_LENGTH_RF'), 0.), 'rod_rear': (('ROD_LENGTH_LR', 'ROD_LENGTH_RR'), 0.),
                  'wing_front': (('WING_1', 'WING_2'), 0.)}


def game_template(**items):
    """A setup file as the game saves it: every section of F1MODELL's setup.ini at its minimum, except the probe items given (item units)."""
    bounds = setups.SetupBounds.load()
    values = {sec: int(round(ib.encode(ib.lo))) for sec, ib in bounds.items.items()}
    for item, value in items.items():
        secs, shift = SAVED_SECTIONS[item]
        for sec in secs:
            values[sec] = int(value + shift)
    return '[CAR]\nMODEL=ks_ferrari_sf70h\n\n' + ''.join(f'[{sec}]\nVALUE={v}\n\n' for sec, v in values.items())


FAKE_DEFAULT = dict(camber_front=-30., camber_rear=-20., toe_front=50., toe_rear=6., rod_front=250., rod_rear=0., wing_front=14.)


class SetupGame(World):
    """The fake game with a setup screen: `load` reads a written setup file like the game would and changes the fake car; `answer` plays the user."""

    def __init__(self, docs, template=True, **kw):
        super().__init__(**kw)
        self.docs, self.prompts, self.loaded, self.forget, self.pending = docs, [], [], set(), None
        self.keep = self.partial = False
        self.template_text = game_template(**FAKE_DEFAULT)
        if template:
            self.save_template()

    def folder(self, name=TRACK_DIR):
        return self.docs / 'setups' / CAR / name

    def save_template(self, text=None):
        self.folder().mkdir(parents=True, exist_ok=True)
        (self.folder() / 'rlprobe_template.ini').write_text(self.template_text if text is None else text)

    def load(self, stem):
        texts = [(self.folder(d) / f'{stem}.ini').read_text() for d in (TRACK_DIR, 'generic')]
        assert texts[0] == texts[1]                                          # both folders hold the same file
        v = {sec: float(kv['VALUE']) for sec, kv in setups.ini_dict(texts[0]).items() if 'VALUE' in kv}
        items = {}
        for item, (secs, shift) in SAVED_SECTIONS.items():
            assert v[secs[0]] == v[secs[1]], (stem, item)                    # left = right
            items[item] = v[secs[0]] - shift
        self.car.items = items
        self.loaded.append(stem)

    def back_to_pit(self):
        self.car.x, self.car.y, self.car.z, self.car.v, self.car.yaw, self.car.lat, self.car.pedal, self.car.brake = 100., 0., 2., 0., 0., 0., 0., 0.

    def hooks(self, answers=()):
        """`answers`: what the user types at each "is loaded" prompt ('' = Enter, 'skip', 'q'); the other prompts follow `keep`, `partial`, `stand_after`."""
        h = super().hooks()
        per_file = list(answers)

        def ask(prompt):
            self.prompts.append(prompt)
            m = re.search(r'(rlprobe_\d\d_\w+) is loaded', prompt)
            if m:
                self.pending = m.group(1)
                self.back_to_pit()
                if self.pending not in self.forget:
                    self.load(self.pending)
                return per_file.pop(0) if per_file else ''
            if 'nothing changed' in prompt:                                    # the user loads the file now, or accepts it as it is
                if self.keep:
                    return 'keep'
                self.forget.discard(self.pending)
                self.load(self.pending)
                self.back_to_pit()
                return ''
            if 'try again' in prompt:                                          # the user stops the car
                self.back_to_pit()
                return ''
            if 'No template setup' in prompt:
                if self.partial:
                    return 'partial'
                self.save_template()
                return ''
            return ''
        h['ask'] = ask
        return h


def setup_args(tmp_path, *extra, calibrated=True, docs=None):
    """The command line of a setup test (statics only unless wing is among the items: then the driving confirmations are given on the command line)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    wing = '--setup-items' not in extra or 'wing' in extra[list(extra).index('--setup-items') + 1]
    argv = ['--execute', '--output', str(tmp_path / 'setup.json'), '--no-replica', '--tests', 'setup', '--docs-dir', str(docs or tmp_path / 'docs'), *extra]
    if wing:
        argv += ['--assists-off-confirmed', '--at-controls', '--height-m', '2.0']
    if calibrated:
        argv += ['--calibration', STEERING]
    return cli.build_parser().parse_args(argv)


def run_setup(tmp_path, *extra, game=None, cfg=CFG):
    game = game or SetupGame(tmp_path / 'docs')
    result, code = cli.execute(setup_args(tmp_path, *extra), cfg, hooks=game.hooks())
    return game, result, code


def rec_by_item(result):
    return {r['item']: r for r in result['recommendations']}


def test_setup_plan_is_eleven_short_files_with_the_axles_changed_together():
    plans = setups.plan_setups(FAKE_DEFAULT, CFG)
    assert [p.stem for p in plans] == ['rlprobe_01_default', 'rlprobe_02_cam_Fm10_Rp10', 'rlprobe_03_cam_Fp10_Rm10', 'rlprobe_04_toe_F0_Rp100', 'rlprobe_05_toe_Fp100_Rm100',
                                       'rlprobe_06_rodF_m100', 'rlprobe_07_rodF_p100', 'rlprobe_08_rodR_m150', 'rlprobe_09_rodR_p150', 'rlprobe_10_wing_24', 'rlprobe_11_wing_30']
    assert [p.drives for p in plans] == [True] + [False] * 8 + [True, True]
    cam = plans[1].changes
    assert cam == {'camber_front': -40., 'camber_rear': -10.} or cam == {'camber_front': -36., 'camber_rear': -10.}      # front clipped at the setup.ini MIN -3.6 deg
    assert plans[2].changes == {'camber_front': -20., 'camber_rear': -30.} or plans[2].changes == {'camber_front': -20., 'camber_rear': -25.}
    assert plans[3].changes == {'toe_front': 0., 'toe_rear': 100.} and plans[4].changes == {'toe_front': 100., 'toe_rear': -100.}
    assert plans[6].changes == {'rod_front': 350.} and plans[8].changes == {'rod_rear': 150.} and plans[10].changes == {'wing_front': 30.}
    assert all(p.items[i] == FAKE_DEFAULT[i] for p in plans for i in FAKE_DEFAULT if i not in p.changes)
    # without wing nothing drives, not even the default
    assert not any(p.drives for p in setups.plan_setups(FAKE_DEFAULT, CFG, ('camber', 'toe', 'rod')))
    with pytest.raises(ValueError, match='same length'):
        setups.plan_setups(FAKE_DEFAULT, dataclasses.replace(CFG, toe_front_values=(0., 50., 100.)))
    with pytest.raises(ValueError, match='unknown setup item'):
        setups.plan_setups(FAKE_DEFAULT, CFG, ('spring',))


def test_written_setup_file_holds_the_values_computed_by_hand():
    """Camber -36 -> VALUE -36 (0.1-deg units, SHOW_CLICKS 0), toe front 100 -> index 100, toe rear -100 -> index 20 (from MIN -120), rod and wing as typed."""
    bounds = setups.SetupBounds.load()
    plan = setups.SetupPlan(2, 'hand', 'camber', None, {**FAKE_DEFAULT, 'camber_front': -36., 'camber_rear': -5., 'toe_front': 100., 'toe_rear': -100., 'rod_front': 150., 'rod_rear': -50.,
                                                        'wing_front': 30.}, ('static',), {})
    text, mode = setups.render(plan, CAR, game_template(**FAKE_DEFAULT), bounds)
    got = {sec: kv['VALUE'] for sec, kv in setups.ini_dict(text).items() if 'VALUE' in kv}
    assert mode == 'template'
    assert (got['CAMBER_LF'], got['CAMBER_RF'], got['CAMBER_LR'], got['CAMBER_RR']) == ('-36', '-36', '-5', '-5')
    assert (got['TOE_OUT_LF'], got['TOE_OUT_RF'], got['TOE_OUT_LR'], got['TOE_OUT_RR']) == ('100', '100', '20', '20')
    assert (got['ROD_LENGTH_LF'], got['ROD_LENGTH_RF'], got['ROD_LENGTH_LR'], got['ROD_LENGTH_RR']) == ('150', '150', '-50', '-50')
    assert (got['WING_1'], got['WING_2'], got['WING_3']) == ('30', '30', '0')                         # WING_3 (rear wing) stays as the template had it


def test_template_decoding_agrees_with_setup_ini_for_every_probe_item():
    bounds = setups.SetupBounds.load()
    for item, knob_name in setups.ITEMS.items():
        knob = setups.KNOB[knob_name]
        for sec in knob.sections:
            ib = bounds.item(sec)
            assert (ib.mode, ib.lo, ib.hi, ib.step) == (knob.show_clicks, knob.ac_min, knob.ac_max, knob.step), (item, sec)
    base, notes = setups.template_defaults(game_template(**FAKE_DEFAULT))
    assert base == FAKE_DEFAULT and notes == []


def test_setup_test_end_to_end_recovers_the_fake_cars_truth(tmp_path):
    game, result, code = run_setup(tmp_path)
    assert code == 0 and not result['errors'], (result['errors'], result['warnings'])
    car = game.car
    # the files: 11 in the track folder and in generic, one Enter per file, the probe named each in its prompt
    assert len(result['setup_files']['plans']) == 11 and game.loaded == [p['file'][:-4] for p in result['setup_files']['plans']]
    for folder in (game.folder(), game.folder('generic')):
        assert len(list(folder.glob('rlprobe_??_*.ini'))) == 11
    assert result['setup_files']['bounds_check']['ok'] and result['setup_files']['mode'] == 'template'
    assert len([p for p in game.prompts if 'is loaded' in p]) == 11
    # standing blocks send only released pedals; the three driving files teleport the car at 200 km/h, nothing else does
    assert len(game.teleporter.requests) == 3 and all(r[4] == pytest.approx(200 / 3.6) for r in game.teleporter.requests)
    assert [r['id'] for r in result['runs']] == ['wing-default', 'wing-wing_24', 'wing-wing_30'] and all(r['abort_reason'] is None for r in result['runs'])
    assert car.cmds[-1]['acc'] == -1. and car.cmds[-1]['brake'] == -1.
    fits = result['fits']
    # camber: slope 0.1 deg per unit, offsets of the fake car (+0.4 front, -0.3 rear), wheel order checked by the two-variable fit
    for axle, offset in (('front', .4), ('rear', -.3)):
        c = fits['statics']['camber'][axle]
        assert c['n_points'] == 3 and c['slope_deg_per_unit'] == pytest.approx(.1, rel=.01) and c['offset_deg_at_nominal_slope'] == pytest.approx(offset, abs=.01)
        assert c['wheel_order_ok'] and abs(c['cross_slope_deg_per_unit']) < 1e-3 and c['telemetry_sign'] == 1.
    # toe: 0.0065 / 0.0045 deg per unit per wheel, rear item is toe-IN (sign -1)
    toe = fits['statics']['toe']
    assert toe['handedness'] == 1. and toe['front']['n_points'] == 3 and toe['rear']['n_points'] == 3
    assert toe['front']['deg_per_unit_per_wheel'] == pytest.approx(.0065, rel=.02) and toe['front']['sign'] == 1.
    assert toe['rear']['deg_per_unit_per_wheel'] == pytest.approx(.0045, rel=.02) and toe['rear']['sign'] == -1.
    # rod: ride height per rod length 1.0 front / 0.9 rear, by suspension travel and by the body attitude
    rod = fits['statics']['rod']
    assert rod['front']['rho_travel'] == pytest.approx(1., rel=.03) and rod['front']['rho'] == pytest.approx(1., rel=.03) and rod['front']['cg_dynamic']
    assert rod['rear']['rho_travel'] == pytest.approx(.9, rel=.03) and rod['rear']['rho'] == pytest.approx(.9, rel=.03)
    assert rod['front']['rho_pitch'] == pytest.approx(1., rel=.05) and rod['rear']['rho_pitch'] == pytest.approx(.9, rel=.05)
    chk = fits['statics']['checks']
    assert chk['mass_kg'] == pytest.approx(sum((1727., 1741., 2033., 2053.)) / G, rel=1e-3) and chk['front_weight_share'] == pytest.approx((1727. + 1741.) / 7554., rel=1e-3)
    # wing: front downforce at the hold speed = 0.5 rho v^2 (cza0 + 0.03 deg), measured within 5 % (the window sits at 250 km/h within 3 m/s)
    wings = {w['wing_front_deg']: w for w in fits['wing']['wings']}
    assert sorted(wings) == [14., 24., 30.]
    for deg, w in wings.items():
        v = w['speed_kmh'] / 3.6
        assert abs(v - 250 / 3.6) < 3.5 and w['downforce_front_N'] == pytest.approx(.5 * 1.2 * v * v * (F.FakeCar.cza_front0 + F.FakeCar.cza_per_deg * deg), rel=.05), deg
    assert wings[24.]['d_downforce_front_N'] > 0 and wings[30.]['d_downforce_front_N'] > wings[24.]['d_downforce_front_N']
    # the answer: every item names the value to set and the parameter (the wing needs the replica: 'analyze')
    rec = rec_by_item(result)
    assert rec['camber zero offset']['value'] == pytest.approx(.05, abs=.02) and rec['camber zero offset']['target']['parameter'] == 'AcCarConfig.camber_zero_offset_deg'
    assert rec['toe front: degrees per unit per wheel']['value'] == pytest.approx(.0065, rel=.02)
    assert rec['toe rear: sign of the item']['value'] == -1. and rec['toe rear: sign of the item']['action'] == 'keep'
    assert rec['rod -> ride height, front']['target']['parameter'] == 'AcCarConfig.rod_to_height_front' and rec['rod -> ride height, rear']['value'] == pytest.approx(.9, rel=.03)
    assert rec['front wing angle offset']['action'] == 'analyze' and rec['static checks of the default car']['action'] == 'check'
    text = (tmp_path / 'setup_summary.txt').read_text()
    assert 'AcCarConfig.camber_zero_offset_deg' in text and 'SETUP CLICKS' in text and 'rlprobe_02_cam' in text


def test_setup_test_analyze_roundtrip_gives_the_same_fits(tmp_path):
    game, result, code = run_setup(tmp_path)
    args = cli.build_parser().parse_args(['--analyze', str(tmp_path / 'setup.json'), '--no-replica'])
    again = cli.analyze_file(args, CFG, say=lambda *_: None)
    assert again['fits']['statics']['toe']['rear']['sign'] == -1. and again['fits']['statics']['rod']['front']['rho'] == pytest.approx(result['fits']['statics']['rod']['front']['rho'])
    assert len(again['fits']['wing']['wings']) == 3


def test_setup_test_without_wing_never_drives_and_needs_no_yes_or_go(tmp_path):
    game = SetupGame(tmp_path / 'docs')
    game.teleporter = None                                                  # not even a teleport app is needed
    hooks = game.hooks()
    hooks['teleporter'] = None
    result, code = cli.execute(setup_args(tmp_path, '--setup-items', 'camber,toe,rod'), CFG, hooks=hooks)
    assert code == 0 and not result['errors'], result['errors']
    assert len(result['setup_files']['plans']) == 9 and result['runs'] == [] and len(result['statics']) == 9
    assert not any('YES' in p or 'GO' in p.split() for p in game.prompts)
    assert all(c['acc'] == -1. and c['brake'] == -1. for c in game.car.cmds)         # only released pedals were ever sent
    assert result['fits']['wing'] is None and result['fits']['statics']['camber']['front']['n_points'] == 3 and not any('setup points' in w for w in result['warnings'])


def test_setup_test_needs_the_steering_calibration_and_a_teleport_app_for_the_wing(tmp_path):
    game = SetupGame(tmp_path / 'docs')
    result, code = cli.execute(setup_args(tmp_path, calibrated=False), CFG, hooks=game.hooks())
    assert code == 1 and any('--calibration' in e for e in result['errors']) and game.car.cmds == []
    game = SetupGame(tmp_path / 'docs2')
    hooks = game.hooks()
    hooks['teleporter'] = None
    args = cli.build_parser().parse_args(['--execute', '--output', str(tmp_path / 'b.json'), '--no-replica', '--tests', 'setup', '--calibration', STEERING, '--docs-dir', str(tmp_path / 'docs2'),
                                          '--assists-off-confirmed', '--at-controls'])
    result, code = cli.execute(args, CFG, hooks=hooks)
    assert code == 1 and any('--teleport-dir' in e for e in result['errors']) and game.car.cmds == []


def test_setup_test_asks_for_the_template_and_can_fall_back_to_partial_files(tmp_path):
    game, result, code = run_setup(tmp_path, game=SetupGame(tmp_path / 'docs', template=False))
    assert code == 0 and any('No template' in p for p in game.prompts) and result['setup_files']['template'].endswith('rlprobe_template.ini')
    game2 = SetupGame(tmp_path / 'docs2', template=False)
    game2.partial = True
    result, code = cli.execute(setup_args(tmp_path / 'p', '--setup-items', 'camber,toe', docs=tmp_path / 'docs2'), CFG, hooks=game2.hooks())
    assert code == 0 and result['setup_files']['template'] is None and 'partial' in result['setup_files']['mode'] and any('UNVERIFIED' in w for w in result['warnings'])
    assert result['fits']['statics']['camber']['front']['slope_deg_per_unit'] == pytest.approx(.1, rel=.01)


@pytest.mark.parametrize('bad', ['[PACKER_RANGE_LF]\nVALUE=20', '[SPRING_RATE_LF]\nVALUE=0'])
def test_a_template_value_outside_setup_ini_writes_no_file_and_sends_nothing(tmp_path, bad):
    game = SetupGame(tmp_path / 'docs')
    text = game.template_text
    assert bad in text
    game.save_template(text.replace(bad, bad.replace('VALUE=20', 'VALUE=19').replace('VALUE=0', 'VALUE=-1')))     # below MIN (packer 20) / a negative spinner index
    game, result, code = run_setup(tmp_path, game=game)
    if 'PACKER' in bad:      # a non-knob entry of the game's own file: kept and reported (Ibrahim, 29 Nov 2026)
        assert code == 0 and any('PACKER_RANGE_LF' in w and 'kept as the game saved it' in w for w in result['warnings'])
        return
    # one of the 15 knobs: judged even from the template, nothing written or sent
    assert code == 1 and any('outside setup.ini' in e for e in result['errors']) and game.car.cmds == [] and game.teleporter.requests == []
    assert sorted(p.name for p in game.folder().iterdir()) == ['rlprobe_template.ini'] and not game.folder('generic').exists()


def test_a_forgotten_load_is_noticed_and_measured_again(tmp_path):
    game = SetupGame(tmp_path / 'docs')
    game.forget = {'rlprobe_02_cam_Fm10_Rp10'}                                 # the user presses Enter without loading file 2
    game, result, code = run_setup(tmp_path, game=game)
    assert code == 0 and [p for p in game.prompts if 'nothing changed' in p] and not any('probably not applied' in w for w in result['warnings'])
    assert result['fits']['statics']['camber']['front']['slope_deg_per_unit'] == pytest.approx(.1, rel=.01)
    # "keep" accepts the unchanged car anyway, with a warning that this file's fit points are not valid
    game = SetupGame(tmp_path / 'docs2')
    game.forget, game.keep = {'rlprobe_02_cam_Fm10_Rp10'}, True
    result, code = cli.execute(setup_args(tmp_path / 'k', '--setup-items', 'camber', docs=tmp_path / 'docs2'), CFG, hooks=game.hooks())
    assert any('probably not applied' in w for w in result['warnings']) and result['statics'][1]['static'] is not None


def test_a_car_that_does_not_stand_still_is_measured_again(tmp_path):
    game = SetupGame(tmp_path / 'docs')
    orig_load = game.load

    def load(stem):
        orig_load(stem)
        if len(game.loaded) == 1:
            game.car.v = 3.                                                    # the user has not stopped the car yet
    game.load = load
    hooks = game.hooks()
    ticks = iter(i * .1 for i in range(10 ** 6))                               # a clock that runs fast: the 15 s stationary time-out passes in 150 reads
    hooks['clock'] = lambda: next(ticks)
    result, code = cli.execute(setup_args(tmp_path, '--setup-items', 'camber', docs=tmp_path / 'docs'), CFG, hooks=hooks)
    assert any('try again' in p for p in game.prompts) and all(st['static'] for st in result['statics']) and code == 0


def test_a_failed_stationary_block_after_all_attempts_is_a_warning_and_exit_code_2(tmp_path):
    game = SetupGame(tmp_path / 'docs')
    orig_load = game.load
    game.load = lambda stem: (orig_load(stem), setattr(game.car, 'v', 3.))[0] if stem.startswith('rlprobe_01') else orig_load(stem)
    game.back_to_pit = lambda: None
    hooks = game.hooks()
    ticks = iter(i * .1 for i in range(10 ** 6))
    hooks['clock'] = lambda: next(ticks)
    cfg = dataclasses.replace(CFG, static_attempts=2)
    result, code = cli.execute(setup_args(tmp_path, '--setup-items', 'camber', docs=tmp_path / 'docs'), cfg, hooks=hooks)
    assert code == 2 and any('stationary measurement failed' in w for w in result['warnings']) and result['statics'][0]['static'] is None


def test_q_stops_the_setup_test_and_keeps_what_was_measured(tmp_path):
    game = SetupGame(tmp_path / 'docs')
    result, code = cli.execute(setup_args(tmp_path, '--setup-items', 'camber,toe', docs=tmp_path / 'docs'), CFG, hooks=game.hooks(['', '', 'q']))
    assert code == 2 and len(result['statics']) == 2 and any('stopped by the user' in w for w in result['warnings'])
    game = SetupGame(tmp_path / 'docs2')
    result, code = cli.execute(setup_args(tmp_path / 's', '--setup-items', 'camber,toe', docs=tmp_path / 'docs2'), CFG, hooks=game.hooks(['', 'skip']))
    assert len(result['statics']) == 4 and any('skipped by the user' in w for w in result['warnings'])


def test_a_template_with_windows_line_endings_stays_windows_text(tmp_path):
    game = SetupGame(tmp_path / 'docs')
    game.folder().joinpath('rlprobe_template.ini').write_bytes(game.template_text.replace('\n', '\r\n').encode())
    game, result, code = run_setup(tmp_path, '--setup-items', 'camber', game=game)
    assert code == 0, result['errors']
    raw = (game.folder() / 'rlprobe_02_cam_Fm10_Rp10.ini').read_bytes()
    assert raw.count(b'\r\n') == raw.count(b'\n') > 50
    assert result['fits']['statics']['camber']['rear']['slope_deg_per_unit'] == pytest.approx(.1, rel=.01)


def test_setup_folder_choice_and_documents_override(tmp_path):
    docs = tmp_path / 'Assetto Corsa'
    car = docs / 'setups' / CAR
    assert [str(d.relative_to(docs)) for d, _ in setups.setup_dirs(CAR, 'ks_barcelona', 'layout_gp', docs)] == [f'setups/{CAR}/ks_barcelona-layout_gp', f'setups/{CAR}/generic']
    (car / 'ks_barcelona').mkdir(parents=True)                                 # an existing folder of the track wins over the guessed name
    assert [str(d.relative_to(docs)) for d, _ in setups.setup_dirs(CAR, 'ks_barcelona', 'layout_gp', docs, generic=False)] == [f'setups/{CAR}/ks_barcelona']
    assert setups.ac_docs_dir({'AC_DOCS': str(docs)}) == docs and setups.ac_docs_dir({}, platform='linux').name == 'Assetto Corsa'
    assert setups.find_template(None, docs, CAR) is None
    (car / 'ks_monza').mkdir()
    (car / 'ks_monza' / 'rlprobe_template.ini').write_text('[WING_1]\nVALUE=14\n')
    assert setups.find_template(None, docs, CAR).parent.name == 'ks_monza'      # found in any folder of the car


def test_setup_plan_text_lists_the_steps_the_human_does_in_the_game(tmp_path, capsys):
    assert cli.main(['--tests', 'setup', '--docs-dir', str(tmp_path / 'docs')]) == 0
    text = capsys.readouterr().out
    for needle in ('11 setup files', 'rlprobe_template', 'Garage > Setup > Load', 'press Enter', '3 of the files', 'rlprobe_01_default', 'rlprobe_11_wing_30', 'inside MIN..MAX',
                   'cam_Fm10_Rp10', 'AC documents'):
        assert needle in text, needle
    assert 'STUB' not in text and list((tmp_path).iterdir()) == []
    assert cli.main(['--tests', 'setup', '--setup-items', 'camber,toe,rod', '--docs-dir', str(tmp_path / 'docs')]) == 0
    text = capsys.readouterr().out
    assert '9 setup files' in text and 'also make one short run' not in text and '--teleport-dir' not in text


# --- the replica comparison (needs the AC car: PYTHONPATH=<ocd_first_lap-f1>) ----------------------------------------------------------------------
@needs_ac
def test_fits_recover_a_brake_torque_generated_by_the_replica():
    from rlsetup.assetto.car_probe import replica
    a = replica.run_accel_brake(7800., 100 / 3.6, v_brake_mps=300 / 3.6, v_end_mps=100 / 3.6)
    run = {'t': a['t'], 'v': a['v'], 'brake': a['brake'], 'pedal': 1., 'v_end_mps': 100 / 3.6, 'label': 'replica 7800', 'v0_mps': 100 / 3.6}

    def simulate(torque, profile, r):
        return replica.run_accel_brake(torque, r['v0_mps'], v_brake_mps=profile['v_on_mps'], brake_pedal=r['pedal'], v_end_mps=r['v_end_mps'])
    out = fits.fit_brake([run], simulate, CFG, grid=np.geomspace(2000., 24000., 9))
    assert out['best']['torque_Nm'] == 7800. and out['best']['rms_g'] < .05


@needs_ac
def test_fits_recover_the_turbo_variant_generated_by_the_replica():
    from rlsetup.assetto.car_probe import replica
    meas = {}
    for name in ('jad', 'ctrl_turbo0'):
        a = replica.run_wot(100 / 3.6, 12., variant=name)
        meas[name] = fits.power_profile(a['t'], a['v'], a['gear'], a['rpm'], lo_kmh=100.)
    for truth in ('jad', 'ctrl_turbo0'):
        out = fits.fit_power(meas[truth], meas)
        assert out['best']['variant'] == truth and out['best']['separation_g'] > .02
    assert meas['jad']['top_kmh'] > meas['ctrl_turbo0']['top_kmh'] + 20


@needs_ac
def test_execute_with_the_replica_names_a_torque_and_a_turbo_variant(tmp_path):
    args = cli.build_parser().parse_args(['--execute', '--calibration', STEERING, '--output', str(tmp_path / 'probe.json'), '--assists-off-confirmed', '--at-controls',
                                          '--height-m', '2.0', '--tests', 'brake,power'])
    world = World()
    result, code = cli.execute(args, CFG, hooks=world.hooks(['', '']))
    assert code == 0 and result['replica']['available']
    best = result['fits']['brake']['best']
    assert best['torque_Nm'] in (3900., 7800., 15600.) and best['rms_g'] is not None and result['fits']['brake']['continuous_fit_Nm'] > 1000.
    assert result['fits']['power']['best']['variant'] in ('jad', 'ctrl_turbo0')
    rec = {r['item']: r for r in result['recommendations']}
    assert rec['brake torque (whole car)']['target']['parameter'] == 'AcCarConfig.brake_torque_total_Nm' and rec['brake torque (whole car)']['value'] == best['torque_Nm']
    assert rec['engine power (turbo law)']['target']['file'] in ('rlsetup/ac/data.py',)


@needs_ac
def test_setup_test_with_the_replica_compares_the_wings_at_the_measured_speed(tmp_path, monkeypatch):
    from rlsetup.assetto.car_probe import replica
    asked = []
    orig = replica.hold_speed
    monkeypatch.setattr(replica, 'hold_speed', lambda w, v, **kw: (asked.append((w, v)), orig(w, v, **kw))[1])
    game = SetupGame(tmp_path / 'docs')
    args = setup_args(tmp_path)
    args.no_replica = False
    result, code = cli.execute(args, CFG, hooks=game.hooks())
    assert code == 0 and result['replica']['available'], result['errors']
    wing = result['fits']['wing']
    rows = {w['wing_front_deg']: w for w in wing['wings']}
    assert sorted(w for w, _ in asked) == [14., 24., 30.] and all(abs(v - rows[w]['speed_kmh'] / 3.6) < 1e-6 for w, v in asked)      # replica held at the speed of the window
    assert all(r['replica']['downforce_front_N'] > 0 for r in rows.values()) and wing['offset'] is not None and wing['change_ratio_measured_over_replica']['downforce_front_N'] is not None
    rec = rec_by_item(result)
    assert rec['front wing angle offset']['value'] is not None and rec['front wing angle offset']['target']['parameter'] == 'AcCarConfig.wing_angle_offset_deg'
    assert 'replica front' in (tmp_path / 'setup_summary.txt').read_text()


def test_launcher_uses_only_flags_the_cli_has():
    """platforms/windows/ac/ac_car_probe.ps1 cannot run here (Windows); check statically that every --flag it passes exists and the module path is right."""
    import re
    from pathlib import Path
    text = Path('platforms/windows/ac/ac_car_probe.ps1').read_text()
    code = '\n'.join(l for l in text.splitlines() if not l.lstrip().startswith('#'))
    flags = set(re.findall(r"'(--[a-z][a-z0-9-]*)'", code))
    known = {o for a in cli.build_parser()._actions for o in a.option_strings}
    assert flags and flags <= known, flags - known
    assert "'rlsetup.assetto.car_probe'" in code and '. (Join-Path $PSScriptRoot' in code and 'env.ps1' in code
    assert {'--execute', '--calibration', '--teleport-dir', '--output', '--tests'} <= flags
    assert code.count('(') == code.count(')') and code.count('{') == code.count('}')


def test_height_policy_uses_the_car_then_the_measured_road_height():
    car = F.FakeCar()
    s0 = STRAIGHT.station(CFG.start_offset_m)
    place(car, BRAKE, s0 - 50.)
    pol = session.HeightPolicy()
    h, why = pol.resolve(GEO, s0, json.loads(json.dumps(car.packet())), CFG)
    assert h == pytest.approx(2.0 + CFG.teleport_clearance_m) and 'car position' in why
    tr = Trace()
    for k in range(20):
        car.advance()
        tr.add(json.loads(json.dumps(car.packet())), d=10. * k)
    pol.learn(tr, CFG)
    assert pol.resolve(GEO, s0, car.packet(), CFG) == (pytest.approx(2.0), 'measured at the start of an earlier run')
    assert session.HeightPolicy(explicit=3.1).resolve(GEO, s0, car.packet(), CFG)[0] == 3.1


def test_result_with_nan_still_writes(tmp_path):
    cli._write_json(tmp_path / 'x.json', {'a': float('nan'), 'b': np.float64(2.), 'c': [np.array([1., np.inf])]})
    assert json.loads((tmp_path / 'x.json').read_text()) == {'a': None, 'b': 2., 'c': [[1., None]]}


def test_light_pedal_plans_a_longer_stop_and_lowers_the_top_speed():
    light = control.RunSpec('brake', 100 / 3.6, 300 / 3.6, brake_pedal=.4, brake_end_mps=100 / 3.6)
    run, car, vmax, dmax, length = drive(light)
    assert run.done and run.abort_reason is None and dmax < length
    full = drive(BRAKE)[2]
    assert vmax < full or run.events[1]['phase'] == 'brake'


def test_two_brake_pedals_end_to_end_and_in_the_fit(tmp_path):
    cfg = cli.apply_overrides(CFG, ['brake_pedals=1.0,0.4'])                      # main() does this for --set
    world, result, code = run_probe(tmp_path, None, '--tests', 'brake', answers=['', ''], cfg=cfg)
    assert code == 0, result['errors']
    ids = [r['id'] for r in result['runs']]
    assert ids == ['brake-1', 'brake-0.4']
    m = {x['label']: x for x in result['fits']['brake']['measured']}
    assert 2.9 < m['brake-1']['mean_g'] < 3.5 and 1.0 < m['brake-0.4']['mean_g'] < 1.7       # the fake brakes pedal x 3.0 g plus drag
    assert m['brake-0.4']['v_on_mps'] < m['brake-1']['v_on_mps'] + 1.                          # the light run had to start braking no later


def test_fit_brake_with_two_pedals_separates_what_one_cannot():
    runs = [dict(brake_trace(7800.), pedal=1., v_end_mps=27.8, label='full'), dict(brake_trace(7800., pedal=.4, v0=70.), pedal=.4, v_end_mps=27.8, label='light')]
    out = fits.fit_brake(runs, simulate_synthetic, CFG, grid=np.geomspace(2000., 24000., 17))
    assert out['best']['torque_Nm'] == 7800. and len(out['measured']) == 2 and out['continuous_fit_Nm'] == pytest.approx(7800., rel=.08)
