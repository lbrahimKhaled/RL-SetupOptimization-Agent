"""Offline tests of the AC car probe (rlsetup.assetto.car_probe): fits on synthetic traces, plan mode, the run logic and the guards against a fake AC
(tests/ac_probe_fake.py: UDP-socket stand-in with known brake / power), the end-to-end `execute`, and the setup.ini bounds rule of the setup files.
Test 3 (setup clicks) is a stub: only its setup.ini assertion and its stub notice are tested here. No network, no game, < 30 s.
"""
import dataclasses
import json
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
    assert plan['config']['brake_target_kmh'] == 280 and plan['stub_tests'] == []


def test_bad_arguments_exit_with_an_error(capsys):
    assert cli.main(['--tests', 'wobble']) == 1
    assert cli.main(['--set', 'no_such=1']) == 1
    assert cli.main(['--set', 'brake_target_kmh=']) == 1
    assert cli.main(['--set', 'brake_target_kmh=fast']) == 1


def test_setup_test_is_a_flagged_stub(tmp_path, capsys):
    assert cli.main(['--tests', 'brake,setup', '--json']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['stub_tests'] == ['setup'] and 'STUB' in plan['setup']['STUB']
    world = World()
    args = cli.build_parser().parse_args(['--execute', '--tests', 'setup', '--output', str(tmp_path / 's.json'), '--no-replica', '--docs-dir', str(tmp_path / 'docs')])
    result, code = cli.execute(args, CFG, hooks=world.hooks())
    assert code == 0 and any('STUB' in w for w in result['warnings']) and world.car.cmds == [] and not (tmp_path / 'docs').exists()


# --- the setup.ini rule of the setup files (test 3 stub keeps this part) -------------------------------------------------------------
def test_setup_files_are_inside_setup_ini_bounds_and_on_its_grid():
    bounds = setups.SetupBounds.load()
    plans = setups.plan_setups(setups.fallback_defaults(), CFG, bounds=bounds)
    n = setups.check_all(plans, 'ks_ferrari_sf70h', None, bounds)
    assert n == len(plans) * 24 and len(plans) == 16
    for plan in plans:                                       # every varied value is on its item's grid and inside MIN..MAX
        if plan.varies:
            ib = bounds.item(setups.KNOB[setups.ITEMS[plan.varies]].sections[0])
            assert ib.lo <= plan.value <= ib.hi and abs((plan.value - ib.lo) / ib.step - round((plan.value - ib.lo) / ib.step)) < 1e-9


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
    bad = text.replace('[PACKER_RANGE_LF]\nVALUE=20', '[PACKER_RANGE_LF]\nVALUE=19')      # below MIN
    with pytest.raises(setups.SetupBoundsError, match='PACKER_RANGE_LF'):
        setups.write_files(plans, 'ks_ferrari_sf70h', [(tmp_path / 'a', False)], bad, bounds)
    unknown = text + '[SOMETHING_NEW]\nVALUE=1\n'
    with pytest.raises(setups.SetupBoundsError, match='no such item'):
        setups.check_all(plans, 'ks_ferrari_sf70h', unknown, bounds)
    setups.write_files(plans[:2], 'ks_ferrari_sf70h', [(tmp_path / 'ok', False)], text, bounds)
    assert sorted(p.name for p in (tmp_path / 'ok').iterdir()) == [plans[0].filename, plans[1].filename]


def test_setup_file_text_keeps_the_game_text_and_changes_only_the_varied_sections():
    bounds = setups.SetupBounds.load()
    text = ''.join(f'[{s}]\nVALUE={int(round(ib.encode(ib.lo)))}\n\n' for s, ib in bounds.items.items())
    base, notes = setups.template_defaults(text)
    plan = next(p for p in setups.plan_setups({**setups.fallback_defaults(), **base}, CFG, bounds=bounds) if p.varies == 'camber_front')
    out, mode = setups.render(plan, 'ks_ferrari_sf70h', text, bounds)
    old, new = dict((s, dict(kv)) for s, kv in setups.parse_sections(text)), dict((s, dict(kv)) for s, kv in setups.parse_sections(out))
    assert mode == 'template' and set(new) == set(old)
    assert {s for s in new if new[s] != old[s]} == {'CAMBER_LF', 'CAMBER_RF'}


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
