"""UDP link to the AC Gym server for the probe: every packet read is validated and handed back (so all of them can be logged), commands are
the seven-key AC Gym dict (as calibration.command_payload / driving.controls), and the car is always released on the way out.

The server has no control watchdog (driving.py): a command stays in force until the next one. So every exit path of a block releases the
pedals (acc = brake = -1) on the freshest `steps` counter, and `Link.__exit__` does it even after an exception.
"""
import json
import math
import socket
import time

from ..telemetry import CaptureConfig, _numeric, _open_socket, _packet
from .control import Control, RELEASED
from .trace import validate


class Lost(RuntimeError):
    """Telemetry lost: nothing fresh in time, a gap, a regression or an invalid packet. The run aborts; the pedals are released."""


def command(steps, steer, throttle, brake):
    """The AC Gym command: steering command in [-1, 1], pedals as acc / brake in [-1, 1] (-1 released, +1 full)."""
    for name, v in (('steer', steer), ('throttle', throttle), ('brake', brake)):
        if not _numeric(v):
            raise ValueError(f'{name} must be finite')
    return {'server_steps': int(steps), 'steer': float(min(max(steer, -1.), 1.)), 'acc': float(2 * min(max(throttle, 0.), 1.) - 1),
            'brake': float(2 * min(max(brake, 0.), 1.) - 1), 'enable_gear_shift': False, 'shift_up': False, 'shift_down': False}


class Link:
    """One connection (handshake -> samples and commands -> release and disconnect). `open_socket` is injectable for the offline tests."""

    def __init__(self, cfg, steering=None, *, open_socket=None, clock=time.monotonic):
        self.cfg, self.steering, self.clock = cfg, steering, clock
        self._open = open_socket or (lambda: _open_socket(CaptureConfig(cfg.host, port=cfg.port), clock() + cfg.handshake_s))
        self.sock = None
        self.last = None             # last accepted packet
        self._prev = None            # (steps, timestamp_ac) of the last packet checked
        self.count = 0
        self.gaps = 0                # skipped step counters (not proof of packet loss)
        self.sent = 0
        self.tap = None              # optional callable(packet): every accepted packet, for the raw log
        self.final_brake = 0.        # brake pedal of the release on exit: safe_stop sets it when the car could not be seen stopped

    # --- lifecycle ----------------------------------------------------------------------------------------------------------
    def __enter__(self):
        deadline = self.clock() + self.cfg.handshake_s
        self.sock = self._open()
        try:
            self.sock.send(b'connect')
            self.sock.settimeout(max(.001, deadline - self.clock()))
            reply = self.sock.recv(65508)
            if self.clock() > deadline or reply != b'identified':
                raise Lost('missing or late identified handshake')
        except BaseException:
            self._close()
            raise
        return self

    def __exit__(self, *exc):
        if self.sent:                                   # a read-only block (preflight, refusal before the first command) sends only connect / disconnect
            self.release(brake=self.final_brake)
        self._close()

    def _close(self):
        if self.sock is not None:
            try:
                self.sock.send(b'disconnect')
            except OSError:
                pass
            try:
                self.sock.close()
            finally:
                self.sock = None

    # --- samples ------------------------------------------------------------------------------------------------------------
    def read(self, timeout=None):
        """All packets that arrive: waits up to `timeout` (default freshness_s) for the first, then takes what is queued (bounded).
        Raises Lost on silence, a counter/timestamp regression, a gap above max_gap_s, or an invalid packet. The list is never empty."""
        c = self.cfg
        timeout = c.freshness_s if timeout is None else timeout
        deadline = self.clock() + timeout
        out = []
        while len(out) < c.max_batch:
            self.sock.settimeout(max(.001, deadline - self.clock()) if not out else 0.)
            try:
                payload = self.sock.recv(65508)
            except (BlockingIOError, socket.timeout):
                if out:
                    break
                raise Lost(f'no telemetry within {timeout:g} s')
            except ConnectionResetError:           # Windows reports an ICMP "port unreachable" on UDP recv; the plugin ignores it as well
                if out or self.clock() >= deadline:
                    if out:
                        break
                    raise Lost(f'no telemetry within {timeout:g} s (connection reset)')
                continue
            if payload in (b'identified', b'disconnect'):
                if payload == b'disconnect':
                    raise Lost('the server disconnected the subscription')
                continue
            if len(payload) > 65507:
                raise Lost('oversized telemetry datagram')
            try:
                p = _packet(payload)
                validate(p)
            except (ValueError, UnicodeError, RecursionError, MemoryError) as exc:
                raise Lost(f'invalid telemetry: {exc}') from exc
            self._check_order(p)
            out.append(p)
            if self.tap is not None:
                self.tap(p)
        self.count += len(out)
        if self.count > c.max_packets_per_block:
            raise Lost(f'packet bound {c.max_packets_per_block} exceeded')
        self.last = out[-1]
        return out

    def _check_order(self, p):
        if self._prev is None:
            self._prev = (p['steps'], p['timestamp_ac'])
            return
        steps, stamp = self._prev
        if p['steps'] < steps or p['timestamp_ac'] < stamp:
            raise Lost('telemetry counter/timestamp regression')
        if p['steps'] == steps or p['timestamp_ac'] == stamp:
            raise Lost('duplicate telemetry sample')
        if p['timestamp_ac'] - stamp > self.cfg.max_gap_s:
            raise Lost(f'telemetry gap of {p["timestamp_ac"] - stamp:.2f} s')
        self.gaps += p['steps'] - steps - 1
        self._prev = (p['steps'], p['timestamp_ac'])

    # --- controls -----------------------------------------------------------------------------------------------------------
    def send(self, control: Control):
        """Send a Control on the freshest step counter. Needs a steering map unless the request steers neutral."""
        if self.last is None:
            raise Lost('no telemetry yet: refusing to control')
        if control.steer_rad == 0.:
            steer = self.steering.command(0.) if self.steering is not None else 0.
        elif self.steering is None:
            raise ValueError('a steering map is needed for a non-zero steering request')
        else:
            steer = self.steering.command(control.steer_rad, saturation='clip')
        payload = json.dumps(command(self.last['steps'], steer, control.throttle, control.brake), allow_nan=False).encode()
        if self.sock.send(payload) != len(payload):
            raise OSError('short control datagram write')
        self.sent += 1

    def release(self, repeat=2, brake=0.):
        """Best effort: throttle released, steering neutral, brake at `brake` (default released), on the latest counter (no exception escapes). Returns
        True if it was sent."""
        if self.sock is None:
            return False
        steps = self.last['steps'] if self.last else 0
        try:
            steer = self.steering.command(0.) if self.steering is not None else 0.
            payload = json.dumps(command(steps, steer, 0., brake)).encode()
            for _ in range(repeat):
                self.sock.send(payload)
            return True
        except (OSError, ValueError):
            return False


def safe_stop(link, pedal, seconds, *, on_packet=None):
    """After a failure: brake with `pedal`, steering neutral, until the car is nearly stopped, telemetry is lost, or `seconds` have passed;
    then release. Never raises (a second Ctrl+C or a dead link just ends the loop). Returns the reason it ended. If the car was not seen stopped (telemetry
    lost, time up) the final command keeps the brake at `pedal` and the throttle released: the server has no watchdog, so a car that cannot be watched is
    left braking, never coasting or accelerating; the user is at the controls (--at-controls)."""
    end = link.clock() + seconds
    reason = 'time'
    try:
        while link.clock() < end:
            try:
                packets = link.read(.3)
            except Lost:
                reason = 'telemetry lost'
                break
            if on_packet:
                for p in packets:
                    on_packet(p)
            v = math.hypot(packets[-1].get('velocity_x', 0.), packets[-1].get('velocity_z', 0.))
            if v < 1.:
                reason = 'stopped'
                break
            link.send(Control(0., 0., pedal))
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        reason = f'{type(exc).__name__}'
    link.final_brake = 0. if reason == 'stopped' else pedal
    link.release(brake=link.final_brake)
    return reason


class Teleport:
    """The CSP rl_teleport app's file channel (driving.Teleporter) for the probe: place the car on the centre line at speed, wait for the app's answer."""

    def __init__(self, teleporter, geometry, cfg):
        self.tp, self.geometry, self.cfg = teleporter, geometry, cfg

    def place(self, link, station, height, speed, *, on_packet=None):
        """Teleport to `station` [m] at `height` [m, AC world Y of the car origin] facing along the track at `speed` [m/s]; send released
        controls until the app acked and the car is there. Returns the request line. Raises Lost / RuntimeError."""
        import numpy as np
        ref, _, _ = self.geometry.at(np.array([station - 1., station, station + 1.]))
        xy, tangent = ref[1], (ref[2] - ref[0]) / np.linalg.norm(ref[2] - ref[0])
        request_id = f'probe-{time.time_ns()}'
        line = self.tp.request(request_id, xy, height, tangent, speed)
        t0, answer = None, None
        while True:
            link.send(RELEASED)
            packets = link.read()
            if on_packet:
                for p in packets:
                    on_packet(p)
            p = packets[-1]
            t0 = p['timestamp_ac'] if t0 is None else t0
            answer = answer or self.tp.ack(request_id)
            if answer is not None and not answer[0]:
                raise RuntimeError(f'teleport refused: {answer[1]}')
            pos = np.array([p['world_position_x'], p['world_position_y']])
            v = math.hypot(p['velocity_x'], p['velocity_z'])
            if answer is not None and float(np.linalg.norm(pos - xy)) <= 5. + .5 * speed and v >= .5 * speed:
                return line
            if p['timestamp_ac'] - t0 >= self.cfg.teleport_timeout_s:
                raise RuntimeError(f'teleport timed out: ack={answer}, {float(np.linalg.norm(pos - xy)):.1f} m from the target at {v:.1f} m/s')
