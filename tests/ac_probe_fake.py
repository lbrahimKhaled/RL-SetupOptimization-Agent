"""A fake Assetto Corsa for the car-probe tests: a UDP-socket stand-in that answers the AC Gym protocol (connect -> identified, 25 Hz packets, JSON commands),
a stadium track, a 1-D longitudinal car with known brake / power / setup responses, and a teleport stand-in. Ground truth is explicit so the fits can be checked.
"""
import json
import math
import socket

import numpy as np

DT = .04
L = 3.58
LF, LR = 1.947878, 1.632122
G = 9.80665


def stadium(straight=1500., radius=150., width=12., ds=2.):
    """Closed counter-clockwise stadium: the first straight runs along +x from (0, 0). Returns the get_track_info dict (left_lane, right_lane)."""
    pts = []
    n = int(straight / ds)
    pts += [(i * ds, 0.) for i in range(n)]
    m = int(math.pi * radius / ds)
    for i in range(m):
        a = -math.pi / 2 + math.pi * i / m
        pts.append((straight + radius * math.cos(a), radius + radius * math.sin(a)))
    pts += [(straight - i * ds, 2 * radius) for i in range(n)]
    for i in range(m):
        a = math.pi / 2 + math.pi * i / m
        pts.append((radius * math.cos(a), radius + radius * math.sin(a)))
    c = np.array(pts)
    d = np.roll(c, -1, axis=0) - c
    t = d / np.linalg.norm(d, axis=1)[:, None]
    left_n = np.stack([-t[:, 1], t[:, 0]], axis=1)
    return {'left_lane': (c + width / 2 * left_n).tolist(), 'right_lane': (c - width / 2 * left_n).tolist()}


class FakeCar:
    """State and physics. `items` = the loaded setup (probe item names, item units); ground-truth constants are attributes."""
    camber_offset_deg = (.4, -.3)            # front, rear: measured camber = units / 10 + offset
    toe_deg_per_unit = (.0065, .0045)        # per wheel
    toe_sign = (1., -1.)
    rho = (1., .9)
    cza_front0, cza_per_deg = 1.2, .03       # front CzA at wing 0 and per degree
    cza_rear = 1.7
    brake_g = 3.0                            # full pedal
    thrust0, v_top = 20., 110.

    def __init__(self):
        self.items = {'camber_front': -30., 'camber_rear': -20., 'toe_front': 50., 'toe_rear': 6., 'rod_front': 250., 'rod_rear': 0., 'wing_front': 14.}
        self.x, self.y, self.z, self.v, self.yaw = 100., 0., 2., 0., 0.
        self.t, self.steps = 1000., 0
        self.pedal, self.brake = 0., 0.
        self.drift = 0.                      # lateral speed [m/s] (test: leave the track)
        self.lat = 0.                        # lateral offset from the teleport line [m]
        self.cmds = []

    def heights(self):
        i = self.items
        return .045 + self.rho[0] * (i['rod_front'] - 250.) * 1e-4, .09 + self.rho[1] * i['rod_rear'] * 1e-4

    def advance(self):
        thrust = self.thrust0 * max(0., 1. - self.v / self.v_top) * self.pedal ** 2
        a = thrust - 4e-4 * self.v ** 2 * (1 if self.v > 0 else 0) - self.brake * self.brake_g * G * (1 if self.v > 0 else 0)
        self.v = max(0., self.v + a * DT)
        c, sn = math.cos(self.yaw), math.sin(self.yaw)
        self.x += self.v * c * DT - self.drift * sn * DT
        self.y += self.v * sn * DT + self.drift * c * DT
        self.lat += self.drift * DT
        self.t += DT
        self.steps += 1

    def packet(self):
        v, i = self.v, self.items
        hf, hr = self.heights()
        q = .5 * 1.2 * v * v
        down_f, down_r = q * (self.cza_front0 + self.cza_per_deg * i['wing_front']), q * self.cza_rear
        static = {'FL': 1727., 'FR': 1741., 'RL': 2033., 'RR': 2053.}
        load = [static['FL'] + down_f / 2, static['FR'] + down_f / 2, static['RL'] + down_r / 2, static['RR'] + down_r / 2]
        comp_f, comp_r = down_f / 2 / 160e3, down_r / 2 / 120e3
        travel = [.0083 - (hf - .045) - 0 + comp_f, .0083 - (hf - .045) + comp_f, .0111 - (hr - .09) + comp_r, .0111 - (hr - .09) + comp_r]
        hf_dyn, hr_dyn = hf - comp_f, hr - comp_r
        pitch = -math.atan((hr_dyn - hf_dyn) / L)
        cg = .2625 + ((hf_dyn - .045) * LR + (hr_dyn - .09) * LF) / L
        cam_f = math.radians(i['camber_front'] / 10 + self.camber_offset_deg[0])
        cam_r = math.radians(i['camber_rear'] / 10 + self.camber_offset_deg[1])
        toe_f = math.radians(self.toe_sign[0] * i['toe_front'] * self.toe_deg_per_unit[0])
        toe_r = math.radians(self.toe_sign[1] * i['toe_rear'] * self.toe_deg_per_unit[1])
        base = math.pi + self.yaw                     # the plugin's heading vectors point opposite to yaw (checked on the real samples); only differences matter
        ang = {'FL': base + toe_f, 'FR': base - toe_f, 'RL': base + toe_r, 'RR': base - toe_r}
        p = {'steps': self.steps, 'packetId': self.steps, 'timestamp_ac': self.t, 'speed': v, 'velocity_x': v * math.sin(self.yaw), 'velocity_y': 0., 'velocity_z': v * math.cos(self.yaw),
             'world_position_x': self.x, 'world_position_y': self.y, 'world_position_z': self.z, 'yaw': self.yaw, 'pitch': pitch, 'roll': 0., 'cgHeight': cg,
             'RPM': 5000. + 90. * (v % 12), 'actualGear': 2 + min(7, int(v / 12.)), 'accStatus': self.pedal, 'brakeStatus': self.brake, 'steerAngle': 0.,
             'numberOfTyresOut': 0 if abs(self.lat) < 5.5 else 1, 'isInPit': 0, 'accelX': 0., 'accelY': 0.,
             'CamberRad': [cam_f, cam_f, cam_r, cam_r], 'SuspensionTravel': travel, 'tyres_load': load, 'tyre_loaded_radius': [.33] * 4}
        for w, a in ang.items():
            p[f'tyreContactHeading_{w}_x'], p[f'tyreContactHeading_{w}_y'], p[f'tyreContactHeading_{w}_z'] = math.sin(a), .02, math.cos(a)
        kappa = -min(.6, self.brake * .3 * (1 if v > 1 else 0))
        for w in ('fl', 'fr', 'rl', 'rr'):
            p[f'tyre_slip_ratio_{w}'] = kappa
        return p


class FakeSocket:
    """UDP socket stand-in. Every recv() with an empty queue steps the car by one sample (the game runs while the client waits); `outage_after` samples later the
    server falls silent (telemetry loss) and `Link` must release."""

    def __init__(self, car, outage_after=None, log=None):
        self.car, self.queue, self.outage_after, self.n = car, [], outage_after, 0
        self.timeout, self.closed = None, False
        self.sent = log if log is not None else []

    def send(self, data):
        self.sent.append(data)
        if data == b'connect':
            self.queue.append(b'identified')
        elif data.startswith(b'{'):
            cmd = json.loads(data)
            self.car.cmds.append(cmd)
            self.car.pedal, self.car.brake = (cmd['acc'] + 1) / 2, (cmd['brake'] + 1) / 2
        return len(data)

    def settimeout(self, t):
        self.timeout = t

    def recv(self, n):
        if self.queue:
            return self.queue.pop(0)
        if self.timeout == 0.:
            raise BlockingIOError
        if self.outage_after is not None and self.n >= self.outage_after:
            raise socket.timeout
        self.car.advance()
        self.n += 1
        return json.dumps(self.car.packet()).encode()

    def close(self):
        self.closed = True


class FakeTeleporter:
    """driving.Teleporter stand-in: a request moves the car at once."""

    def __init__(self, car, geometry):
        self.car, self.geometry, self.ok = car, geometry, True
        self.requests, self._ack = [], None

    def request(self, request_id, xy, height, tangent, speed):
        self.requests.append((request_id, tuple(xy), height, tuple(tangent), speed))
        self.car.x, self.car.y, self.car.z, self.car.v, self.car.yaw = float(xy[0]), float(xy[1]), height, speed, math.atan2(tangent[1], tangent[0])
        self.car.pedal = self.car.brake = 0.
        self.car.lat = 0.
        self._ack = (request_id, self.ok)
        return f'{request_id} fake'

    def ack(self, request_id):
        if self._ack and self._ack[0] == request_id:
            return (True, 'ok teleported') if self._ack[1] else (False, 'error fake')
        return None


def queries(car_name='ks_ferrari_sf70h', track='ks_fake', layout='layout_gp', auto=1):
    return {'get_config': {'sampling_freq': 100, 'ego_sampling_freq': 25, 'vjoy_executed_by_server': True},
            'get_static_info': {'CarName': car_name, 'TrackName': track, 'TrackConfiguration': layout, 'TrackLength': 4000., 'autoShifterOn': auto},
            'get_track_info': stadium()}
