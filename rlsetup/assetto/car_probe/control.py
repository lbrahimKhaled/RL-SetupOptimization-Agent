"""The run logic on the straight, free of sockets: one telemetry packet in, one pedal/steering request out.

`StraightRun.step(packet)` -> `Control(steer_rad, throttle, brake)` (pedals 0..1, steering = desired road-wheel angle, positive left). Phases:

  warmup   hold the teleport speed with the speed PI until the automatic gearbox has stopped shifting (or warmup_max_s)
  accel    full throttle (kinds brake / power) until the target speed, or until the straight needs the stop to begin
  hold     (kind wing) speed PI at the target for hold_s
  brake    (kind brake) full pedal down to brake_end
  stop     kind brake: stop_pedal fraction to a standstill; kinds power / wing: run_stop_pedal (full) to a standstill
  abort    any guard tripped: moderate braking, steering neutral, until nearly stopped
  done     requests are all released

The distance rule: braking starts when the straight left in front of the car is no more than the distance the stop needs at the
(conservative) planned decelerations plus a margin, so a weak brake or a short straight lowers the top speed instead of leaving the straight.
Every guard (tyres off the track, lateral offset, heading error, overspeed, run time, stalled car) turns into `abort`.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .trace import number, speed_mps


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Control:
    steer_rad: float = 0.        # road-wheel angle request, positive left
    throttle: float = 0.         # pedal 0..1
    brake: float = 0.


RELEASED = Control()


@dataclass(frozen=True)
class RunSpec:
    kind: str                    # 'brake' | 'power' | 'wing'
    start_mps: float             # teleport speed
    target_mps: float            # brake / power: speed to accelerate to; wing: speed to hold
    brake_pedal: float = 1.      # kind 'brake': pedal fraction of the measured brake
    brake_end_mps: float = 0.    # kind 'brake': measured braking ends here
    hold_s: float = 0.           # kind 'wing': seconds of speed hold
    label: str = ''

    def __post_init__(self):
        if self.kind not in ('brake', 'power', 'wing'):
            raise ValueError(f'unknown run kind {self.kind!r}')
        if not 0 < self.brake_pedal <= 1:
            raise ValueError('brake_pedal must be in (0, 1]')

    def to_dict(self):
        return dict(self.__dict__)


@dataclass
class StraightRun:
    spec: RunSpec
    geometry: object             # driving.Geometry of the centre line
    s0: float                    # station of the start of the usable straight [m]
    length_m: float              # usable length of the straight from s0 [m]
    cfg: object                  # ProbeConfig
    phase: str = 'warmup'
    events: list = field(default_factory=list)
    abort_reason: str = None
    t0: float = None
    t_phase: float = None
    integral: float = 0.
    last_t: float = None
    gear: float = None
    gear_since: float = None
    hold_since: float = None
    d: float = 0.                # distance into the straight [m]
    e: float = 0.                # signed lateral offset from the centre line [m]
    herr: float = 0.             # yaw minus track heading [rad]
    v: float = 0.

    # --- helpers ------------------------------------------------------------------------------------------------------------
    def _enter(self, phase, t, why=''):
        self.events.append({'t': t, 'phase': phase, 'from': self.phase, 'd_m': self.d, 'v_mps': self.v, 'why': why})
        self.phase, self.t_phase = phase, t

    def abort(self, reason, t):
        if self.abort_reason is None:
            self.abort_reason = reason
            self._enter('abort', t, reason)

    @property
    def done(self):
        return self.phase == 'done'

    def need_m(self, v, *, full_stop=False):
        """Distance the stop from speed `v` needs [m], with the planned (conservative) decelerations and the end margin."""
        c = self.cfg
        if full_stop or self.spec.kind != 'brake':
            end, brake_d, stop_d = 0., v * v / (2 * c.plan_decel_mps2), 0.
        else:
            end = self.spec.brake_end_mps
            brake_d = max(v * v - end * end, 0.) / (2 * c.plan_decel_mps2 * self.spec.brake_pedal)     # a lighter pedal brakes proportionally less
            stop_d = end * end / (2 * c.plan_stop_decel_mps2)
        return brake_d + stop_d + c.end_margin_m

    def _steer(self, p, s, v):
        """Pure pursuit on the centre line (driving.SettleDriver), capped by a lateral-acceleration limit at speed."""
        c = self.cfg
        pos = np.array([number(p, 'world_position_x'), number(p, 'world_position_y')])
        yaw = number(p, 'yaw')
        rear = pos - c.rear_axle_m * np.array([math.cos(yaw), math.sin(yaw)])
        goal, _, _ = self.geometry.at(s - c.rear_axle_m + c.lookahead_m + c.lookahead_s * max(v, 0.))
        d = goal - rear
        alpha = math.atan2(d[1], d[0]) - yaw
        angle = math.atan2(2. * c.wheelbase_m * math.sin(alpha), float(np.linalg.norm(d)))
        cap = min(c.steer_lock_rad, c.steer_ay_cap_mps2 * c.wheelbase_m / max(v, 5.) ** 2)
        return float(np.clip(angle, -cap, cap))

    def _speed_pi(self, target, v, dt):
        """Throttle and brake pedals of the speed PI (SettleDriver's gains): returns (throttle, brake)."""
        c = self.cfg
        err = target - v
        self.integral = float(np.clip(self.integral + err * dt, -5., 5.))
        u = c.warm_kp * err + c.warm_ki * self.integral
        return min(1., max(0., u)), min(c.warm_brake_cap, max(0., -u))

    def _hold_pedal(self, target, v, dt):
        c = self.cfg
        err = target - v
        self.integral = float(np.clip(self.integral + err * dt, -30., 30.))
        return float(np.clip(c.hold_pedal0 + c.hold_kp * err + c.hold_ki * self.integral, 0., 1.))

    def _guard(self, p, v, t):
        c = self.cfg
        if number(p, 'numberOfTyresOut') >= 1:
            return 'off_track: numberOfTyresOut >= 1'
        if abs(self.e) > c.max_offset_m:
            return f'lateral offset {self.e:+.1f} m beyond {c.max_offset_m:g} m'
        if abs(self.herr) > c.max_heading_err_rad:
            return f'heading error {self.herr:+.3f} rad beyond {c.max_heading_err_rad:g} rad'
        if v > c.max_speed_mps:
            return f'speed {v:.1f} m/s beyond {c.max_speed_mps:g} m/s'
        if t - self.t0 > c.max_run_s:
            return f'run longer than {c.max_run_s:g} s'
        if self.phase in ('accel', 'hold') and v < c.min_accel_speed_mps and t - self.t_phase > 2.:
            return f'stalled at {v:.1f} m/s'
        return None

    # --- the step -----------------------------------------------------------------------------------------------------------
    def step(self, p):
        c, spec = self.cfg, self.spec
        t = number(p, 'timestamp_ac')
        if self.t0 is None:
            self.t0, self.t_phase = t, t
        dt = 0.04 if self.last_t is None else max(t - self.last_t, 1e-3)
        self.last_t = t
        v = self.v = speed_mps(p)
        pos = np.array([number(p, 'world_position_x'), number(p, 'world_position_y')])
        s, self.e, heading = self.geometry.project(pos)
        self.d = self.geometry.progress(self.s0, s)
        self.herr = wrap(number(p, 'yaw') - heading)
        gear = number(p, 'actualGear')
        if gear != self.gear:
            self.gear, self.gear_since = gear, t
        if self.phase == 'done':
            return RELEASED
        if self.phase != 'abort':
            reason = self._guard(p, v, t)
            if reason:
                self.abort(reason, t)
        left = self.length_m - self.d
        steer = self._steer(p, s, v)
        # --- phases ----------------------------------------------------------------------------------------------------------
        if self.phase == 'abort':
            if v < 1. or t - self.t_phase > c.safe_stop_s:
                self._enter('done', t, 'aborted stop complete')
                return RELEASED
            return Control(0., 0., c.safe_stop_pedal)
        if self.phase == 'warmup':
            waited = t - self.t_phase
            settled = (t - self.gear_since >= c.gear_stable_s and waited >= c.warmup_min_s
                       and abs(v - spec.start_mps) <= c.warmup_speed_tol * spec.start_mps)
            if settled or waited >= c.warmup_max_s:
                if abs(v - spec.start_mps) > 2 * c.warmup_speed_tol * spec.start_mps:
                    self.abort(f'warm-up speed {v:.1f} m/s far from the start speed {spec.start_mps:.1f} m/s', t)
                    return Control(0., 0., c.safe_stop_pedal)
                self.integral = 0.
                self._enter('hold' if spec.kind == 'wing' else 'accel', t, 'warm-up complete' if settled else 'warm-up time')
            else:
                th, br = self._speed_pi(spec.start_mps, v, dt)
                return Control(steer, th, br)
        if left <= c.emergency_margin_m and v > 15. and self.phase not in ('stop',):
            self._enter('stop', t, 'emergency: straight nearly used up')
        if self.phase == 'accel':
            if spec.kind == 'brake' and v >= spec.target_mps:
                self._enter('brake', t, 'target speed')
            elif spec.kind == 'power' and v >= spec.target_mps:
                self._enter('stop', t, 'target speed')
            elif left <= self.need_m(v):
                self._enter('brake' if spec.kind == 'brake' else 'stop', t, f'straight limit: {left:.0f} m left, stop needs {self.need_m(v):.0f} m')
            else:
                return Control(steer, 1., 0.)
        if self.phase == 'hold':
            if abs(v - spec.target_mps) <= c.wing_speed_tol_mps:
                self.hold_since = t if self.hold_since is None else self.hold_since
            if self.hold_since is not None and t - self.hold_since >= spec.hold_s:
                self._enter('stop', t, 'hold complete')
            elif left <= self.need_m(v):
                self._enter('stop', t, f'straight limit: {left:.0f} m left, stop needs {self.need_m(v):.0f} m')
            elif v < spec.target_mps - 4.:
                return Control(steer, 1., 0.)
            else:
                return Control(steer, self._hold_pedal(spec.target_mps, v, dt), 0.)
        if self.phase == 'brake':
            if v <= spec.brake_end_mps:
                self._enter('stop', t, 'brake end speed')
            else:
                return Control(steer, 0., spec.brake_pedal)
        if self.phase == 'stop':
            if v < 1. or t - self.t_phase > c.safe_stop_s:
                self._enter('done', t, 'stopped')
                return RELEASED
            pedal = c.stop_pedal if spec.kind == 'brake' else c.run_stop_pedal
            if left <= c.emergency_margin_m and v > 5.:
                pedal = 1.
            return Control(steer, 0., pedal)
        return Control(steer, 0., 0.)
