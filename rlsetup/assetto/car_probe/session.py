"""The live part of the probe: preflight checks, the teleported straight runs, the stationary measurements and the guarded main flow.

Every block (one run, one stationary measurement) opens its own link, so a long wait for the user between blocks never leaves a stale queue and
the pedals are released at every close. A failure inside a block ends in `safe_stop` (brake, neutral steering, bounded) and then the release. All
interaction with the user goes through `ctx.ask` / `ctx.say` so the flow runs scripted in the tests.
"""
from dataclasses import dataclass, field
import time

import numpy as np

from . import analysis, report, static_fits
from .config import CAR_NAME, ProbeConfig
from .control import RELEASED, RunSpec, StraightRun
from .link import Link, Lost, Teleport, safe_stop
from .trace import Trace, assist_flags, assists_on, speed_mps


class Refused(RuntimeError):
    """A precondition failed before any control was sent."""


@dataclass
class HeightPolicy:
    """Height [m] (AC world Y of the car origin) for the teleport: explicit, else measured at the start of an earlier run, else the car's own height
    when it stands within cfg.height_max_gap_m of the start (plus cfg.teleport_clearance_m)."""
    explicit: float = None
    learned: float = None

    def resolve(self, geometry, s0, packet, cfg):
        if self.explicit is not None:
            return float(self.explicit), 'explicit --height-m'
        if self.learned is not None:
            return self.learned, 'measured at the start of an earlier run'
        pos = np.array([packet['world_position_x'], packet['world_position_y']])
        s, e, _ = geometry.project(pos)
        gap = abs(geometry.progress(s0, s))
        z = packet.get('world_position_z')
        if z is None or gap > cfg.height_max_gap_m or abs(e) > 40.:
            raise Refused(f'the car is {gap:.0f} m (along the track) and {abs(e):.0f} m (sideways) from the start of the straight: the road height there is unknown. '
                          f'Drive or place the car on the straight (within {cfg.height_max_gap_m:.0f} m of its start, station {s0:.0f} m), or pass --height-m')
        return float(z) + cfg.teleport_clearance_m, f'car position {gap:.0f} m from the start, plus {cfg.teleport_clearance_m:g} m clearance'

    def learn(self, trace, cfg):
        d, z, v, out = trace.notes.get('d'), trace.array('z'), trace.array('v'), trace.array('tyres_out')
        if d is None:
            return
        d = np.array([np.nan if x is None else x for x in d], dtype=float)
        ok = np.isfinite(d) & (np.abs(d) <= 25.) & np.isfinite(z) & (v > 10.) & (np.nan_to_num(out, nan=1.) == 0)
        if ok.sum() >= 3:
            self.learned = float(z[ok].mean())


@dataclass
class Context:
    cfg: ProbeConfig
    link_factory: object                  # () -> Link
    geometry: object
    straight: object
    steering: object
    teleport: object                      # Teleport or None
    ask: object = input
    say: object = print
    heights: HeightPolicy = field(default_factory=HeightPolicy)
    clock: object = time.monotonic
    raw: object = None                    # callable(block, packet) or None
    static_info: dict = field(default_factory=dict)

    @property
    def s_start(self):
        return self.straight.station(self.cfg.start_offset_m)

    @property
    def length(self):
        return self.straight.length_m - self.cfg.start_offset_m

    def new_link(self, block):
        link = self.link_factory()
        if self.raw is not None:
            link.tap = lambda p, _b=block: self.raw(_b, p)
        return link


def preflight_packets(ctx, assists_confirmed):
    """Read a few samples with no control: the plugin's packet must carry what the probe needs, the timing must be 25 Hz, and the aids must not be on.
    Returns the assist block of the result."""
    cfg = ctx.cfg
    with ctx.new_link('preflight') as link:
        packets = []
        while len(packets) < 6:
            packets += link.read(cfg.handshake_s)
        flags = assist_flags(packets[-1])
        dt = float(np.median(np.diff([p['timestamp_ac'] for p in packets])))
        info = {'telemetry_flags': flags, 'confirmed_off_by_user': bool(assists_confirmed), 'sample_dt_s': dt, 'static_info_autoShifterOn': ctx.static_info.get('autoShifterOn')}
        if assists_on(flags):
            raise Refused(f'telemetry says an electronic aid is ON {flags}: switch ABS / TC / stability control off in the game and start again')
        if not flags and not assists_confirmed:
            raise Refused('the plugin does not report ABS / TC (no such key in its packet), so the probe cannot check them: switch them off in the game and pass '
                          '--assists-off-confirmed (or answer YES when asked)')
        if not .02 <= dt <= .08:
            raise Refused(f'telemetry runs at {1 / dt:.1f} Hz, expected 25 Hz (ego_sampling_freq)')
        raw_speed, v = packets[-1].get('speed'), speed_mps(packets[-1])
        info['speed_field_ratio'] = None if not raw_speed or v < 1. else float(raw_speed / v)
        info['moving_at_start'] = bool(v > .5)
        info['keys_missing'] = [k for k in ('CamberRad', 'SuspensionTravel', 'tyres_load', 'pitch', 'cgHeight') if k not in packets[-1]]
        return info, packets[-1]


def run_straight(ctx, spec, label, *, setup_tag=None, wing=None):
    """One teleported run on the straight. Returns the run record (trace, events, abort reason). Never raises for a failed run: the failure is the record."""
    cfg = ctx.cfg
    rec = {'id': label, 'kind': spec.kind, 'spec': spec.to_dict(), 'setup_tag': setup_tag, 'wing_front_deg': wing, 'abort_reason': None, 'events': [], 'trace': None,
           'teleport': None, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S')}
    trace, run, failure = Trace(), None, None
    link = ctx.new_link(label)
    with link:
        try:
            first = link.read(cfg.handshake_s)[-1]
            height, source = ctx.heights.resolve(ctx.geometry, ctx.s_start, first, cfg)
            rec['teleport'] = {'height_m': height, 'source': source, 'station_m': ctx.s_start, 'speed_mps': spec.start_mps}
            ctx.say(f'  teleport to station {ctx.s_start:.0f} m at {spec.start_mps * 3.6:.0f} km/h (height {height:.2f} m: {source})')
            ctx.teleport.place(link, ctx.s_start, height, spec.start_mps)
            run = StraightRun(spec, ctx.geometry, ctx.s_start, ctx.length, cfg)
            while not run.done:
                packets = link.read()
                ctrl = RELEASED
                for p in packets:
                    ctrl = run.step(p)
                    trace.add(p, phase=run.phase, d=run.d, e=run.e, herr=run.herr)
                    if run.done:
                        break
                link.send(ctrl)
        except Refused as exc:
            failure = f'refused: {exc}'
        except Lost as exc:
            failure = f'telemetry: {exc}'
        except KeyboardInterrupt:
            failure = 'interrupted by the user (Ctrl+C)'
        except (RuntimeError, ValueError, OSError) as exc:
            failure = f'{type(exc).__name__}: {exc}'
        if failure is not None and link.sent:       # nothing was commanded yet (refused before the teleport): the car is not ours to brake
            rec['stop'] = safe_stop(link, cfg.safe_stop_pedal, cfg.safe_stop_s, on_packet=lambda p: trace.add(p, phase='safe_stop'))
        elif failure is None:
            link.release()
    rec['abort_reason'] = failure or (run.abort_reason if run is not None else None)
    rec['events'] = run.events if run is not None else []
    rec['trace'] = trace.to_dict()
    if run is not None and trace.n:
        ctx.heights.learn(trace, cfg)
    ctx.say(f'  {label}: {"ABORTED: " + rec["abort_reason"] if rec["abort_reason"] else "done"}; {trace.n} samples'
            + (f'; top speed {np.nanmax(trace.array("v")) * 3.6:.0f} km/h' if trace.n else ''))
    return rec


def measure_static(ctx, label):
    """Stationary block: wait until the car has stood still for cfg.static_settle_s, then take cfg.static_samples samples. Returns (summary, trace dict);
    raises ValueError if the car does not stand still within cfg.static_max_s."""
    cfg = ctx.cfg
    settle_n, trace, still = int(cfg.static_settle_s / .04), Trace(), 0
    end = ctx.clock() + cfg.static_max_s
    with ctx.new_link(label) as link:
        link.read(cfg.handshake_s)
        while ctx.clock() < end and still < settle_n + cfg.static_samples:
            for p in link.read():
                trace.add(p)
                still = still + 1 if speed_mps(p) < cfg.static_speed_mps else 0
            link.send(RELEASED)
    if still < settle_n + cfg.static_samples:
        raise ValueError(f'the car did not stand still for {cfg.static_settle_s + cfg.static_samples * .04:.1f} s within {cfg.static_max_s:g} s (speed above {cfg.static_speed_mps} m/s)')
    return static_fits.static_summary(trace, cfg), trace.to_dict()


def changed(a, b, cfg, keys=('camber_rad', 'travel_m')):
    """True if two stationary summaries differ in some wheel camber / travel, pitch or toe by more than cfg.min_change (a setup change took effect)."""
    for key in keys:
        for w in a[key]:
            if a[key][w] is not None and b[key][w] is not None and abs(a[key][w] - b[key][w]) > cfg.min_change:
                return True
    for key in ('pitch_rad', 'toe_total_front_rad', 'toe_total_rear_rad'):
        if a.get(key) is not None and b.get(key) is not None and abs(a[key] - b[key]) > cfg.min_change:
            return True
    return False


def moving_specs(cfg, tests):
    """[(label, RunSpec)] of the brake and power tests."""
    out = []
    if 'brake' in tests:
        for pedal in cfg.brake_pedals:
            out.append((f'brake-{pedal:g}', RunSpec('brake', cfg.brake_start_kmh / 3.6, cfg.brake_target_kmh / 3.6, brake_pedal=pedal, brake_end_mps=cfg.brake_end_kmh / 3.6,
                                                    label=f'brake pedal {pedal:g}')))
    if 'power' in tests:
        out.append(('power', RunSpec('power', cfg.power_start_kmh / 3.6, cfg.power_target_kmh / 3.6, label='full throttle')))
    return out


def wing_spec(cfg):
    return RunSpec('wing', cfg.wing_start_kmh / 3.6, cfg.wing_kmh / 3.6, hold_s=cfg.wing_hold_s, label=f'hold {cfg.wing_kmh:g} km/h')


def setup_flow(ctx, plans, result):
    """The setup test, one file after the other (the order of the plan, the default first). The user loads the file in the game's setup screen and drives out
    of the garage (the game applies a loaded setup when the car leaves the garage: PLACEHOLDER, not verified); the probe then measures the standing car
    (`measure_static`), and for the files that also drive (the default and the wing files) teleports it onto the straight for a speed-hold run.
    Answers at the prompt: Enter = go, 'skip' = leave this file out, 'q' = stop the test. Returns False if the user stopped it (or stopped after an
    aborted run), True otherwise; a file whose measurement failed is a warning in the result, not an error."""
    cfg = ctx.cfg
    attempts = max(1, cfg.static_attempts)
    default_static = None
    for plan in plans:
        ctx.say('')
        ctx.say(f'=== file {plan.n}/{len(plans)}: {plan.stem}  ({plan.describe()}) ===')
        ctx.say(f'  in the game: Garage > Setup > Load > {plan.stem} > Drive; stop the car where it stands (pit lane or track)')
        answer = ctx.ask(f'  press Enter when {plan.stem} is loaded and the car stands still ("skip" = leave this file out, "q" = stop the test): ').strip().lower()
        if answer == 'q':
            result['warnings'].append(f'setup test stopped by the user before {plan.stem}')
            return False
        if answer == 'skip':
            result['warnings'].append(f'setup file {plan.stem}: skipped by the user')
            continue
        summary, trace = None, None
        must_change = plan.varies not in (None, 'wing_front')
        for attempt in range(1, attempts + 1):
            try:
                summary, trace = measure_static(ctx, f'static-{plan.tag}')
            except (ValueError, Lost) as exc:
                summary, trace = None, None
                ctx.say(f'  stationary measurement failed: {exc}')
                if attempt == attempts or ctx.ask('  Enter = try again (is the car out of the garage and standing?), "skip" = give up on this file: ').strip().lower() == 'skip':
                    result['warnings'].append(f'setup file {plan.stem}: stationary measurement failed: {exc}')
                    break
                continue
            if plan.varies is None:
                default_static = summary
            if must_change and default_static is not None and not changed(summary, default_static, cfg) and attempt < attempts:
                if ctx.ask('  nothing changed against the default: is the file really loaded? Enter = measure again (load it first), "keep" = accept: ').strip().lower() != 'keep':
                    continue
            break
        if summary is not None and must_change and default_static is not None and not changed(summary, default_static, cfg):
            result['warnings'].append(f'setup file {plan.stem}: no camber / toe / travel / pitch change against the default: the setup was probably not applied; its fit points are not valid')
        result['statics'].append({'tag': plan.tag, 'varies': plan.varies, 'items': plan.items, 'changes': plan.changes, 'file': plan.filename, 'static': summary,
                                  'trace_n': None if trace is None else trace['n']})
        if plan.drives:
            r = run_straight(ctx, wing_spec(cfg), f'wing-{plan.tag}', setup_tag=plan.tag, wing=plan.items['wing_front'])
            result['runs'].append(r)
            if r['abort_reason'] and not ctx.ask('  that run was aborted. Continue with the next file? [y/N]: ').strip().lower().startswith('y'):
                result['errors'].append('stopped after an aborted wing run')
                return False
    return True


def moving_flow(ctx, tests, result):
    """The brake and power runs, each after an Enter from the user. Returns False if the user stops after an aborted run."""
    for label, spec in moving_specs(ctx.cfg, tests):
        ctx.say('')
        ctx.say(f'=== run {label}: {spec.label} ===')
        if ctx.ask(f'  the car will be teleported to the straight and driven ({"full throttle to " + str(round(spec.target_mps * 3.6)) + " km/h, then full brake" if spec.kind == "brake" else "full throttle"}). '
                   'Press Enter to start (type "q" to stop here): ').strip().lower() == 'q':
            result['warnings'].append('stopped by the user before ' + label)
            return False
        r = run_straight(ctx, spec, label)
        result['runs'].append(r)
        if r['abort_reason'] and not ctx.ask('  that run was aborted. Continue with the next run? [y/N]: ').strip().lower().startswith('y'):
            result['errors'].append(f'stopped after the aborted run {label}')
            return False
    return True


def finish(result, cfg, replica_ok):
    """Fits, recommendations and warnings of a result (also used by --analyze)."""
    fits, warns = analysis.analyze(result, cfg, replica_ok)
    result['fits'] = _strip(fits)
    result['recommendations'] = report.recommendations(fits, cfg)
    result.setdefault('warnings', []).extend(w for w in warns if w not in result['warnings'])
    return result


def _strip(obj):
    """Fits dicts without the numpy arrays and private entries, JSON-ready."""
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not str(k).startswith('_')}
    if isinstance(obj, (list, tuple)):
        return [_strip(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_strip(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and (obj != obj or obj in (float('inf'), float('-inf'))):
        return None
    return obj
