"""`python -m rlsetup.assetto.car_probe`: offline plan by default, `--execute` drives the car in the running game.

Tests (--tests brake,power,setup, in this order; default brake,power):
  brake   teleport to the start of the longest straight, full throttle to ~300 km/h, full brake to ~100 km/h; decel vs speed against the replica at the
          brake torques 3900 / 7800 / 15600 N m
  power   the same straight, full throttle from ~100 km/h through the gears; acceleration vs speed against the replica with Jad's turbo law and with ctrl_turbo0.ini
  setup   camber / toe / rod / wing clicks: the probe writes 11 setup files (from a template the game saved), you load them one by one in the game; the
          probe reads static camber, toe and ride height from the standing car and the wing at 250 km/h, against the replica's translation (rlsetup/ac/translate.py).
          `python -m rlsetup.assetto.car_probe --tests setup` (no --execute) prints the exact in-game steps.

Nothing connects or drives without --execute. The aids ABS / TC / stability must be OFF and the automatic gearbox ON (you confirm) when the car is driven
(brake, power, the wing runs of setup). Outputs (never overwritten): <output>.json (full result with the sample traces), <output>_summary.txt,
<output>_trace.jsonl (every packet).
"""
import argparse
import ast
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

from . import report, session, setups as setups_mod, track as track_mod
from .config import CAR_NAME, DEFAULT_TESTS, SETUP_ITEMS, TESTS, ProbeConfig

SCHEMA = 'rlsetup.ac.car_probe.v1'
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACK_JSON = REPO_ROOT / 'runs' / 'ac' / 'ac-track.json'


def parse_list(text, allowed, what):
    items = [x.strip() for x in text.split(',') if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad or not items:
        raise ValueError(f'unknown {what} {bad or text!r}; choose from {", ".join(allowed)}')
    return tuple(x for x in allowed if x in items)             # canonical order


def apply_overrides(cfg, pairs):
    """ProbeConfig with `--set name=value` pairs applied (value = Python literal; a tuple field takes 1.0,0.4)."""
    changes = {}
    fields = ProbeConfig.__dataclass_fields__
    for pair in pairs or []:
        name, _, raw = pair.partition('=')
        if name not in fields:
            raise ValueError(f'--set: unknown ProbeConfig field {name!r}')
        try:
            value = ast.literal_eval(raw)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f'--set {pair!r}: the value must be a Python literal (1.0, 280, 1.0,0.4): {exc}') from exc
        if isinstance(getattr(cfg, name), tuple) and not isinstance(value, tuple):
            value = (value,)
        changes[name] = value
    return replace(cfg, **changes)


def build_parser():
    p = argparse.ArgumentParser(prog='python -m rlsetup.assetto.car_probe', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tests', default=','.join(DEFAULT_TESTS), help='comma list of brake,power,setup (default brake,power)')
    p.add_argument('--setup-items', default=','.join(SETUP_ITEMS), help='setup test items: camber,toe,rod,wing (default all four; without wing the car is not driven)')
    p.add_argument('--execute', action='store_true', help='connect to the game and drive (default: print the plan only)')
    p.add_argument('--host', help='AC host (default AC_HOST, else 127.0.0.1)')
    p.add_argument('--calibration', type=Path, help='steering calibration JSON of this PC (ac_calibrate.ps1); needed for the moving and setup tests')
    p.add_argument('--teleport-dir', type=Path, help='folder of the CSP rl_teleport app (AC\\apps\\lua\\rl_teleport); needed when the car is driven (brake, power, the wing runs of setup)')
    p.add_argument('--output', type=Path, help='result JSON (default runs/windows/ac/car_probe_<stamp>.json; never overwritten)')
    p.add_argument('--track-json', type=Path, help='offline plan only: track data (inspect --include-track report); default runs/ac/ac-track.json if present')
    p.add_argument('--template', help='setup test: the default setup saved by the game (file path, or a name in the setups folder; default rlprobe_template; none = partial 15-knob files, unverified to load)')
    p.add_argument('--docs-dir', type=Path, help='the "Assetto Corsa" documents folder (default: detected, or AC_DOCS)')
    p.add_argument('--no-generic', action='store_true', help='setup test: write the setup files only to the track folder, not also to "generic"')
    p.add_argument('--height-m', type=float, help='road height [m] of the straight start for the teleport (default: measured / taken from the car position)')
    p.add_argument('--assists-off-confirmed', action='store_true', help='you have switched ABS, TC and stability control off (the plugin cannot report them)')
    p.add_argument('--at-controls', action='store_true', help='you are at the keyboard, ready to stop the game: there is no server watchdog')
    p.add_argument('--allow-other-car', action='store_true', help=f'do not insist on {CAR_NAME}')
    p.add_argument('--no-replica', action='store_true', help='measurements only, no replica comparison')
    p.add_argument('--analyze', type=Path, help='re-run the fits (and the replica comparison) on a saved result JSON; writes <name>_analysis.json / _summary.txt')
    p.add_argument('--set', action='append', metavar='NAME=VALUE', help='override a ProbeConfig field, e.g. --set brake_pedals=1.0,0.4 --set brake_target_kmh=280')
    p.add_argument('--json', action='store_true', help='plan: print JSON instead of text')
    return p


# --- offline plan ------------------------------------------------------------------------------------------------------------------------
def make_plan(args, cfg):
    """The plan as a dict, without any connection and without writing a file."""
    from . import replica
    tests = parse_list(args.tests, TESTS, 'test')
    groups = parse_list(args.setup_items, SETUP_ITEMS, 'setup item')
    docs = args.docs_dir or setups_mod.ac_docs_dir()
    plan = {'offline_plan': True, 'tests': list(tests), 'config': cfg.to_dict(), 'ac_documents': str(docs), 'steps': []}
    ok, why = replica.available()
    plan['replica'] = {'available': bool(ok and not args.no_replica), 'reason': '' if ok else why}
    track_path = args.track_json or (DEFAULT_TRACK_JSON if DEFAULT_TRACK_JSON.is_file() else None)
    drives = _drives(tests, groups)
    if drives:
        plan['straight'] = None
        if track_path:
            try:
                geo = track_mod.make_geometry(track_mod.load_track_json(track_path))
                found = track_mod.find_straights(geo, kappa_max=cfg.straight_kappa_max, smooth_m=cfg.straight_smooth_m, min_length_m=cfg.straight_min_m)
                plan['straight'] = {'source': str(track_path), 'candidates': [s.to_dict() for s in found], 'track_length_m': geo.length}
            except (OSError, ValueError) as exc:
                plan['straight'] = {'source': str(track_path), 'error': str(exc)}
        else:
            plan['straight'] = {'note': 'no track data offline: the straight is found from the live get_track_info when executing'}
    for label, spec in session.moving_specs(cfg, tests):
        plan['steps'].append({'run': label, **spec.to_dict()})
    if 'setup' in tests:
        base, template, template_text = _template_base(args, docs)
        bounds = setups_mod.SetupBounds.load()
        plans = setups_mod.plan_setups(base, cfg, groups, bounds)
        dirs = setups_mod.setup_dirs(CAR_NAME, 'ks_barcelona', 'layout_gp', docs, generic=not args.no_generic)
        plan['setup'] = {'template': template, 'template_found': template_text is not None, 'base_item_values': base, 'folders': [str(d) for d, _ in dirs],
                         'folder_note': 'track folder shown for ks_barcelona-layout_gp; the loaded track decides when executing', 'files': [p.to_dict() for p in plans],
                         'drives': [p.stem for p in plans if p.drives]}
        if 'wing' in groups:
            plan['steps'].append({'run': 'wing', **session.wing_spec(cfg).to_dict(), 'wings_deg': sorted({p.items['wing_front'] for p in plans if p.drives})})
        try:        # the hard rule, offline: every value of every file inside setup.ini MIN..MAX and on its grid
            plan['setup']['bounds_check'] = {'ok': True, 'source': bounds.source, 'files': len(plans),
                                             'sections_checked': setups_mod.check_all(plans, CAR_NAME, template_text, bounds)}
        except setups_mod.SetupBoundsError as exc:
            plan['setup']['bounds_check'] = {'ok': False, 'source': bounds.source, 'error': str(exc)}
    plan['requires'] = ['--execute'] + (['--assists-off-confirmed (or YES when asked)', '--at-controls (or GO when asked)'] if drives else []) + (
        ['--calibration steering.json'] if drives or 'setup' in tests else []) + (['--teleport-dir <AC>\\apps\\lua\\rl_teleport'] if drives else [])
    plan['outputs'] = ['<output>.json', '<output>_summary.txt', '<output>_trace.jsonl']
    return plan


def _drives(tests, groups):
    """True if the car is driven: the brake and power tests, and the wing runs of the setup test."""
    return bool({'brake', 'power'} & set(tests)) or ('setup' in tests and 'wing' in groups)


def _template_base(args, docs):
    """(base item values, description, template text or None) from the template file if it exists, else the fallback defaults."""
    cand = setups_mod.find_template(args.template, docs, CAR_NAME)
    if cand is not None:
        text = setups_mod.read_template(cand)
        base, notes = setups_mod.template_defaults(text)
        for k, v in setups_mod.fallback_defaults().items():
            base.setdefault(k, v)
        return base, f'{cand}' + (f' ({"; ".join(notes)})' if notes else ''), text
    return setups_mod.fallback_defaults(), 'none yet (do the first IN THE GAME step below; without a template partial files of our 15 knobs are written, unverified to load)', None


def plan_text(plan):
    L = ['AC car probe: OFFLINE PLAN (nothing is connected, driven or written)', '']
    L.append(f'tests: {", ".join(plan["tests"])}')
    L.append(f'replica comparison here: {"yes" if plan["replica"]["available"] else "no (" + (plan["replica"]["reason"] or "--no-replica") + "); --analyze on the Mac finishes it"}')
    s = plan.get('straight')
    if s:
        if s.get('candidates'):
            c = s['candidates'][0]
            L.append(f'longest straight in {s["source"]}: station {c["start_m"]:.0f} m, {c["length_m"]:.0f} m, narrowest {c["width_min_m"]:.1f} m (track {s["track_length_m"]:.0f} m)')
        else:
            L.append(f'straight: {s.get("error") or s.get("note") or "none long enough in " + str(s.get("source"))}')
    cfg = plan['config']
    for st in plan['steps']:
        if st.get('kind') == 'brake':
            L.append(f'- {st["run"]}: teleport at {st["start_mps"] * 3.6:.0f} km/h, full throttle to {st["target_mps"] * 3.6:.0f} km/h, brake pedal {st["brake_pedal"]:g} down to {st["brake_end_mps"] * 3.6:.0f} km/h, stop')
        elif st.get('kind') == 'power':
            L.append(f'- {st["run"]}: teleport at {st["start_mps"] * 3.6:.0f} km/h, full throttle to {st["target_mps"] * 3.6:.0f} km/h (or the end of the straight), brake, stop')
    if plan.get('setup'):
        L += _setup_plan_lines(plan)
    L += ['', 'guards: abort + brake + release on tyres off the track, offset > %.0f m, heading error > %.2f rad, speed > %.0f m/s, no telemetry for %.1f s, run > %.0f s; the pedals are released on every exit'
          % (cfg['max_offset_m'], cfg['max_heading_err_rad'], cfg['max_speed_mps'], cfg['freshness_s'], cfg['max_run_s'])]
    L += ['to run: ' + ' '.join(plan['requires']), 'outputs: ' + ', '.join(plan['outputs'])]
    return '\n'.join(L)


def _setup_plan_lines(plan):
    """The setup test of the offline plan, with the steps the human does in the game."""
    su, cfg = plan['setup'], plan['config']
    n, nd = len(su['files']), len(su['drives'])
    kinds = {}
    for f in su['files']:
        kinds[f['varies'] or 'default'] = kinds.get(f['varies'] or 'default', 0) + 1
    kind_text = ', '.join(f'{v} {k.replace("_", " ")}' for k, v in kinds.items())
    L = ['', f'TEST 3, SETUP CLICKS: {n} setup files ({kind_text}); template: {su["template"]}',
         f'  files go to: {"; ".join(su["folders"])}   (AC documents: {plan["ac_documents"]})']
    L += ['  IN THE GAME, once: Setup screen > reset to the default setup > Save it as "rlprobe_template" (the probe makes all other files from it).',
          f'  IN THE GAME, for each of the {n} files (the probe names the next one): Garage > Setup > Load > <file> > Drive; let the car stand still; press Enter in the terminal.']
    if nd:
        L.append(f'  {nd} of the files ({", ".join(su["drives"])}) also make one short run: the probe teleports the car onto the straight, holds {cfg["wing_kmh"]:.0f} km/h for '
                 f'{cfg["wing_hold_s"]:g} s and stops it (answer YES / GO at the start; keep the AC window uncovered).')
    L.append('  then read <output>_summary.txt: static camber / toe per click, ride height per rod unit, wing downforce, each with the AcCarConfig parameter to set.')
    bc = su['bounds_check']
    L.append(f'  setup.ini check ({bc["source"]}): ' + (f'OK, {bc["sections_checked"]} values in {bc["files"]} files all inside MIN..MAX and on the grid' if bc['ok'] else 'FAILED, --execute would refuse: ' + bc['error']))
    for f in su['files']:
        L.append(f'    {f["file"]}: ' + ('default' if not f['changes'] else ', '.join(f'{k} {v:g}' for k, v in f['changes'].items())) + ('  [+ run]' if 'wing' in f['measures'] else ''))
    return L


# --- execute -----------------------------------------------------------------------------------------------------------------------------
def _stamp():
    return time.strftime('%Y%m%d_%H%M%S')


def _provenance():
    from rlsetup import provenance
    out = {'rlsetup': provenance.git_state(REPO_ROOT)}
    pkg = Path(__file__).resolve().parent
    out['car_probe_sources_sha256'] = {p.name: provenance.sha256_file(p) for p in sorted(pkg.glob('*.py'))}
    try:
        out['ocd_first_lap'] = provenance.git_state(provenance.ocd_first_lap_root())
    except Exception as exc:                                    # noqa: BLE001 - the Windows PC may run without ocd_lap
        out['ocd_first_lap'] = {'error': f'{type(exc).__name__}: {exc}'}
    return out


def _write_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(session._strip(obj), allow_nan=False, separators=(',', ':')), encoding='utf-8')     # _strip: NaN -> null, numpy -> python: a bad fit must not lose the measurements
    os.replace(tmp, path)


def execute(args, cfg, *, hooks=None):
    """Run the probe. `hooks` (tests): dict with 'queries' (name -> dict), 'link_factory', 'teleporter', 'ask', 'say', 'clock'. Returns (result, exit_code)."""
    from . import replica
    hooks = hooks or {}
    say, ask = hooks.get('say', print), hooks.get('ask', input)
    tests = parse_list(args.tests, TESTS, 'test')
    groups = parse_list(args.setup_items, SETUP_ITEMS, 'setup item')
    drives = _drives(tests, groups)
    stamp = _stamp()
    out = args.output or REPO_ROOT / 'runs' / 'windows' / 'ac' / f'car_probe_{stamp}.json'
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out.with_name(out.stem + '_summary.txt')
    trace_path = out.with_name(out.stem + '_trace.jsonl')
    for pth in (out, summary_path, trace_path):                  # reserved before any network activity; nothing existing is touched
        with pth.open('x'):
            pass
    result = {'schema': SCHEMA, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'tests': list(tests), 'setup_items': list(groups), 'config': cfg.to_dict(),
              'provenance': _provenance(), 'identity': {}, 'assists': {}, 'runs': [], 'statics': [], 'warnings': [], 'errors': [], 'fits': None, 'recommendations': []}
    code = 1
    raw = trace_path.open('w', encoding='utf-8')
    try:
        result['replica'] = {'requested': not args.no_replica}
        replica_ok = False
        if not args.no_replica:
            replica_ok, why = replica.available()
            result['replica']['available'], result['replica']['reason'] = bool(replica_ok), why
        ctx = _preflight(args, cfg, hooks, tests, groups, drives, result, say, ask,
                         raw=lambda block, p: (raw.write(json.dumps({'block': block, 'telemetry': p}, allow_nan=False, separators=(',', ':')) + '\n'), raw.flush()))
        complete = session.moving_flow(ctx, tests, result) if {'brake', 'power'} & set(tests) else True
        if 'setup' in tests and complete:
            complete = _setup_test(args, ctx, groups, result, say, ask)
        code = 0 if complete and not any(r['abort_reason'] for r in result['runs']) and all(st['static'] for st in result['statics']) else 2
    except session.Refused as exc:
        result['errors'].append(f'refused: {exc}')
        say(f'REFUSED: {exc}')
    except (OSError, ValueError, KeyError, RuntimeError, session.Lost) as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
        say(f'ERROR: {type(exc).__name__}: {exc}')
    except KeyboardInterrupt:
        result['errors'].append('interrupted by the user')
    finally:
        raw.close()
        result['completed_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        try:
            session.finish(result, cfg, bool(result.get('replica', {}).get('available')))
        except Exception as exc:                                # noqa: BLE001 - a failed fit must not lose the measurements
            result['errors'].append(f'fits failed: {type(exc).__name__}: {exc}')
        _write_json(out, result)
        summary_path.write_text(report.summary_text(result), encoding='utf-8')
    say('')
    say(report.summary_text(result))
    say(f'result: {out}\nsummary: {summary_path}\nraw packets: {trace_path}')
    return result, code


def _preflight(args, cfg, hooks, tests, groups, moving, result, say, ask, raw):
    """Confirmations, server and car checks, track and straight, steering map, teleport app; returns the Context. `moving` = the car is driven (brake,
    power, the wing runs of the setup test): then the aids confirmation, the 100 / 25 Hz server, the gearbox, the straight and the teleport are needed. The
    setup test's standing blocks need only the telemetry and the steering calibration (neutral steering while standing)."""
    from ..driving import SteeringMap, Teleporter
    from ..management import ConnectionConfig, ManagementClient
    host = args.host or os.environ.get('AC_HOST') or '127.0.0.1'
    cfg = replace(cfg, host=host)
    confirmed = bool(args.assists_off_confirmed)
    if moving:
        if not confirmed:
            if ask('ABS, TC and stability control must be OFF and the automatic gearbox ON in the game (the plugin cannot report the aids). Type YES to confirm: ').strip() != 'YES':
                raise session.Refused('aids not confirmed off')
            confirmed = True
        if not args.at_controls:
            what = ('at full throttle up to ~%.0f km/h and braked' % cfg.brake_target_kmh if {'brake', 'power'} & set(tests)
                    else 'on the straight up to ~%.0f km/h (the wing runs) and braked' % cfg.wing_kmh)
            if ask(f'The car will be driven {what}. There is no watchdog on the server: be at the keyboard, ready to stop AC. Type GO: ').strip() != 'GO':
                raise session.Refused('not at the controls')
    if hooks.get('queries'):
        get = lambda name: hooks['queries'][name]
    else:
        get = ManagementClient(ConnectionConfig(host, port=cfg.management_port, timeout_s=5.)).query
    server, static = get('get_config'), get('get_static_info')
    result['identity'] = {'car': static.get('CarName'), 'track': static.get('TrackName'), 'layout': static.get('TrackConfiguration'), 'track_length_m': static.get('TrackLength'),
                          'autoShifterOn': static.get('autoShifterOn'), 'host': host, 'server': {k: server.get(k) for k in ('sampling_freq', 'ego_sampling_freq', 'vjoy_executed_by_server')}}
    if static.get('CarName') != CAR_NAME and not args.allow_other_car:
        raise session.Refused(f'the loaded car is {static.get("CarName")!r}, the probe measures {CAR_NAME!r} (--allow-other-car to override)')
    if moving:
        if server.get('sampling_freq') != 100 or server.get('ego_sampling_freq') != 25 or server.get('vjoy_executed_by_server') is not True:
            raise session.Refused('needs the verified 100 / 25 Hz server-side vJoy configuration (install_ac_plugin.ps1)')
        if static.get('autoShifterOn') != 1:
            raise session.Refused('the automatic gearbox must be ON (autoShifterOn = 1): the power test is the car\'s normal gear sequence, the probe never shifts')
    steering = None
    if args.calibration:
        steering = SteeringMap(json.loads(Path(args.calibration).read_text()))
        steering.verify(static, server, steering.data['setup_id'])
    elif moving or 'setup' in tests:
        raise session.Refused('--calibration steering.json is needed for the moving and setup tests (run platforms\\windows\\ac\\ac_calibrate.ps1 on this PC)')
    geometry = straight = teleport = None
    if moving:
        track = get('get_track_info')
        geometry = track_mod.make_geometry(track)
        found = track_mod.find_straights(geometry, kappa_max=cfg.straight_kappa_max, smooth_m=cfg.straight_smooth_m, min_length_m=cfg.straight_min_m)
        if not found:
            raise session.Refused(f'no straight of at least {cfg.straight_min_m:g} m on {static.get("TrackName")}')
        straight = found[0]
        result['straight'] = {**straight.to_dict(), 'others': [s.to_dict() for s in found[1:]], 'track_length_m': geometry.length}
        say(f'straight: station {straight.start_m:.0f} m, {straight.length_m:.0f} m long (curvature <= {straight.kappa_max:.1e} 1/m), narrowest {straight.width_min_m:.1f} m')
        tp = hooks.get('teleporter')
        if tp is None:
            if not args.teleport_dir:
                raise session.Refused('--teleport-dir (the CSP rl_teleport app folder) is needed for the moving tests')
            try:
                tp = Teleporter(args.teleport_dir)
            except FileNotFoundError as exc:
                raise session.Refused(str(exc))
        teleport = session.Teleport(tp, geometry, cfg)
    factory = hooks.get('link_factory') or (lambda: session.Link(cfg, steering))
    ctx = session.Context(cfg=cfg, link_factory=factory, geometry=geometry, straight=straight, steering=steering, teleport=teleport, ask=ask, say=say,
                          heights=session.HeightPolicy(explicit=args.height_m), raw=raw, static_info=static)
    if hooks.get('clock'):
        ctx.clock = hooks['clock']
    info, _ = session.preflight_packets(ctx, confirmed or not moving)      # the aids do not matter for the stationary measurements
    info['confirmed_off_by_user'] = confirmed
    result['assists'] = info
    say(f'telemetry ok: {1 / info["sample_dt_s"]:.1f} Hz, aids flags in the packet: {info["telemetry_flags"] or "none (confirmed off by you)"}')
    if info['keys_missing']:
        result['warnings'].append(f'telemetry packet lacks {info["keys_missing"]}: the related fits will be empty')
    return ctx


def _setup_test(args, ctx, groups, result, say, ask):
    """Test 3: find the template (or ask the user to save one in the game), write the setup files (all values checked against setup.ini before the first is
    written), then run `session.setup_flow`. Returns False if the user stopped the test."""
    cfg = ctx.cfg
    ident = result['identity']
    car = ident['car'] or CAR_NAME
    docs = args.docs_dir or setups_mod.ac_docs_dir()
    dirs = setups_mod.setup_dirs(car, ident['track'], ident['layout'], docs, generic=not args.no_generic)
    tpath = setups_mod.find_template(args.template, docs, car, dirs)
    template_text = None
    if tpath is None:
        ans = ask(f'No template setup found. In the game open the setup screen, reset to the car\'s default, Save as "{setups_mod.TEMPLATE_NAME}", then press Enter '
                  '(type "partial" to use our 15-knob files instead: UNVERIFIED that the game loads them): ').strip().lower()
        if ans != 'partial':
            tpath = setups_mod.find_template(args.template, docs, car, dirs)
            if tpath is None:
                raise session.Refused(f'template {args.template or setups_mod.TEMPLATE_NAME}.ini not found in {[str(d) for d, _ in dirs]} or any other folder of {car}')
    if tpath is not None:
        template_text = setups_mod.read_template(tpath)
        base, notes = setups_mod.template_defaults(template_text)
        for k, v in setups_mod.fallback_defaults().items():
            base.setdefault(k, v)
        result['warnings'].extend(f'template: {n}' for n in notes)
    else:
        base = setups_mod.fallback_defaults()
        result['warnings'].append('setup files are our partial 15-knob text (no template): UNVERIFIED that the game loads them')
    bounds = setups_mod.SetupBounds.load()
    plans = setups_mod.plan_setups(base, cfg, groups, bounds)
    try:       # Ibrahim's rule: all values inside setup.ini MIN..MAX and on its grid, asserted for ALL files before the first is written
        n_checked = setups_mod.check_all(plans, car, template_text, bounds)
        result['warnings'].extend(f'template entry kept as the game saved it (not judged by setup.ini): {n}'
                                  for n in setups_mod.template_notes(template_text, bounds))
        written = setups_mod.write_files(plans, car, dirs, template_text, bounds)
    except setups_mod.SetupBoundsError as exc:
        raise session.Refused(f'{exc}\n  (the template is the default setup saved by the game: a value off the grid there must be moved in the game and the template saved again)')
    result['setup_files'] = {'template': str(tpath) if tpath else None, 'bounds_check': {'ok': True, 'source': bounds.source, 'sections_checked': n_checked, 'files': len(plans)},
                             'base_item_values': base, 'folders': [str(d) for d, _ in dirs], 'written': written, 'plans': [p.to_dict() for p in plans],
                             'mode': written[0]['mode'] if written else None}
    say(f'AC documents: {docs}')
    say(f'setup.ini check: {n_checked} values in {len(plans)} files inside MIN..MAX and on the grid (checked before writing)')
    say('setup files written to: ' + '; '.join(str(d) for d, _ in dirs))
    say(f'{len(plans)} files {plans[0].filename} ... {plans[-1].filename}; mode: {result["setup_files"]["mode"]}')
    say('base item values: ' + ', '.join(f'{k}={v:g}' for k, v in base.items()))
    return session.setup_flow(ctx, plans, result)


# --- analyze -----------------------------------------------------------------------------------------------------------------------------
def analyze_file(args, cfg, say=print):
    from . import replica
    src = Path(args.analyze)
    result = json.loads(src.read_text())
    if result.get('schema') != SCHEMA:
        raise ValueError(f'{src}: not a car probe result (schema {result.get("schema")!r})')
    saved = {k: (tuple(v) if isinstance(v, list) else v) for k, v in result['config'].items() if k in ProbeConfig.__dataclass_fields__}
    cfg = ProbeConfig(**saved)
    ok, why = (False, 'disabled by --no-replica') if args.no_replica else replica.available()
    result['replica'] = {'requested': not args.no_replica, 'available': bool(ok), 'reason': why}
    session.finish(result, cfg, bool(ok))
    result['analysis_of'] = str(src)
    out = src.with_name(src.stem + '_analysis.json')
    txt = src.with_name(src.stem + '_analysis_summary.txt')
    for p in (out, txt):
        with p.open('x'):
            pass
    _write_json(out, result)
    txt.write_text(report.summary_text(result), encoding='utf-8')
    say(report.summary_text(result))
    say(f'written: {out}\n         {txt}')
    return result


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = apply_overrides(ProbeConfig(), args.set)
        if args.analyze:
            analyze_file(args, cfg)
            return 0
        if not args.execute:
            plan = make_plan(args, cfg)
            print(json.dumps(plan, indent=2, allow_nan=False) if args.json else plan_text(plan))
            return 0
        _, code = execute(args, cfg)
        return code
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
