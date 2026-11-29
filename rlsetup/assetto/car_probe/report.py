"""From the fits to the answer: for every measured item the value to set and the exact config parameter / file it maps to, plus the plain-text summary.

Every parameter lives in `AcCarConfig` (rlsetup/ac/data.py; per process also through RLSETUP_AC_CONFIG='{"name": value}'); two findings have no
parameter and say so. `confidence` is 'high' / 'medium' / 'low' by the rules in `_conf_*` (thresholds PLACEHOLDER), 'none' if the data or the replica
is missing.
"""
import math

DATA = 'rlsetup/ac/data.py'
ENV = 'RLSETUP_AC_CONFIG'


def _current():
    from rlsetup.ac.data import AcCarConfig
    return AcCarConfig()


def _target(param, value):
    return {'file': DATA, 'parameter': f'AcCarConfig.{param}', 'env': f'{ENV}=\'{{"{param}": {value:g}}}\'' if isinstance(value, (int, float)) else None}


def _rec(item, value, unit, param, conf, evidence, action, *, current=None, file=DATA, parameter=None, extra=None):
    r = {'item': item, 'value': value, 'unit': unit, 'confidence': conf, 'evidence': evidence, 'action': action, 'current': current,
         'target': {'file': file, 'parameter': parameter if parameter is not None else (f'AcCarConfig.{param}' if param else None)}}
    if param and isinstance(value, (int, float)) and value is not None and not isinstance(value, bool):
        r['target']['env'] = f'{ENV}=\'{{"{param}": {value:g}}}\''
    if extra:
        r.update(extra)
    return r


def _fmt(v, nd=3):
    return 'n/a' if v is None else f'{v:.{nd}f}'


def recommendations(fits, cfg):
    cur = _current()
    out = []
    # --- brake torque -----------------------------------------------------------------------------------------------------
    b = fits.get('brake')
    if b and b.get('measured'):
        m = b['measured'][0]
        meas = ', '.join(f'{x["label"]}: peak {_fmt(x["peak_g"], 2)} g, mean {_fmt(x["mean_g"], 2)} g from {x["v_on_mps"] * 3.6:.0f} km/h in {x["duration_s"]:.1f} s / {x["distance_m"]:.0f} m' for x in b['measured'])
        if b.get('best'):
            best = b['best']
            conf = ('high' if best['discriminates'] and (best['error_pct_of_mean_decel'] or 99) <= 10 else 'medium' if best['discriminates'] else 'low')
            if b.get('abs_suspected'):
                conf = 'low'
            ev = (f'measured {meas}. Replica rms decel error {best["rms_g"]:.2f} g ({_fmt(best["error_pct_of_mean_decel"], 1)} % of the mean) at {best["torque_Nm"]:.0f} N m; '
                  f'runner-up {best["runner_up_torque_Nm"]:.0f} N m is {_fmt(best["separation_g"], 2)} g worse' + ('' if best['discriminates'] else ' (below the separation threshold: the candidates are not told apart, the tyre grip limits both)')
                  + (f'; continuous fit {b["continuous_fit_Nm"]:.0f} N m' if b.get('continuous_fit_Nm') else '') + ('; ABS suspected: result not valid' if b.get('abs_suspected') else ''))
            out.append(_rec('brake torque (whole car)', best['torque_Nm'], 'N m total (MAX_TORQUE x 1, x 2 or x 4)', 'brake_torque_total_Nm', conf, ev,
                            'keep' if abs(best['torque_Nm'] - cur.brake_torque_total_Nm) < 1 else 'set', current=cur.brake_torque_total_Nm))
        else:
            out.append(_rec('brake torque (whole car)', None, 'N m total', 'brake_torque_total_Nm', 'none',
                            f'measured {meas}. No replica on this machine: run `python -m rlsetup.assetto.car_probe --analyze <this json>` on the Mac '
                            f'(PYTHONPATH=<ocd_first_lap-f1>) to compare with 3900 / 7800 / 15600 N m.', 'analyze', current=cur.brake_torque_total_Nm))
    # --- power ------------------------------------------------------------------------------------------------------------
    p = fits.get('power')
    if p and p.get('runs'):
        r0 = p['runs'][0]['measured']
        meas = f'measured {r0["v_start_kmh"]:.0f} -> {r0["top_kmh"]:.0f} km/h in {r0["duration_s"]:.1f} s, times ' + ', '.join(
            f'{k:.0f} km/h {_fmt(v, 2)} s' for k, v in r0['time_to_kmh'].items() if v is not None)
        if p.get('best'):
            best = p['best']
            sep = best.get('separation_g')
            conf = 'high' if sep is not None and sep >= .05 and best['rms_g'] <= .5 else 'medium' if sep is not None and sep >= .02 else 'low'
            ev = f'{meas}. Rms acceleration error {best["rms_g"]:.2f} g for the best variant; ' + ', '.join(f'{k} {v:.2f} g' for k, v in best['rms_by_variant_g'].items())
            fr = [row.get('force_ratio') for row in p['runs'][0].get('fit', {}).get('variants', []) if row['variant'] == best['variant']]
            if fr and fr[0] is not None:
                ev += f'; wheel force measured / replica {fr[0]:.2f}'
            law, name = ('ac', "Jad's boost law (758 kW peak)") if best['variant'] == 'jad' else ('ctrl_turbo0', 'The ctrl_turbo0.ini law (about 531 kW peak)')
            out.append(_rec('engine power (turbo law)', law, f"AcCarConfig.turbo = '{law}': " + name, 'turbo', conf, ev + f'. {name} fits best.',
                            'keep' if cur.turbo == law else 'set', current=cur.turbo))
        else:
            out.append(_rec('engine power (turbo law)', None, 'boost law', 'turbo', 'none', f'{meas}. No replica on this machine: run --analyze on the Mac.', 'analyze', current=cur.turbo))
    # --- setup clicks -----------------------------------------------------------------------------------------------------
    s = fits.get('statics')
    if s:
        cam = s['camber']
        offs = [(a, cam[a].get('offset_deg_at_nominal_slope')) for a in ('front', 'rear') if cam[a].get('offset_deg_at_nominal_slope') is not None]
        if offs:
            val = sum(o for _, o in offs) / len(offs)
            good = all(cam[a].get('wheel_order_ok') and .9 <= cam[a].get('slope_ratio_to_nominal', 0) <= 1.1 for a, _ in offs)
            ev = '; '.join(f'{a}: free slope {_fmt(cam[a]["slope_deg_per_unit"], 4)} deg/unit (nominal 0.1), offset {_fmt(o, 2)} deg, rms {_fmt(cam[a]["rms_deg"], 3)} deg, sign {cam[a]["telemetry_sign"]:+.0f}'
                           for a, o in offs)
            if len(offs) == 2 and abs(offs[0][1] - offs[1][1]) > .2:
                ev += f'. Front and rear offsets differ by {abs(offs[0][1] - offs[1][1]):.2f} deg but AcCarConfig has one value: {offs[0][1]:.2f} front / {offs[1][1]:.2f} rear'
            out.append(_rec('camber zero offset', round(val, 3), 'deg (OCD camber = units / 10 + offset), measured standing', 'camber_zero_offset_deg', 'high' if good else 'medium', ev,
                            'keep' if abs(val - cur.camber_zero_offset_deg) < .05 else 'set', current=cur.camber_zero_offset_deg,
                            extra={'per_axle': {a: o for a, o in offs}, 'slope_nominal_used_in': 'rlsetup/ac/translate.py (cam / 10.)'}))
        toe = s['toe']
        for axle in ('front', 'rear'):
            t = toe[axle]
            if t.get('deg_per_unit_per_wheel') is None:
                continue
            conf = 'medium' if t.get('rms_deg') is not None and t['rms_deg'] < .02 and t['n_points'] >= 3 else 'low'
            ev = (f'total toe-out of the axle {t["slope_total_deg_per_unit"]:+.5f} deg per unit over {t["n_points"]} setups (rms {_fmt(t["rms_deg"], 4)} deg); '
                  f'per wheel {t["deg_per_unit_per_wheel"]:.5f} deg per unit' + (f'; {toe["note"]}' if toe.get('note') else ''))
            cur_v = cur.toe_deg_per_unit_front if axle == 'front' else cur.toe_deg_per_unit_rear
            out.append(_rec(f'toe {axle}: degrees per unit per wheel', round(t['deg_per_unit_per_wheel'], 5), 'deg per TOE_OUT unit (0.01 mm)', f'toe_deg_per_unit_{axle}', conf, ev,
                            'keep' if abs(t['deg_per_unit_per_wheel'] - cur_v) / cur_v < .1 else 'set', current=cur_v))
            cur_s = cur.toe_sign_front if axle == 'front' else cur.toe_sign_rear
            out.append(_rec(f'toe {axle}: sign of the item', t['sign'], '+1 = positive item value is toe-out', f'toe_sign_{axle}', conf,
                            f'{axle} slope {t["slope_total_deg_per_unit"]:+.5f} deg/unit in toe-out convention (front is toe-out by construction: it has no toe-in range)' if axle == 'rear' else
                            'front item 0..100 is toe-out (no toe-in range); handedness taken from this axle', 'keep' if t['sign'] == cur_s else 'set', current=cur_s))
        rod = s['rod']
        for axle in ('front', 'rear'):
            r = rod[axle]
            if r.get('rho') is None:
                continue
            ev = (f'rho by attitude/pitch {r["rho"]:.3f} ({r["rho_source"]}); by suspension travel {_fmt(r.get("rho_travel"), 3)}; by pitch {_fmt(r.get("rho_pitch"), 3)}; '
                  f'cgHeight {"moves" if r["cg_dynamic"] else "did not move"} with the rod; {r["n_points"]} setups')
            cur_v = cur.rod_to_height_front if axle == 'front' else cur.rod_to_height_rear
            agree = r.get('rho_travel') is not None and abs(r['rho'] - r['rho_travel']) < .15
            out.append(_rec(f'rod -> ride height, {axle}', round(r['rho'], 3), 'm of ride height per m of rod length', f'rod_to_height_{axle}', 'high' if agree and r['n_points'] >= 3 else 'medium', ev,
                            'keep' if abs(r['rho'] - cur_v) < .1 else 'set', current=cur_v))
    w = fits.get('wing')
    if w:
        off = w.get('offset')
        ratios = w.get('change_ratio_measured_over_replica', {})
        dw = w.get('default_wing_ratio', {})
        ev = ('front downforce change per wing, measured / replica: ' + ', '.join(f'{k} {_fmt(v, 2)}' for k, v in ratios.items())
              + ('; downforce at the default wing, measured / replica: ' + ', '.join(f'{k} {_fmt(v, 2)}' for k, v in dw.items()) if dw else '') + '. Per wing: '
              + '; '.join(f'{r["wing_front_deg"]:g} deg: front {_fmt(r.get("downforce_front_N"), 0)} N' + (f' (replica {r["replica"]["downforce_front_N"]:.0f})' if r.get('replica') else '') for r in w['wings']))
        if off:
            val = off['offset_deg'] if abs(off['offset_deg']) >= 1. else 0.
            ev += f'. AC wing law at the measured heights best matches with an offset of {off["offset_deg"]:+.1f} deg (rms {off["rms_N"]:.0f} N, gain {_fmt(off["gain"], 2)})'
            out.append(_rec('front wing angle offset', val, 'deg added to the item value', 'wing_angle_offset_deg', 'medium' if abs(off['offset_deg']) < 5 else 'low', ev,
                            'keep' if abs(val - cur.wing_angle_offset_deg) < .5 else 'set', current=cur.wing_angle_offset_deg))
        else:
            out.append(_rec('front wing angle offset', None, 'deg', 'wing_angle_offset_deg', 'none', ev + '. No replica / aero model here: --analyze on the Mac.', 'analyze', current=cur.wing_angle_offset_deg))
    chk = (s or {}).get('checks') if s else None
    if chk:
        ev = (f'mass {_fmt(chk.get("mass_kg"), 1)} kg (replica {chk.get("replica_mass_kg")}), front weight {_fmt(chk.get("front_weight_share"), 3)} (replica {chk.get("replica_front_weight_share")}), '
              f'CG height {_fmt(chk.get("cg_height_m"), 4)} m (replica {chk.get("replica_cg_height_m")}; the file comment reading would be {chk["cg_height_if_file_comment_m"]}), '
              f'rake {_fmt(chk.get("rake_mm"), 1)} mm (replica {chk.get("replica_rake_mm")}), ride heights from attitude {_fmt(chk.get("ride_height_front_mm"), 1)} / {_fmt(chk.get("ride_height_rear_mm"), 1)} mm, '
              'default camber ' + ', '.join(f'{a} {_fmt(v, 2)} deg' for a, v in chk['camber_deg'].items()))
        out.append(_rec('static checks of the default car', None, 'no parameter', None, 'info', ev, 'check',
                        file='data/ac/replica_f1modell_v2.json', parameter='ocd mass_vehicle_kg / cog.height_m / ac_knobs.cg_location, ride_height_ref_m'))
    return out


def _axle_mean(d, axle):
    ws = ('FL', 'FR') if axle == 'front' else ('RL', 'RR')
    vals = [d.get(w) for w in ws]
    return None if any(v is None for v in vals) else sum(vals) / 2


def setup_lines(result):
    """The measured numbers of the setup test, one line per setup file (standing car) and one per wing run: what the answers above rest on."""
    from .static_fits import DEG, ride_heights_attitude
    statics = [st for st in result.get('statics', [])]
    wings = ((result.get('fits') or {}).get('wing') or {}).get('wings') or []
    if not statics and not wings:
        return []
    k = (result.get('fits') or {}).get('constants')
    L = ['', 'SETUP CLICKS (standing car, means over the last 2 s; camber / toe in deg, ride height from the body attitude in mm)']
    for st in statics:
        name = st['file'][:-4]
        what = ', '.join(f'{i} {v:g}' for i, v in (st.get('changes') or {}).items()) or 'default'
        s = st.get('static')
        if not s:
            L.append(f'- {name} ({what}): no stationary measurement')
            continue
        cam = [_axle_mean(s['camber_rad'], a) for a in ('front', 'rear')]
        toe = [s.get('toe_total_front_rad'), s.get('toe_total_rear_rad')]
        trav = [_axle_mean(s['travel_m'], a) for a in ('front', 'rear')]
        h = ride_heights_attitude(s.get('cg_height_m'), s.get('pitch_rad'), k) if k else (None, None)
        f = lambda v, scale, nd: 'n/a' if v is None else f'{v * scale:.{nd}f}'
        L.append(f'- {name} ({what}): camber F {f(cam[0], DEG, 2)} R {f(cam[1], DEG, 2)}; toe total F {f(toe[0], DEG, 3)} R {f(toe[1], DEG, 3)}; '
                 f'travel F {f(trav[0], 1e3, 2)} R {f(trav[1], 1e3, 2)} mm; ride height F {f(h[0], 1e3, 1)} R {f(h[1], 1e3, 1)} mm; pitch {f(s.get("pitch_rad"), DEG, 3)} deg; CG {f(s.get("cg_height_m"), 1e3, 1)} mm')
    for w in wings:
        rep = w.get('replica')
        L.append(f'- wing {w["wing_front_deg"]:g} deg at {_fmt(w.get("speed_kmh"), 0)} km/h: downforce front {_fmt(w.get("downforce_front_N"), 0)} N, rear {_fmt(w.get("downforce_rear_N"), 0)} N, total {_fmt(w.get("downforce_total_N"), 0)} N'
                 + (f' (replica front {rep["downforce_front_N"]:.0f}, rear {rep["downforce_rear_N"]:.0f})' if rep else '')
                 + f'; front ride height {_fmt(None if w.get("ride_height_front_m") is None else 1e3 * w["ride_height_front_m"], 1)} mm')
    return L


def summary_text(result):
    """The plain-text summary of a probe result: one block per item with the value to set and where."""
    L = []
    ident = result.get('identity', {})
    L.append(f'AC car probe {result.get("started_at", "")}  car {ident.get("car")}  track {ident.get("track")} {ident.get("layout")}')
    L.append(f'tests: {", ".join(result.get("tests", []))}   replica comparison: {"yes" if result.get("fits", {}).get("replica_used") else "NO (measurements only)"}')
    a = result.get('assists', {})
    L.append(f'assists: telemetry flags {a.get("telemetry_flags") or "none exposed by the plugin"}; user confirmed ABS/TC off: {a.get("confirmed_off_by_user")}')
    if result.get('straight'):
        s = result['straight']
        L.append(f'straight used: station {s["start_m"]:.0f} m, length {s["length_m"]:.0f} m')
    L.append('')
    L.append('VALUES TO SET (item | value | file: parameter | now | confidence)')
    for r in result.get('recommendations', []):
        v = 'n/a' if r['value'] is None else (f'{r["value"]:g}' if isinstance(r['value'], (int, float)) else str(r['value']))
        L.append(f'- {r["item"]}: {v} {r["unit"]}  [{r["action"]}]')
        L.append(f'    maps to {r["target"]["file"]}: {r["target"]["parameter"]}   (now {r["current"]})   confidence {r["confidence"]}')
        if r['target'].get('env'):
            L.append(f'    per process: {r["target"]["env"]}')
        L.append(f'    evidence: {r["evidence"]}')
    fits = result.get('fits') or {}
    brake = (fits.get('brake') or {}).get('measured') or []
    power = (fits.get('power') or {}).get('runs') or []
    if brake or power:
        L.append('')
        L.append('MEASURED CURVES (speed bin centre km/h : mean g)')
        for m in brake:
            b = m['bins']
            L.append(f'- braking {m["label"]} (pedal {m["pedal"]:g}), deceleration: ' + ', '.join(f'{c:.0f}:{g:.2f}' for c, g in zip(b['center_kmh'], b['mean_g'])))
        for r in power:
            b = r['measured']['bins']
            L.append(f'- full throttle {r["id"]}, acceleration: ' + ', '.join(f'{c:.0f}:{g:.2f}' for c, g in zip(b['center_kmh'], b['mean_g']))
                     + '; upshifts at ' + ', '.join(f'{u["speed_kmh"]:.0f} km/h' for u in r['measured'].get('upshifts', [])))
    L.extend(setup_lines(result))
    runs = result.get('runs', [])
    if runs:
        L.append('')
        L.append('RUNS')
        for r in runs:
            ev = r.get('events', [])
            L.append(f'- {r["id"]}: {"ok" if not r.get("abort_reason") else "ABORTED: " + r["abort_reason"]}; {r["trace"]["n"] if r.get("trace") else 0} samples; phases ' + ' > '.join(e['phase'] for e in ev))
    if result.get('warnings'):
        L.append('')
        L.append('WARNINGS')
        L.extend(f'- {w}' for w in result['warnings'])
    if result.get('errors'):
        L.append('')
        L.append('ERRORS')
        L.extend(f'- {w}' for w in result['errors'])
    return '\n'.join(L) + '\n'
