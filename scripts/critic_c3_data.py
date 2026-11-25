#!/usr/bin/env python
"""C3 data build: one build = round E; round T = its rows with an accepted telemetry lap (C3-R2).

Reads every source in place (`c3_build.default_sources`: setup_data/*, the per-game telemetry exports, the F1 2020
team file), applies the layout keys (C3-R5), the lap QC (C3-R4), the ASSUMED per-game steering factor (C3-R6), the C2
style pipeline per (gate group, layout), z per layout, the C2 S2 / B1 setup pipeline with the decision-8 map and the
0b.1 box rule, and the segment tables (50 segments + 40 / 100 sensitivity; C3-R8). Writes
runs/critic_c3/data/<UTC>/dataset.npz (C2-compatible arrays + C3 extras) and summary.json (counts per game / round /
layout, box report per game and knob, QC per game and reason, steering factors, game share of style variance before /
after the rescale, gate table per (group, layout), z sources, clean-file dedup cross-check, per-knob SD per game,
provenance). No username is read into any output.

Usage: .venv/bin/python scripts/critic_c3_data.py [--out runs/critic_c3/data] [--no-cache]
"""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import datetime
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlsetup import runs                                                            # noqa: E402
from rlsetup.critic.c3_build import (apply_layouts, build_frame_c3, default_sources, game_style_share,  # noqa: E402
                                     lap_styles_c3, layout_keys, layout_z_table, load_c3)
from rlsetup.critic.c3_config import BARCELONA_TARGET, C3Config, GAMES, GATE_GROUPS, SPAIN_ALL      # noqa: E402
from rlsetup.critic.config import Config, KNOB_ORDER, OK, REPO_ROOT, TRACK_FEATURES   # noqa: E402
from rlsetup.critic.dataset import ranking_stats                                     # noqa: E402
from rlsetup.critic.folds import data_hash_of                                        # noqa: E402
from rlsetup.critic.provenance import car_constants_provenance, library_versions     # noqa: E402
from rlsetup.critic.segments import lap_segments, segment_context                    # noqa: E402
from rlsetup.critic.sources.f1_all import F1AllGamesAdapter, fit_steer_factors, lap_qc  # noqa: E402
from rlsetup.critic.sources.f1_game_map import F1GameMapConfig                       # noqa: E402
from rlsetup.critic.style_data import cell_styles, style_summary                     # noqa: E402
from rlsetup.provenance import run_provenance                                       # noqa: E402
from rlsetup.style import KEYS, STYLE_RL_COMMIT, STYLE_RL_SOURCES_SHA256              # noqa: E402


def clean_file_crosscheck(path: Path, data) -> dict:
    """C3-R12: the clean file has no user column; it is only compared with the loaded setups by setup id."""
    if not path.is_file():
        return {'present': False}
    loaded = {s.get('setup_id') for s in data.setups}
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ids = [(r.get('setup_id') or (r.get('url') or '').rstrip('/').rsplit('/', 1)[-1]) for r in rows]
    new = [i for i, sid in enumerate(ids) if sid not in loaded]
    return {'present': True, 'rows': len(rows), 'ids_not_loaded': len(new),
            'ids_not_loaded_by_conditions': dict(Counter(rows[i].get('conditions', '') for i in new)),
            'note': 'not a source (no user column, C3-R12); counts only'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=str(REPO_ROOT / 'runs/critic_c3/data'))
    ap.add_argument('--no-cache', action='store_true')
    args = ap.parse_args(argv)
    cfg, cfg3, map_cfg = Config(), C3Config(), F1GameMapConfig()
    cache_dir = REPO_ROOT / 'runs/critic_c3/style_cache'

    print('== sources and setups ==')
    srcs = default_sources(cfg3)
    data = load_c3(srcs, cfg, cfg3)
    keys = layout_keys(data, cfg3)
    apply_layouts(data, keys)
    print('\n== layout keys (C3-R5.1) ==')
    for (g, t), r in sorted(keys.items()):
        if r['key'] != t or g not in ('F1 25', 'F1 26'):
            print(f"{g:8s} {t:14s} -> {r['key']:18s} L {r['L_game_m']:7.0f} ref {r['L_ref_m']:7.0f} "
                  f"{'' if not np.isfinite(r['rel']) else f'{100 * r['rel']:+.2f} % '}{r['rule']}")

    print('\n== lap QC (C3-R4) and steering factor (C3-R6) ==')
    qcs = {k: lap_qc(l, cfg3.qc) for k, l in data.laps.items() if l.has_samples}
    qc_counts = {}
    for k, q in qcs.items():
        g = data.laps[k].game
        qc_counts.setdefault(g, Counter())[q.reason] += 1
    for g in GAMES:
        print(f'{g:8s} {dict(qc_counts.get(g, {}))}')
    factors = fit_steer_factors(data.laps, qcs, {k: data.laps[k].track for k in qcs}, GAMES, cfg3.qc)
    for g, v in factors.items():
        print(f"{g:8s} k = {v['k']:.4f} {v.get('label', '')} laps {v.get('n_laps_game', '-')} vs ref "
              f"{v.get('n_laps_ref', '-')} on {len(v.get('shared_layouts', []))} shared layouts")
    adapter = F1AllGamesAdapter(map_cfg, cfg, cfg3.qc, {g: v['k'] for g, v in factors.items()})

    print('\n== style (C2 pipeline per (gate group, layout)) ==')
    laps, geoms, censored = lap_styles_c3(data, adapter, cfg, qcs, cache_dir, use_cache=not args.no_cache)
    older = tuple(g for g, v in factors.items() if v['k'] != 1.)
    before, _, _ = lap_styles_c3(data, F1AllGamesAdapter(map_cfg, cfg, cfg3.qc, {}), cfg, qcs, cache_dir,
                                 use_cache=not args.no_cache, geoms=geoms, only_games=older, log=lambda *a: None)
    vals_before = np.where(np.isin(laps.game, older)[:, None], before.values, laps.values)
    log_keys = cfg.style_transform.log_keys
    share = {'after': game_style_share(laps.values, laps.game, laps.track, laps.ok, log_keys),
             'before': game_style_share(vals_before, laps.game, laps.track, laps.ok, log_keys)}
    flags = [k for k, v in share['after'].items() if k in KEYS[:9] and
             max(np.nan_to_num(v['eta2_all']), np.nan_to_num(v['eta2_within_shared_layouts'])) > cfg3.qc.game_style_share_flag]
    print(f"{'number':26s} {'eta2 all b/a':>14s} {'eta2 shared b/a':>16s}")
    for k in KEYS[:9]:
        b, a = share['before'][k], share['after'][k]
        print(f"{k:26s} {b['eta2_all']:6.3f}/{a['eta2_all']:6.3f} {b['eta2_within_shared_layouts']:7.3f}/"
              f"{a['eta2_within_shared_layouts']:6.3f}")
    print(f'flagged (> {cfg3.qc.game_style_share_flag}): {flags}')
    gate_tab = []
    for (grp, lay), tg in sorted(geoms.items()):
        if not tg.results:
            gate_tab.append({'group': grp, 'layout': lay, 'candidate': None, 'reason': tg.reason})
        for g, r in tg.results:
            gate_tab.append({'group': grp, 'layout': lay, 'candidate': f'{g.kind}:{g.stem}',
                             'chosen': tg.chosen is not None and tg.chosen[0] is g, **r.summary()})
    print('\n== gate per (group, layout): chosen geometry ==')
    for (grp, lay), tg in sorted(geoms.items()):
        c = tg.chosen
        print(f"{grp:9s} {lay:18s} {'-' if c is None else c[0].kind + ':' + c[0].stem:28s} "
              f"{'' if c is None else f'|corr| {c[1].median_abs_corr:.3f} laps {c[1].n_laps}'} {tg.reason}")

    print('\n== setups -> rows A ==')
    frame, extras = build_frame_c3(data, cfg, cfg3, map_cfg, adapter)
    cells = cell_styles(frame, laps)
    z, z_prov, z_src = layout_z_table(frame.track_names, geoms, cfg)
    for t, row, s in zip(frame.track_names, z, z_src):
        print(f'{t:20s} ' + ' '.join(f'{v:9.3f}' for v in row) + f'  {s}')

    has_style = np.zeros(len(frame), bool)
    ok_c = frame.cell >= 0
    has_style[ok_c] = cells.n_laps[frame.cell[ok_c]] > 0
    lap_index = {int(k): i for i, k in enumerate(laps.keys)}
    ex = frame.exact_lap >= 0
    lap_ok = np.array([ex[i] and laps.ok[lap_index[int(frame.exact_lap[i])]] for i in range(len(frame))], bool)
    round_T = ex & lap_ok & has_style
    print(f'round E rows {len(frame)}; round T rows {int(round_T.sum())} (exact {int(ex.sum())}, exact with accepted '
          f'lap {int((ex & lap_ok).sum())})')

    print('\n== segment tables (C3-R8) ==')
    ctx_keys = sorted(geoms)
    lap_ctx = np.array([ctx_keys.index((GATE_GROUPS[g], t)) for g, t in zip(laps.game, laps.track)], int)
    seg = {}
    for n in (cfg3.segments.n_segments, *cfg3.segments.sensitivity):
        T = np.full((len(laps.keys), n), np.nan)
        Rsp = np.full((len(laps.keys), n, len(cfg3.segments.response_targets)), np.nan)
        reason, L, cover = np.full(len(laps.keys), 'no_samples', object), np.full(len(laps.keys), np.nan), \
            np.full(len(laps.keys), np.nan)
        for i, k in enumerate(laps.keys):
            lap = data.laps[int(k)]
            if not lap.has_samples:
                continue
            s = lap_segments(lap, n, cfg3.segments, cfg3.qc, adapter.steer_factor.get(lap.game, 1.))
            T[i], Rsp[i], reason[i], L[i], cover[i] = s.time_s, s.resp, s.reason, s.L_m, s.prefix_cover
        C = np.stack([segment_context(geoms[k], n) for k in ctx_keys])
        seg[n] = dict(time=T, resp=Rsp, reason=reason, L=L, cover=cover, ctx=C)
    S = seg[cfg3.segments.n_segments]
    seg_counts = {}
    for g in GAMES:
        m = laps.game == g
        seg_counts[g] = {'laps_with_samples': int((m & (S['reason'] != 'no_samples')).sum()),
                         'laps_with_segment_times': int((m & np.isfinite(S['time']).any(1)).sum()),
                         'by_reason': dict(Counter(S['reason'][m])),
                         'segments_masked_frac': float(np.isnan(S['time'][m & (S['reason'] == 'ok')]).mean())
                         if (m & (S['reason'] == 'ok')).any() else None,
                         'laps_with_context': int((m & np.isfinite(S['ctx'][lap_ctx]).all((1, 2))).sum())}
        print(f'{g:8s} {seg_counts[g]}')
    ok_t = (S['reason'] == 'ok') & np.isfinite(S['time']).all(1)
    clos = np.array([np.nansum(S['time'][i]) / data.laps[int(laps.keys[i])].lap_time_s - 1 for i in np.flatnonzero(ok_t)])
    print(f'segment closure sum t_s / lap - 1 on fully covered laps: median {np.median(clos):+.4f}, '
          f'max |.| {np.abs(clos).max():.4f} ({len(clos)} laps)')

    # counts per game / round / layout
    gname = np.array(frame.games, object)[frame.game]
    tname = np.array(frame.track_names, object)[frame.track]
    per = {}
    for g in frame.games:
        for t in frame.track_names:
            m = (gname == g) & (tname == t)
            if m.any():
                per[f'{g}|{t}'] = {'E': int(m.sum()), 'T': int((m & round_T).sum()), 'exact': int((m & ex).sum())}
    print('\n== rows per game / round ==')
    for g in frame.games:
        m = gname == g
        print(f'{g:8s} E {int(m.sum()):6d}  T {int((m & round_T).sum()):5d}  exact {int((m & ex).sum()):5d}  '
              f'style rows {int((m & has_style).sum()):5d}  persons {len(np.unique(frame.person[m]))}')
    bcn_t = tname == BARCELONA_TARGET
    spain = np.isin(tname, SPAIN_ALL)
    print(f'Barcelona target ({BARCELONA_TARGET}) rows E {int(bcn_t.sum())} T {int((bcn_t & round_T).sum())}; '
          f'all Spain rows E {int(spain.sum())} T {int((spain & round_T).sum())}')
    rank = {g: ranking_stats(frame, gname == g) for g in frame.games}
    print(f'within cell x session pairs (R6 definition) per game: { {g: v["pairs"] for g, v in rank.items()} }')
    knob_sd = {g: dict(zip(KNOB_ORDER, map(float, frame.p[gname == g].std(0)))) for g in frame.games}
    dhash = data_hash_of(data.provenance.files)
    clean = clean_file_crosscheck(Path(cfg3.data.clean_file).expanduser(), data)
    print(f'clean-file cross-check: {clean}')
    print(f'data hash {dhash}')

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.out) / stamp
    out.mkdir(parents=True, exist_ok=True)
    qa = lambda f: np.array([getattr(qcs[int(k)], f) if int(k) in qcs else np.nan for k in laps.keys], float)
    segz = {}
    for n, s in seg.items():
        segz.update({f'seg{n}_time': s['time'], f'seg{n}_resp': s['resp'], f'seg{n}_reason': s['reason'].astype(str),
                     f'seg{n}_L': s['L'], f'seg{n}_cover': s['cover'], f'seg{n}_ctx': s['ctx']})
    np.savez_compressed(
        out / 'dataset.npz', knob_order=np.array(KNOB_ORDER), knobs=frame.knobs, p=frame.p, gap=frame.gap,
        lap_s=frame.lap_s, game=frame.game, track=frame.track, driver=frame.driver, team=frame.team,
        session=frame.session, controller=frame.controller, date_days=frame.date_days,
        setup_hash=frame.setup_hash.astype(str), cell=frame.cell, exact_lap=frame.exact_lap, person=frame.person,
        label_median_s=frame.label_median_s, games=np.array(frame.games), track_names=np.array(frame.track_names),
        team_names=np.array(frame.team_names), sessions=np.array(frame.sessions), controllers=np.array(frame.controllers),
        cells=np.array(frame.cells, int).reshape(-1, 3), style_keys=np.array(KEYS), cell_style=cells.values,
        cell_style_n_laps=cells.n_laps, cell_style_reason=cells.reason.astype(str),
        cell_geometry_reason=cells.geometry_reason.astype(str), lap_keys=laps.keys, lap_game=laps.game.astype(str),
        lap_track=laps.track.astype(str), lap_driver=laps.driver, lap_style=laps.values,
        lap_reason=laps.lap_reason.astype(str), lap_geometry_reason=laps.geometry_reason.astype(str),
        lap_is_placeholder=laps.is_placeholder, lap_line_kind=laps.line_kind.astype(str),
        lap_median_spacing_m=laps.median_spacing_m, lap_time_closure_rel=laps.time_closure_rel,
        lap_steer_kappa_corr=laps.steer_kappa_corr, lap_n_dropped_ties=laps.n_dropped_ties,
        lap_censored_peak=censored, lap_time_s=np.array([data.laps[int(k)].lap_time_s or np.nan for k in laps.keys]),
        lap_game_track=np.array([getattr(data.laps[int(k)], 'game_track', '') for k in laps.keys]).astype(str),
        lap_qc_max_abs_steer=qa('max_abs_steer'), lap_qc_mean_abs_steer=qa('mean_abs_steer'),
        lap_qc_closure_rel=qa('closure_rel'), lap_ctx=lap_ctx,
        ctx_keys=np.array([f'{a}|{b}' for a, b in ctx_keys]), ctx_feature_names=np.array(cfg3.segments.context_features),
        seg_response_names=np.array(cfg3.segments.response_targets),
        track_features=z, track_feature_names=np.array(TRACK_FEATURES), z_provisional=z_prov, z_source=np.array(z_src),
        assist_names=np.array(list(frame.assists)), **{f'assist_{a}': v for a, v in frame.assists.items()},
        patch_era=extras['patch_era'], outside_box=extras['outside_box'], game_track=extras['game_track'].astype(str),
        round_T=round_T, exact_lap_ok=lap_ok, **segz)
    summary = {'created_utc': runs.utc_now(), 'argv': sys.argv[1:], 'stage': 'C3', 'counts': frame.counts,
               'box_report': frame.box_report, 'label_filter': frame.box_report['label'],
               'layout_keys': {f'{g}|{t}': v for (g, t), v in sorted(keys.items())},
               'lap_qc_by_game': {g: dict(v) for g, v in qc_counts.items()}, 'steer_factors': factors,
               'game_style_share': share, 'game_style_share_flagged': flags, 'gate': gate_tab,
               'z_provisional': {t: bool(v) for t, v in zip(frame.track_names, z_prov)},
               'z_source': dict(zip(frame.track_names, z_src)), 'segments': seg_counts,
               'segment_closure': {'median': float(np.median(clos)), 'max_abs': float(np.abs(clos).max()), 'n': int(len(clos))},
               'rows_per_game_layout': per, 'ranking_pairs_per_game': rank, 'knob_sd_per_game': knob_sd,
               'round_T': {'rows': int(round_T.sum()), 'exact': int(ex.sum()), 'exact_lap_ok': int((ex & lap_ok).sum())},
               'barcelona': {'target': BARCELONA_TARGET, 'rows_E': int(bcn_t.sum()), 'rows_T': int((bcn_t & round_T).sum()),
                             'spain_all_E': int(spain.sum()), 'spain_all_T': int((spain & round_T).sum())},
               'censored_peak_angle_laps': int(censored.sum()), 'clean_file_crosscheck': clean,
               'style_summary_laps': style_summary(laps.values[laps.ok]), 'data_hash': dhash,
               'vocabularies': {'sessions': frame.sessions, 'controllers': frame.controllers,
                                'assist_levels': frame.assist_levels},
               'config': asdict(cfg), 'c3_config': asdict(cfg3), 'map_config': asdict(map_cfg),
               'sources': [p.name for p in srcs],
               'provenance': {'input_files_sha256': data.provenance.files,
                              'duplicate_files_skipped': data.provenance.skipped_duplicates,
                              'style_rl_commit': STYLE_RL_COMMIT, 'style_rl_sources_sha256': STYLE_RL_SOURCES_SHA256,
                              'geometry_sha256': {f"{r['group']}|{r['layout']}|{r['candidate']}": r.get('sha256')
                                                  for r in gate_tab if r.get('candidate')},
                              'libraries': library_versions(), 'car_constants': car_constants_provenance(cfg.car),
                              **run_provenance()}}
    (out / 'summary.json').write_text(runs.to_json(summary, indent=1) + '\n')
    print(f'\nwrote {out}/dataset.npz and summary.json')
    return out


if __name__ == '__main__':
    main()
