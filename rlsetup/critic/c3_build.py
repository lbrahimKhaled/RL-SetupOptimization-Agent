"""C3 data build (C3-R2..R6, R12): one build = round E; round T = its rows with an accepted telemetry lap.

Steps (each counted in the summary):
1. `load_c3` reads every source (C2 `load_exports` with the C3 options: URL dedup, speed channel, time map in file
   order); `apply_layouts` turns each (game, track) into its layout key (C3-R5.1).
2. `lap_qc` (C3-R4) on every lap with samples; `fit_steer_factors` (C3-R6, ASSUMED) on the accepted laps.
3. `lap_styles_c3`: the C2 style pipeline per (gate group, layout) with the C3 candidate lists (C3-R5.2); the
   S_corner_peak_angle of saturated F1 2020 laps is censored (C3-R6).
4. `layout_z_table`: z per layout key (gated geometry first, else the relaxed 0.80 bar, provisional; C3-R5.3).
5. `build_frame_c3`: the C2 S2 / B1 pipeline with the decision-8 map, the per-game box rule of 0b.1, small-group B1
   (C3-R2.5), hard cut only where a season-matched T_ref exists (D1), patch era (R12).
Nothing here reads a label for QC; usernames never leave `load_exports`.
"""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import warnings
import numpy as np
from ..style import KEYS
from .c3_config import (C3Config, GATE_GROUPS, LAYOUT_CANDIDATES, LAYOUT_OVERRIDES, LapQCConfig)
from .config import Config, LAP_NO_GRAPH, NO_GEOMETRY, OK, REPO_ROOT, TRACK_FEATURES
from .dataset import Frame, cells_of, robust_label
from .geometry import TrackGeometry, candidates, gate, load_geometry, tum_dir
from .knobs import normalise, out_of_bounds, setup_hash
from .sources.f1_all import F1AllGamesAdapter, fit_steer_factors, lap_qc
from .sources.f1_game_map import F1GameMapConfig, TRACK_GEOMETRY, clip_to_box
from .sources.f1_reference import REAL_POLE_S
from .sources.f1laps import GAME_COLUMNS, META_COLUMNS, expand_sources, load_exports
from .style_data import LapStyles, _read_cache, _write_cache, cache_env, lap_numbers, prune_cache
from .track_features import track_features

PEAK = KEYS.index('S_corner_peak_angle')
REF_GAMES = ('F1 25', 'F1 26')


# ---------------------------------------------------------------------------------------------------
# sources and layouts
# ---------------------------------------------------------------------------------------------------
def default_sources(cfg3: C3Config = C3Config()) -> list:
    """setup_data/* (C2 sources first: their F1 25/26 rows keep their C2 metadata), the per-game telemetry exports,
    then the F1 2020 team file. The clean file is not a source (C3-R12: no user column)."""
    dc = cfg3.data
    root = Path(dc.telemetry_root).expanduser()
    return [*expand_sources([str(REPO_ROOT / 'setup_data' / '*')]), *sorted(root.glob('F1_*/data')),
            Path(dc.team_setups_file).expanduser()]


def load_c3(paths, cfg: Config = Config(), cfg3: C3Config = C3Config(), log=print):
    return load_exports(paths, log=log, drop_tracks=cfg.data.drop_tracks, games=cfg3.data.games,
                        dedup_url=cfg3.data.dedup_url, extra_channels=('speed',), sort_time_map=False)


def lap_distance_m(lap) -> float:
    """Largest time-map key [m] (the time maps are distance-sorted in file order in every game)."""
    return float(np.max(lap.time_map[:, 0])) if lap.time_map is not None and len(lap.time_map) else float('nan')


def layout_keys(data, cfg3: C3Config = C3Config()) -> dict:
    """{(game, track): {'key', 'rule', 'L_game_m', 'L_ref_m', 'rel'}} (C3-R5.1). Overrides first; F1 25/26 keep the
    track name; another game keeps it when its median lap distance is within `layout_length_rel` of the F1 25/26
    median (else of the other games pooled; a track no other game has keeps its name); otherwise `track@game`."""
    lens = {}
    for lap in data.laps.values():
        L = lap_distance_m(lap)
        if np.isfinite(L):
            lens.setdefault((lap.game, lap.track), []).append(L)
    med = {k: float(np.median(v)) for k, v in lens.items()}
    pairs = sorted({(s['game'], s['track']) for s in data.setups} | {(l.game, l.track) for l in data.laps.values()})
    out = {}
    for g, t in pairs:
        row = {'L_game_m': med.get((g, t), float('nan')), 'L_ref_m': float('nan'), 'rel': float('nan')}
        if (g, t) in LAYOUT_OVERRIDES:
            row.update(key=LAYOUT_OVERRIDES[(g, t)], rule='override (layout research 7.1)')
        elif g in REF_GAMES:
            row.update(key=t, rule='reference game')
        elif (g, t) not in med:
            row.update(key=t, rule='no lap of this (game, track): length unchecked')
        else:
            ref = [L for (gg, tt), v in lens.items() if tt == t and gg in REF_GAMES for L in v]
            src = 'F1 25/26'
            if not ref:
                ref = [L for (gg, tt), v in lens.items() if tt == t and gg != g and (gg, tt) not in LAYOUT_OVERRIDES
                       for L in v]
                src = 'other games'
            if not ref:
                row.update(key=t, rule='only this game has the track')
            else:
                Lr = float(np.median(ref))
                rel = med[(g, t)] / Lr - 1
                ok = abs(rel) <= cfg3.data.layout_length_rel
                row.update(key=t if ok else f'{t}@{g}', L_ref_m=Lr, rel=rel,
                           rule=f'length vs {src} ' + ('within' if ok else 'OUTSIDE') + f' {cfg3.data.layout_length_rel:.1%}')
        out[(g, t)] = row
    return out


def apply_layouts(data, keys: dict):
    """Rename every setup's and lap's track to its layout key; the game's own name stays in 'game_track'."""
    for s in data.setups:
        s['game_track'] = s['track']
        s['track'] = keys[(s['game'], s['track'])]['key']
    for lap in data.laps.values():
        lap.game_track = lap.track
        lap.track = keys[(lap.game, lap.track)]['key']
    data.exact = {i: k for i, k in data.exact.items()}
    return data


# ---------------------------------------------------------------------------------------------------
# geometry per (gate group, layout)
# ---------------------------------------------------------------------------------------------------
def layout_candidates(layout: str, cfg: Config = Config()) -> list:
    """Geometry candidates of a layout key in gate order (C3-R5.2)."""
    base = layout.split('@')[0]
    if base in LAYOUT_CANDIDATES:
        out = []
        tum = tum_dir(cfg.geometry)
        for kind, stem in LAYOUT_CANDIDATES[base]:
            if kind == 'tum' and (tum / 'tracks' / f'{stem}.csv').is_file():
                out.append(load_geometry(tum / 'tracks' / f'{stem}.csv', 'tum', tum / 'racelines' / f'{stem}.csv'))
            elif kind == 'extra' and (Path(cfg.geometry.extra_dir) / f'{stem}.csv').is_file():
                out.append(load_geometry(Path(cfg.geometry.extra_dir) / f'{stem}.csv', 'extra'))
        return out
    if base in TRACK_GEOMETRY:
        return candidates(TRACK_GEOMETRY[base], cfg.geometry)
    return []


def gate_layout(layout, laps, cfg: Config, expected_sign, groups) -> TrackGeometry:
    results = [(g, gate(g, laps, cfg.geometry, expected_sign, groups)) for g in layout_candidates(layout, cfg)]
    return TrackGeometry(layout, results, next(((g, r) for g, r in results if r.passed), None))


# ---------------------------------------------------------------------------------------------------
# style per lap (C2 pipeline per (gate group, layout))
# ---------------------------------------------------------------------------------------------------
def lap_styles_c3(data, adapter: F1AllGamesAdapter, cfg: Config, qcs: dict, cache_dir, use_cache: bool = True,
                  geoms: dict = None, only_games=None, log=print):
    """(LapStyles, {(gate group, layout): TrackGeometry}, censored (n,) bool). `geoms` given: reused (no gate run;
    the gate is invariant to the steering scale). `only_games`: numbers only for laps of these games (the
    before-rescale comparison of C3-R6). The cache directory is `cache_dir/<cache_env(adapter)>`; the key holds the
    raw-sample digest (after the k_game rescale), the geometry and the config."""
    keys = sorted(data.laps)
    inputs = {k: adapter.style_inputs(data.laps[k], cfg.style_input) if data.laps[k].has_samples else None
              for k in keys}
    gk = {k: (GATE_GROUPS[data.laps[k].game], data.laps[k].track) for k in keys}
    gated = {}
    for k in keys:
        if inputs[k] is not None and inputs[k].ok:
            gated.setdefault(gk[k], []).append(k)
    if geoms is None:
        geoms = {}
        for key in sorted(set(gk.values())):
            lk = gated.get(key, [])
            geoms[key] = gate_layout(key[1], [(inputs[k].raw_distance_m, inputs[k].raw_steer_deg) for k in lk], cfg,
                                     adapter.steer_kappa_sign, [data.laps[k].game for k in lk])
    fallback = {key: float(np.median([inputs[k].lap_length_m for k in gated.get(key, [])] or [np.nan])) for key in geoms}
    env = cache_env(adapter)
    cache_dir = Path(cache_dir)
    if use_cache:
        prune_cache(cache_dir, env)
    cache_dir = cache_dir / env
    n = len(keys)
    out = LapStyles(keys=np.array(keys, int), game=np.array([data.laps[k].game for k in keys], object),
                    track=np.array([data.laps[k].track for k in keys], object),
                    driver=np.array([data.laps[k].driver for k in keys], int), values=np.full((n, len(KEYS)), np.nan),
                    lap_reason=np.full(n, LAP_NO_GRAPH, object), geometry_reason=np.full(n, '', object),
                    median_spacing_m=np.full(n, np.nan), time_closure_rel=np.full(n, np.nan),
                    steer_kappa_corr=np.full(n, np.nan), is_placeholder=np.zeros(n, bool),
                    line_kind=np.full(n, '', object), n_dropped_ties=np.zeros(n, int))
    censored = np.zeros(n, bool)
    corr_of = {}
    for key, tg in geoms.items():
        if tg.chosen is not None:
            r = tg.chosen[1]
            lk = gated.get(key, [])
            if len(r.lap_index) == len(lk):
                corr_of.update({lk[j]: c for j, c in zip(r.lap_index, r.lap_corr)})
    qcfg: LapQCConfig = adapter.qc
    for i, k in enumerate(keys):
        si = inputs[k]
        if si is None:
            continue
        out.lap_reason[i] = si.reason
        out.median_spacing_m[i] = si.median_spacing_m
        out.n_dropped_ties[i] = sum(si.dropped_ties.values()) if si.dropped_ties else 0
        out.time_closure_rel[i] = si.t_end_s / si.lap_time_s - 1 if si.lap_time_s else np.nan
        if not si.ok or (only_games is not None and data.laps[k].game not in only_games):
            continue
        tg = geoms[gk[k]]
        geo = {'reason': tg.reason}
        if tg.chosen is not None:
            g, r = tg.chosen
            geo.update(digest=g.digest(), shift=repr(r.shift_m), scale=repr(r.scale), line=g.line_kind)
            out.is_placeholder[i], out.line_kind[i] = True, g.line_kind
            out.steer_kappa_corr[i] = corr_of.get(k, np.nan)
        else:
            geo['fallback_length_m'] = repr(fallback[gk[k]])
        ck = hashlib.sha256(json.dumps({'lap': si.digest, 'lap_time': repr(si.lap_time_s), 'geo': geo,
                                        'cfg': asdict(cfg.style_input), 'c3': 1}, sort_keys=True).encode()).hexdigest()
        path = cache_dir / f'{ck}.json'
        cached = _read_cache(path) if use_cache else None
        if cached is not None:
            values, reason = cached
            out.cache_hits += 1
        else:
            values, reason = lap_numbers(si, tg, fallback[gk[k]])
            if use_cache:
                _write_cache(path, values, reason)
        values = np.array(values, float)
        lap = data.laps[k]
        if lap.game in qcfg.steer_censor_games and qcs[k].max_abs_steer >= qcfg.steer_saturation:
            values[PEAK] = np.nan                   # C3-R6 censoring (saturated steering)
            censored[i] = True
        out.values[i], out.geometry_reason[i] = values, reason
    log(f'style: {int(out.ok.sum())} of {n} laps with numbers ({out.cache_hits} from cache); censored peak angle '
        f'{int(censored.sum())}; rejected { {r: int((out.lap_reason == r).sum()) for r in sorted(set(out.lap_reason) - {OK})} }')
    return out, geoms, censored


def layout_z_table(layouts, geoms: dict, cfg: Config = Config()):
    """(z (n_layouts, 5), provisional (n,), source [str]) per layout key: the gated geometry of the gate group with
    the most gate laps (F1 25/26 first on ties), else a candidate passing the length test with median |corr| >=
    z_min_abs_corr (B3 relaxed bar, provisional; C3-R5.3), else NaN."""
    order = ('F1 25/26', 'F1 24', 'F1 23', 'F1 2020')
    z = np.full((len(layouts), len(TRACK_FEATURES)), np.nan)
    prov, src = np.zeros(len(layouts), bool), []
    for i, t in enumerate(layouts):
        tgs = sorted(((grp, tg) for (grp, lay), tg in geoms.items() if lay == t),
                     key=lambda x: (-(x[1].chosen[1].n_laps if x[1].chosen else -1), order.index(x[0]) if x[0] in order else 9))
        chosen = next(((grp, tg) for grp, tg in tgs if tg.chosen is not None), None)
        if chosen is not None:
            z[i] = track_features(chosen[1].chosen[0].xy, cfg.track)
            src.append(f'{chosen[1].chosen[0].kind}:{chosen[1].chosen[0].stem}:gated[{chosen[0]}]')
            continue
        cand = next(((grp, g, r) for grp, tg in tgs for g, r in tg.results
                     if r.length_ok and r.median_abs_corr >= cfg.geometry.z_min_abs_corr), None)
        if cand is None:
            src.append('none')
            continue
        z[i] = track_features(cand[1].xy, cfg.track)
        prov[i] = True
        src.append(f'{cand[1].kind}:{cand[1].stem}:provisional[{cand[0]}]')
    return z, prov, src


def game_style_share(values: np.ndarray, game, layout, ok, log_keys) -> dict:
    """C3-R6 report: per style number, eta^2 of game = SS_between(game) / SS_total, (a) on all laps with a finite
    value, (b) on the layouts at least two games share, after subtracting each layout's mean (the game share
    beyond the track). Rate numbers enter as log (as the B4 transform), floored at 1e-3."""
    out = {}
    game, layout = np.asarray(game, object), np.asarray(layout, object)
    for j, k in enumerate(KEYS):
        x = np.array(values[:, j], float)
        if k in log_keys:
            x = np.log(np.maximum(x, 1e-3))
        m = ok & np.isfinite(x)

        def eta(xx, gg):
            if len(xx) < 3 or len(set(gg)) < 2:
                return float('nan')
            tot = float(((xx - xx.mean()) ** 2).sum())
            bet = sum(float((gg == g).sum()) * (xx[gg == g].mean() - xx.mean()) ** 2 for g in set(gg))
            return bet / tot if tot > 0 else float('nan')
        shared = {t for t in set(layout[m]) if len(set(game[m & (layout == t)])) >= 2}
        ms = m & np.isin(layout, list(shared))
        xc = x[ms].copy()
        for t in shared:
            sel = layout[ms] == t
            xc[sel] -= xc[sel].mean()
        out[k] = {'eta2_all': eta(x[m], game[m]), 'eta2_within_shared_layouts': eta(xc, game[ms]),
                  'n_all': int(m.sum()), 'n_shared': int(ms.sum())}
    return out


# ---------------------------------------------------------------------------------------------------
# setups -> rows A (C2 S2 / B1 with the C3 changes)
# ---------------------------------------------------------------------------------------------------
def pair_count(keys) -> int:
    """Within-group pairs sum n (n - 1) / 2 over the distinct values of `keys` (cell x session)."""
    _, cnt = np.unique(np.asarray(keys), return_counts=True, axis=0) if len(keys) else (None, np.zeros(0))
    return int((cnt * (cnt - 1) // 2).sum())


def build_frame_c3(data, cfg: Config = Config(), cfg3: C3Config = C3Config(), map_cfg: F1GameMapConfig = F1GameMapConfig(),
                   adapter: F1AllGamesAdapter = None, log=print, real_pole=None):
    """(Frame, extras). C2 `build_frame` steps with: decision-8 map for every game; box policy per 0b.1 (drop rows
    outside the box; the <= 5 % stop rule raises for every game except `box_stop_rule_waived`); the hard cut only
    where `real_pole` has the (game, layout) (none for F1 2020 / 23 / 24, D1); B1 per (game, layout, session) with
    groups < `small_group_rows` exempt from the z drop (C3-R2.5). extras: patch_era, outside_box, game_track
    (the game's own track name per row), box report per game and knob, pairs lost, small groups."""
    adapter = F1AllGamesAdapter(map_cfg, cfg) if adapter is None else adapter
    real_pole = REAL_POLE_S if real_pole is None else real_pole
    dc, d3 = cfg.data, cfg3.data
    counts = list(data.counts)

    def count(step, n, extra=''):
        counts.append((step, int(n)))
        log(f'{step}: {n} rows{extra}')

    rows = [(i, s) for i, s in enumerate(data.setups)
            if s['conditions'] == 'Dry' and s['lap_s'] is not None and all(v is not None for v in s['values'].values())]
    count('1. dry, lap time and all 15 mapped parameters present (unique setup_id)', len(rows))
    games = tuple(g for g in d3.games if any(s['game'] == g for _, s in rows))
    tracks = tuple(sorted({s['track'] for _, s in rows} | {l.track for l in data.laps.values()}))

    def per_game(mask, gm):
        return ''.join(f'; {g} {int(mask[gm == i].sum())}' for i, g in enumerate(games))
    game = np.array([games.index(s['game']) for _, s in rows], dtype=int)
    table = {c: np.array([s['values'][c] for _, s in rows], dtype=float) for c in GAME_COLUMNS}
    table['game'] = np.array([s['game'] for _, s in rows], dtype=object)
    knobs = adapter.to_knobs(table)
    oob = out_of_bounds(knobs, dc.bounds_tol)
    outside = oob.any(axis=1)
    from .config import KNOB_ORDER
    box = {'policy': d3.older_game_box, 'stop_rule_waived_for': list(d3.box_stop_rule_waived), 'per_game': {}}
    cellsess = np.array([(s['game'], s['driver'], s['track'], s['meta_raw'].get('session', ''),
                          s['meta_raw'].get('session_group', '')) for _, s in rows], dtype=object)
    from .sources.f1laps import session_of
    sess_lab = np.array([session_of(s['meta_raw']) for _, s in rows], dtype=object)
    pkey = np.array([f"{s['game']}|{s['driver']}|{s['track']}|{ss}" for (_, s), ss in zip(rows, sess_lab)], dtype=object)
    for gi, g in enumerate(games):
        m = game == gi
        box['per_game'][g] = {'rows': int(m.sum()), 'outside': int(outside[m].sum()),
                              'frac': float(outside[m].mean()) if m.any() else 0.,
                              'per_knob': {k: int(oob[m, j].sum()) for j, k in enumerate(KNOB_ORDER) if oob[m, j].any()},
                              'pairs_before': pair_count(pkey[m]), 'pairs_after_drop': pair_count(pkey[m & ~outside])}
    del cellsess
    bad = {g: v['frac'] for g, v in box['per_game'].items()
           if v['frac'] > dc.max_bounds_drop_frac and g not in d3.box_stop_rule_waived}
    if bad:
        raise ValueError(f'box drop exceeds the {100 * dc.max_bounds_drop_frac:g} % stop rule for {bad} (0b.1: only '
                         f'{list(d3.box_stop_rule_waived)} waived)')
    for g, v in box['per_game'].items():
        log(f"  box {g}: {v['outside']} of {v['rows']} outside ({100 * v['frac']:.2f} %), per knob {v['per_knob']}, "
            f"pairs {v['pairs_before']} -> {v['pairs_after_drop']}")
    if d3.older_game_box == 'drop':
        keep = ~outside
    elif d3.older_game_box == 'keep_outside':
        keep = np.ones(len(rows), bool)
    elif d3.older_game_box == 'exclude_game':
        keep = ~np.isin(table['game'], list(d3.box_stop_rule_waived)) & ~outside
    else:
        raise ValueError(f'unknown older_game_box {d3.older_game_box!r}')
    count(f'3. OCD box, policy {d3.older_game_box!r} (0b.1)', keep.sum(), per_game(keep, game))
    rows, knobs, game, outside = [r for r, m in zip(rows, keep) if m], knobs[keep], game[keep], outside[keep]
    if d3.older_game_box != 'keep_outside':
        knobs = clip_to_box(knobs)
    track = np.array([tracks.index(s['track']) for _, s in rows], dtype=int)
    lap = np.array([s['lap_s'] for _, s in rows])
    meta = adapter.meta({c: np.array([s['meta_raw'][c] for _, s in rows], dtype=object) for c in META_COLUMNS})
    session = np.array([adapter.sessions.index(v) for v in meta['session']], dtype=int)
    group = (game * len(tracks) + track) * len(adapter.sessions) + session

    t_ref = np.array([real_pole.get((games[g], tracks[t]), np.nan) for g, t in zip(game, track)])
    cut = np.isfinite(t_ref) & (lap < dc.real_ref_min_ratio * t_ref)
    hard = {'n_cut': int(cut.sum()), 'groups_over_limit': [], 'rows_without_reference': int((~np.isfinite(t_ref)).sum()),
            'rows_without_reference_per_game': {g: int(((game == i) & ~np.isfinite(t_ref)).sum()) for i, g in enumerate(games)}}
    for gk in np.unique(group[cut]):
        m = group == gk
        if cut[m].mean() > dc.real_ref_max_group_drop:
            hard['groups_over_limit'].append({'group': int(gk), 'cut': int(cut[m].sum()), 'rows': int(m.sum())})
    if hard['groups_over_limit']:
        raise ValueError(f"B1 hard cut removes more than {100 * dc.real_ref_max_group_drop:g} % of a group: "
                         f"{hard['groups_over_limit']}")
    keep = ~cut
    count(f"4. lap >= {dc.real_ref_min_ratio:g} x season-matched real pole (B1 hard cut; {hard['rows_without_reference']} "
          'rows have no reference)', keep.sum(), per_game(keep, game))
    sub = np.flatnonzero(keep)
    k2, gap_sub, med_sub, label_report = robust_label(lap[sub], group[sub], dc.label_z_max, dc.label_passes, dc.mad_to_sd,
                                                      dc.label_retest_all, min_rows=d3.small_group_rows)
    small = []
    for gk in label_report['small_groups']:
        g_, rest = divmod(int(gk), len(tracks) * len(adapter.sessions))
        t_, s_ = divmod(rest, len(adapter.sessions))
        small.append({'game': games[g_], 'track': tracks[t_], 'session': adapter.sessions[s_],
                      'rows': int((group[sub] == gk).sum())})
    label_report['small_groups'] = small
    label_report['hard_cut'] = hard
    sess_sub = session[sub]
    label_report['dropped_by_session'] = {
        adapter.sessions[si]: {'low': int((~k2 & (sess_sub == si) & (gap_sub < 0)).sum()),
                               'high': int((~k2 & (sess_sub == si) & (gap_sub > 0)).sum())}
        for si in range(len(adapter.sessions))}
    sel = sub[k2]
    count(f'5. |robust z| <= {dc.label_z_max:g} per (game, layout, session), groups < {d3.small_group_rows} rows exempt '
          f'({len(small)} groups; B1, C3-R2.5)', len(sel), per_game(np.isin(np.arange(len(lap)), sel), game))
    gap, med_s = np.full(len(lap), np.nan), np.full(len(lap), np.nan)
    gap[sub], med_s[sub] = gap_sub, med_sub
    rows = [rows[i] for i in sel]
    knobs, game, track, lap, gap, med_s, session, outside = (a[sel] for a in (knobs, game, track, lap, gap, med_s, session,
                                                                              outside))
    meta = {'source': meta['source'][sel], 'controller': meta['controller'][sel],
            'assists': {a: v[sel] for a, v in meta['assists'].items()}}
    teams = tuple(sorted({s['team'] for _, s in rows}))
    driver = np.array([s['driver'] for _, s in rows], dtype=int)
    person = np.array([s.get('person', -1) for _, s in rows], dtype=int)
    cells, cell_laps = cells_of(data.laps, games, tracks)
    cell_index = {c: i for i, c in enumerate(cells)}
    cell = np.array([cell_index.get((g, d, t), -1) for g, d, t in zip(game, driver, track)], dtype=int)
    exact = np.array([data.exact.get(i, -1) for i, _ in rows], dtype=int)
    date_days = np.array([s['date_days'] for _, s in rows], dtype=int)
    frame = Frame(knobs=knobs, p=normalise(knobs), gap=gap, lap_s=lap, game=game, track=track, driver=driver,
                  team=np.array([teams.index(s['team']) for _, s in rows], dtype=int), session=session,
                  controller=np.array([adapter.controllers.index(v) for v in meta['controller']], dtype=int),
                  assists={a: np.array([adapter.assist_levels[a].index(v) for v in meta['assists'][a]], dtype=int)
                           for a in adapter.assist_levels},
                  date_days=date_days, setup_hash=setup_hash(knobs), cell=cell, exact_lap=exact,
                  source_row=np.array([i for i, _ in rows], dtype=int), games=games, track_names=tracks,
                  team_names=teams, sessions=tuple(adapter.sessions), controllers=tuple(adapter.controllers),
                  assist_levels=dict(adapter.assist_levels), cells=cells, cell_laps=cell_laps, person=person,
                  label_median_s=med_s, counts=counts, box_report=dict(box, label=label_report))
    if list(meta['source']) != [games[g] for g in game]:
        raise AssertionError('adapter meta source != setup game')
    pe_game = games.index(d3.patch_era_game) if d3.patch_era_game in games else -1
    patch = np.where((game == pe_game) & (date_days >= d3.patch_era_cut_day), 1, 0)
    patch = np.where((game == pe_game) & (date_days < 0), -1, patch)
    extras = {'patch_era': patch.astype(int), 'outside_box': outside.astype(bool),
              'game_track': np.array([s['game_track'] for _, s in rows], dtype=object)}
    count('6. rows A', len(frame), per_game(np.ones(len(frame), bool), game))
    count('rows S (driver has a telemetry lap with samples on that layout)', frame.in_s.sum(),
          per_game(frame.in_s, game))
    count('exact telemetry rows', (exact >= 0).sum(), per_game(exact >= 0, game))
    return frame, extras


__all__ = ['apply_layouts', 'build_frame_c3', 'default_sources', 'game_style_share', 'gate_layout', 'lap_distance_m',
           'lap_qc', 'lap_styles_c3', 'layout_candidates', 'layout_keys', 'layout_z_table', 'load_c3', 'pair_count']
