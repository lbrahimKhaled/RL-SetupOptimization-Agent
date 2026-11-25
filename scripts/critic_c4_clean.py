#!/usr/bin/env python
"""C4 data cleaning (spec C4 2, 4 with the binding review C4_review A1-A4, A12, A13): reads a C3 build (read-only)
and writes the cleaned builds.

Builds (each a C3-format directory, dataset.npz + summary.json, loadable with `load_c3data`):
- CLEAN_TT: K1, K2 (median lap, A1), K3 (A3/A4, fixed seed), Time Trial rows.
- CLEAN_ALL: the same with every session (session weights are estimated per training fold in training, A5).
- CLEAN_TT_BESTN: K2 with the fastest lap instead of the median; the A2 sensitivity build, never used for selection.
- CLEAN_TT_SEED2: CLEAN_TT with the alternative K3 seed; the A4 selection-noise check.
Extra row arrays: `sample_weight` (all 1; training sets the session weights), `c4_source_row` (row index in the parent
build), `c4_k2_n` (laps collapsed by K2), `c4_k2_ss` (their within-group spread, A5), `c4_lap_rep_s` (the
representative row's own lap). `lap_s` is the K2 lap (median or best) the label is computed from. Lap / segment / cell
/ track arrays are copied unchanged. The data hash (of the input files) and person ids are the parent's (A7).
Also writes clean_log.json and clean_log.txt: counts per rule and game, per person (A13), pairs lost per game,
Barcelona rows and pairs, rule checks, the before/after table (spec 4 with A12), the identical-lap-time collision
check (A12) and anonymous examples. No username is read or written.

Usage: .venv/bin/python scripts/critic_c4_clean.py [--src runs/critic_c3/data/20261122_141106Z] [--out runs/critic_c4/data]
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import datetime
import hashlib
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c3_config import BARCELONA_TARGET, SPAIN_ALL                      # noqa: E402
from rlsetup.critic.c3data import load_c3data                                         # noqa: E402
from rlsetup.critic.c4_clean import C4CleanConfig, _keys, clean, session_sigma, session_weights  # noqa: E402
from rlsetup.critic.config import KNOB_ORDER, REPO_ROOT                                # noqa: E402
from rlsetup.critic.dataset import ranking_stats                                      # noqa: E402

SRC = REPO_ROOT / 'runs/critic_c3/data/20261122_141106Z'
ROW_ARRAYS = ('knobs', 'p', 'gap', 'lap_s', 'game', 'track', 'driver', 'team', 'session', 'controller', 'date_days',
              'setup_hash', 'cell', 'exact_lap', 'person', 'label_median_s', 'patch_era', 'outside_box', 'game_track',
              'round_T', 'exact_lap_ok')
CODE = ('rlsetup/critic/c4_clean.py', 'scripts/critic_c4_clean.py')
BUILDS = {'CLEAN_TT': dict(sessions=['TT']), 'CLEAN_ALL': dict(),
          'CLEAN_TT_BESTN': dict(sessions=['TT'], k2_mode='best'),
          'CLEAN_TT_SEED2': dict(sessions=['TT'], salt=C4CleanConfig().preset_seed_salt_alt)}
ROLE = {'CLEAN_TT': 'candidate', 'CLEAN_ALL': 'candidate', 'CLEAN_TT_BESTN': 'A2 sensitivity only (best-of-n labels)',
        'CLEAN_TT_SEED2': 'A4 selection-noise check only (alternative K3 seed)'}


def view(d, rows, gap=None, lap=None):
    rows = np.asarray(rows)
    return SimpleNamespace(game=d.game[rows], driver=d.driver[rows], track=d.track[rows], session=d.session[rows],
                           setup_hash=np.asarray(d.setup_hash).astype(str)[rows],
                           lap_s=d.lap_s[rows] if lap is None else np.asarray(lap),
                           gap=d.gap[rows] if gap is None else np.asarray(gap), exact=np.asarray(d.exact)[rows],
                           person=d.person[rows], n=len(rows))


def pooled_sd(x, key):
    """Pooled within-group SD of x over groups with >= 2 rows (None if there are none)."""
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    m = cnt[inv] > 1
    if not m.any():
        return None
    _, g = np.unique(inv[m], return_inverse=True)
    mu = np.bincount(g, weights=x[m]) / np.bincount(g)
    res = x[m] - mu[g]
    return float(np.sqrt((res ** 2).sum() / (m.sum() - g.max() - 1)))


def pairs(d, v, mask=None) -> int:
    m = np.ones(v.n, bool) if mask is None else mask
    return ranking_stats(v, m)['pairs'] if m.any() else 0


def quality(d, v, pre) -> dict:
    """Spec-4 table (A12: rule checks and descriptive rows are labelled as such in the text log)."""
    k1 = _keys(v.game, v.driver, v.track, v.session, v.setup_hash, np.round(v.lap_s, 6))
    k2 = _keys(v.game, v.driver, v.track, v.session, v.setup_hash)
    per_setup = np.bincount(_keys(v.game, v.track, v.setup_hash))
    tn = np.array(d.track_names, object)[v.track]
    bcn = tn == BARCELONA_TARGET
    out = {'rows': int(v.n), 'persons': int(len(np.unique(v.person))), 'exact_rows': int(v.exact.sum()),
           'check_duplicate_rows_K1': int(v.n - len(np.unique(k1))), 'check_repeat_rows_K2': int(v.n - len(np.unique(k2))),
           'preset_rows': int(pre.sum()), 'preset_share': float(pre.mean()),
           'max_rows_per_setup_per_layout': int(per_setup.max()),
           'p99_rows_per_setup_per_layout': float(np.percentile(per_setup, 99)),
           'label_sd_descriptive': float(np.std(v.gap)), 'pairs_all': pairs(d, v),
           'barcelona_rows': int(bcn.sum()), 'barcelona_pairs': pairs(d, v, bcn),
           'label_sd_per_session': {}, 'within_repeat_sd_per_session': {}, 'rows_per_game': {}, 'pairs_per_game': {},
           'tt_pairs_per_game': {}}
    tt = d.sessions.index('TT')
    for si, s in enumerate(d.sessions):
        m = v.session == si
        out['label_sd_per_session'][s] = float(np.std(v.gap[m])) if m.any() else None
        out['within_repeat_sd_per_session'][s] = pooled_sd(v.gap[m], k2[m]) if m.any() else None
    for gi, g in enumerate(d.games):
        m = v.game == gi
        out['rows_per_game'][g] = int(m.sum())
        out['pairs_per_game'][g] = pairs(d, v, m)
        out['tt_pairs_per_game'][g] = pairs(d, v, m & (v.session == tt))
    return out


def per_game(d, rows) -> dict:
    return {g: int((d.game[np.asarray(rows)] == i).sum()) for i, g in enumerate(d.games)}


def per_person_loss(d, rows) -> dict:
    """A13: rows removed per person (parent -> build), summarised without ids."""
    u, n0 = np.unique(d.person, return_counts=True)
    n1 = np.array([int((d.person[np.asarray(rows)] == p).sum()) for p in u])
    share = 1 - n1 / n0
    top = np.argsort(-(n0 - n1))[:5]
    return {'persons_parent': int(len(u)), 'persons_kept': int((n1 > 0).sum()), 'persons_lost_entirely': int((n1 == 0).sum()),
            'persons_losing_over_half': int((share > .5).sum()), 'median_share_removed': float(np.median(share)),
            'top5_removed_rows': [int(n0[i] - n1[i]) for i in top],
            'top5_removed_share_of_all_removed': float((n0[top] - n1[top]).sum() / max(1, (n0 - n1).sum())),
            'top5_share_of_own_rows': [float(share[i]) for i in top]}


def collision_check(d) -> dict:
    """A12: identical lap times between different drivers in one (game, layout, session) vs the count expected by
    chance at 1 ms resolution (unordered pairs 1-10 ms apart / 20: each nonzero |difference| has two signs)."""
    grp = (d.game * len(d.track_names) + d.track) * len(d.sessions) + d.session
    obs = near = 0
    for g in np.unique(grp):
        idx = np.flatnonzero(grp == g)
        x = np.round(d.lap_s[idx] * 1000).astype(np.int64)
        o = np.argsort(x, kind='stable')
        x, dr = x[o], d.driver[idx][o]
        for i in range(len(x)):
            j = i + 1
            while j < len(x) and x[j] - x[i] <= 10:
                if dr[j] != dr[i]:
                    obs += x[j] == x[i]
                    near += x[j] != x[i]
                j += 1
    return {'observed_equal_pairs': int(obs), 'pairs_1_to_10_ms': int(near), 'expected_equal_pairs': near / 20.,
            'method': 'local-uniform expectation at 1 ms resolution; pairs of different drivers in one (game, layout, session)'}


def write_build(src: Path, dst: Path, d, r: dict, name: str, summ0: dict, log: dict) -> str:
    z = np.load(src / 'dataset.npz', allow_pickle=False)
    n, rows = d.n, r['rows']
    out = {}
    for k in z.files:
        a = z[k]
        if k in ROW_ARRAYS or (k.startswith('assist_') and k != 'assist_names'):
            if a.shape[0] != n:
                raise ValueError(f'{k}: expected a row array of length {n}')
            out[k] = a[rows]
        else:
            if a.ndim and a.shape[0] == n and not k.startswith(('lap_', 'seg', 'ctx_')):
                raise ValueError(f'{k}: unclassified array of row length')
            out[k] = a
    out['c4_lap_rep_s'] = out['lap_s'].astype(float)
    out['lap_s'], out['gap'], out['label_median_s'] = r['lap_s'], r['gap'], r['median_s']
    out['sample_weight'] = np.ones(len(rows))
    out['c4_source_row'], out['c4_k2_n'], out['c4_k2_ss'] = rows.astype(np.int64), r['k2_n'], r['k2_ss']
    dst.mkdir(parents=True)
    np.savez_compressed(dst / 'dataset.npz', **out)
    s = copy.deepcopy(summ0)
    tname, gname = np.array(d.track_names, object), np.array(d.games, object)
    rT, ex = out['round_T'].astype(bool), out['exact_lap'] >= 0
    s.update(created_utc=runs.utc_now(), argv=sys.argv[1:], stage='C4', build=name,
             counts=summ0['counts'] + [[f'C4 {k}', int(len(x))] for k, x in r['steps']],
             label_filter=r['info']['label_report'],
             round_T={'rows': int(rT.sum()), 'exact': int(ex.sum()), 'exact_lap_ok': int(out['exact_lap_ok'].sum())})
    g_, t_ = gname[out['game']], tname[out['track']]
    s['rows_per_game_layout'] = {f'{a}|{b}': {'E': int(((g_ == a) & (t_ == b)).sum()),
                                              'T': int(((g_ == a) & (t_ == b) & rT).sum()),
                                              'exact': int(((g_ == a) & (t_ == b) & ex).sum())}
                                 for a, b in sorted(set(zip(g_, t_)))}
    v = view(d, rows, r['gap'], r['lap_s'])
    s['ranking_pairs_per_game'] = {g: ranking_stats(v, v.game == i) for i, g in enumerate(d.games)}
    s['knob_sd_per_game'] = {g: dict(zip(KNOB_ORDER, map(float, out['p'][out['game'] == i].std(0))))
                             for i, g in enumerate(d.games) if (out['game'] == i).any()}
    bcn, spain = t_ == BARCELONA_TARGET, np.isin(t_, SPAIN_ALL)
    s['barcelona'] = {'target': BARCELONA_TARGET, 'rows_E': int(bcn.sum()), 'rows_T': int((bcn & rT).sum()),
                      'spain_all_E': int(spain.sum()), 'spain_all_T': int((spain & rT).sum())}
    info = {k: v for k, v in r['info'].items() if k != 'k2_telemetry_not_representative_rows'}
    s['c4'] = {'build': name, 'role': ROLE[name], 'parent_dir': src.name, 'parent_build_sha256': d.build_sha256,
               'parent_data_hash': d.data_hash, 'rules': log['rules'], 'config': log['config'], 'info': info,
               'frozen_presets': log['frozen_presets'], 'session_weights': 'estimated per training fold (A5)',
               'note': 'data_hash and person ids are those of the parent (A7); the build is identified by build_sha256'}
    s['c4_provenance'] = log['provenance']
    (dst / 'summary.json').write_text(runs.to_json(s, indent=1) + '\n')
    d2 = load_c3data(dst)                                      # the C3 loader reads it unchanged
    assert d2.n == len(rows) and np.allclose(d2.gap, r['gap']) and d2.data_hash == d.data_hash
    return d2.build_sha256


def examples(d, r) -> dict:
    """A few anonymous examples per rule (game, layout, session, lap times; no ids)."""
    (_, r1), (_, r2), (_, r3) = r['steps'][:3]
    tn = np.array(d.track_names, object)
    ex = {'K1': [], 'K2': [], 'K3': []}
    for i in np.setdiff1d(np.arange(d.n), r1)[:3]:
        ex['K1'].append({'game': d.games[d.game[i]], 'layout': tn[d.track[i]], 'session': d.sessions[d.session[i]],
                         'lap_s': float(d.lap_s[i])})
    k2 = _keys(d.game, d.driver, d.track, d.session, np.asarray(d.setup_hash).astype(str))
    cnt = np.bincount(k2[r1])
    for k in [k for k in np.unique(k2[r1]) if cnt[k] >= 3][:3]:
        g = r1[k2[r1] == k]
        ex['K2'].append({'game': d.games[d.game[g[0]]], 'layout': tn[d.track[g[0]]],
                         'session': d.sessions[d.session[g[0]]], 'laps_s': sorted(map(float, d.lap_s[g])),
                         'label_lap_s': float(np.median(d.lap_s[g])), 'best_s': float(d.lap_s[g].min())})
    pre = r['preset']
    gs = _keys(d.game, np.asarray(d.setup_hash).astype(str))
    top = sorted(np.unique(gs[pre]), key=lambda k: -int((gs == k).sum()))[:10]
    for k in top:
        g = np.flatnonzero(gs == k)
        kept = np.intersect1d(g, r3)
        ex['K3'].append({'game': d.games[d.game[g[0]]], 'drivers': int(len(np.unique(d.driver[g]))),
                         'rows_parent': int(len(g)), 'rows_after_K3': int(len(kept)),
                         'layouts': int(len(np.unique(d.track[g]))), 'median_gap_pct': float(np.median(d.gap[g]))})
    return ex


def _fmt(v):
    return f'{"-":>15s}' if v is None else f'{v:15.4g}' if isinstance(v, float) else f'{v:>15}'


def text_log(log) -> str:
    L = [f"C4 cleaning of build {log['parent']['dir']} (rows {log['parent']['rows']})", '']
    games = list(log['per_game']['parent'])
    L.append(f"{'step':52s} " + ' '.join(f'{g:>8s}' for g in games) + f"{'total':>8s}")
    for step, pg in log['per_game'].items():
        L.append(f'{step:52s} ' + ' '.join(f'{pg[g]:8d}' for g in games) + f'{sum(pg.values()):8d}')
    for name, b in log['builds'].items():
        L += ['', f"{name} ({b['role']}): K2 {b['info']['k2_mode']}, K3 {b['k3']}, checks {b['info']['filter_checks']}",
              f"  robust z recomputed: {b['info']['label_report']['passes']}; small groups exempt "
              f"{b['info']['label_report']['small_groups']}; exact laps not the K2 representative: "
              f"{b['info']['k2_telemetry_not_representative']}", f"  rows removed per person: {b['per_person']}"]
        if b.get('sigma_all_persons'):
            L.append(f"  session sigma (all persons, pre-K2 spread; per-fold values in training): "
                     f"{b['sigma_all_persons']} -> weights {b['weights_all_persons']} (audit {log['config']['audit_weight']})")
    L += ['', 'before / after (rows marked check_ are rule checks, true by construction; label SD is descriptive: a '
              'median of n has a lower variance even without any bias removed)']
    q = log['quality']
    cols = list(q)
    L.append(f"{'':38s}" + ''.join(f'{c:>15s}' for c in cols))
    for k in [k for k in q[cols[0]] if not isinstance(q[cols[0]][k], dict)]:
        L.append(f'{k:38s}' + ''.join(_fmt(q[c][k]) for c in cols))
    for k in [k for k in q[cols[0]] if isinstance(q[cols[0]][k], dict)]:
        for sub in q[cols[0]][k]:
            L.append(f'{k + " " + sub:38s}' + ''.join(_fmt(q[c][k].get(sub)) for c in cols))
    L += ['', f"pairs lost per game (all sessions / TT): {log['pairs_lost_share']}",
          f"identical lap times (A12): {log['collisions']}", '', 'examples (no ids)']
    for k, v in log['examples'].items():
        for e in v:
            L.append(f'{k}: {e}')
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--src', default=str(SRC))
    ap.add_argument('--out', default=str(REPO_ROOT / 'runs/critic_c4/data'))
    args = ap.parse_args(argv)
    from rlsetup.critic.sources.f1_reference import REAL_POLE_S
    from rlsetup.provenance import run_provenance
    src = Path(args.src)
    d = load_c3data(src)
    summ0 = json.loads((src / 'summary.json').read_text())
    cfg = C4CleanConfig()
    res = {name: clean(d, cfg, REAL_POLE_S, **kw) for name, kw in BUILDS.items()}
    prov = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
            for k, v in run_provenance().items()}
    code = hashlib.sha256(b''.join(f.encode() + (REPO_ROOT / f).read_bytes() for f in CODE)).hexdigest()
    pre = res['CLEAN_TT']['preset']
    setup = np.asarray(d.setup_hash).astype(str)
    frozen = sorted({(d.games[g], h) for g, h in zip(d.game[pre], setup[pre])})
    per = {'parent': per_game(d, np.arange(d.n))}
    for k, x in res['CLEAN_ALL']['steps'][:3]:
        per[k] = per_game(d, x)
    for name, r in res.items():
        per[f'{name} (K4 + robust z)'] = per_game(d, r['rows'])
    qual = {'OLD': quality(d, view(d, np.arange(d.n)), pre)}
    for name, r in res.items():
        qual[name] = quality(d, view(d, r['rows'], r['gap'], r['lap_s']), pre[r['rows']])
    lost = {}
    for g in d.games:
        lost[g] = {'all': None if not qual['OLD']['pairs_per_game'][g] else
                   1 - qual['CLEAN_ALL']['pairs_per_game'][g] / qual['OLD']['pairs_per_game'][g],
                   'TT': None if not qual['OLD']['tt_pairs_per_game'][g] else
                   1 - qual['CLEAN_TT']['tt_pairs_per_game'][g] / qual['OLD']['tt_pairs_per_game'][g]}
    log = {'created_utc': runs.utc_now(), 'parent': {'dir': src.name, 'rows': d.n, 'build_sha256': d.build_sha256,
                                                      'data_hash': d.data_hash},
           'rules': {'K1': 'same (game, driver, layout, session, setup hash, lap time) -> keep one',
                     'K2': 'same (game, driver, layout, session, setup hash) -> one row; label lap = the median lap '
                           '(A1); representative row = the lap closest to the median, ties: earlier date, then lower '
                           'row; telemetry not reassigned',
                     'K3': f'preset = setup used by >= {cfg.preset_min_drivers} distinct drivers of the game (parent '
                           'build, frozen); keep preset rows whose driver ran >= 2 distinct setups on that (game, '
                           f'layout); the rest capped at {cfg.preset_keep_per_cell} rows per (game, layout, preset) by '
                           'whole (driver, preset, layout) groups in a seeded order',
                     'K4': 'CLEAN_TT = Time Trial rows; CLEAN_ALL = all sessions; session weights per training fold '
                           '(A5), clipped to [0.1, 1]',
                     'C3 filters': 'dry, 15 knobs, OCD box checked (row-level); hard cut re-checked on the K2 lap; '
                                   'robust z <= 3.5 per (game, layout, session), groups < 10 exempt, recomputed per '
                                   'build; labels recomputed'},
           'config': {'preset_min_drivers': cfg.preset_min_drivers, 'preset_keep_per_cell': cfg.preset_keep_per_cell,
                      'preset_seed_salt': cfg.preset_seed_salt, 'preset_seed_salt_alt': cfg.preset_seed_salt_alt,
                      'k2_mode': cfg.k2_mode, 'audit_weight': dict(cfg.audit_weight), 'weight_clip': list(cfg.weight_clip)},
           'frozen_presets': {'n': len(frozen), 'rows_parent': int(pre.sum()),
                              'list': [{'game': g, 'setup_hash': h} for g, h in frozen]},
           'per_game': per, 'quality': qual, 'pairs_lost_share': lost, 'collisions': collision_check(d),
           'code_sha256': code, 'provenance': prov, 'builds': {}}
    for name, r in res.items():
        b = {'role': ROLE[name], 'info': {k: v for k, v in r['info'].items() if k not in ('k3',)},
             'k3': {k: v for k, v in r['info']['k3'].items() if k != 'kept_group_keys'},
             'k3_kept_group_keys': r['info']['k3']['kept_group_keys'], 'per_person': per_person_loss(d, r['rows'])}
        if name == 'CLEAN_ALL':
            sg = session_sigma(d.session[r['rows']], r['k2_n'], r['k2_ss'], np.ones(len(r['rows']), bool), d.sessions)
            b['sigma_all_persons'], b['weights_all_persons'] = sg, session_weights(sg, cfg.tt_session, cfg.weight_clip)
        log['builds'][name] = b
    log['examples'] = examples(d, res['CLEAN_ALL'])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.out) / stamp
    out.mkdir(parents=True)
    for name, r in res.items():
        log['builds'][name]['build_sha256'] = write_build(src, out / name, d, r, name, summ0, log)
    runs.write_json(out / 'clean_log.json', log)
    (out / 'clean_log.txt').write_text(text_log(log))
    print(text_log(log))
    print(f'wrote {out}')
    return out


if __name__ == '__main__':
    main()
