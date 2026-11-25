"""C4 data cleaning (spec C4 2 with the binding review C4_review A1-A4): rules K1-K3 on the rows of a C3 build, K4
session builds, the C3 row filters re-checked and labels recomputed. Pure functions on arrays;
`scripts/critic_c4_clean.py` does the IO.

Keys are the build's integer codes; no username is read.
- K1 exact duplicate: (game, driver, layout, session, setup hash, lap time) -> keep one.
- K2 repeated laps (review A1): (game, driver, layout, session, setup hash) -> one row whose lap time is the group's
  **median** lap (mode 'median'; 'best' = fastest lap, the A2 sensitivity only). The representative row (date,
  assists, controller, exact_lap) is the lap closest to the median; ties go to the earlier date (unknown dates last),
  then the lower build row. Telemetry is never reassigned: a group whose exact-telemetry lap is not the representative
  is logged. n and the group's within-spread (sum of squared deviations of the % gap to the group median lap, around
  their mean) are kept per collapsed row (A5: the per-fold session sigma is estimated from them).
- K3 presets (A3, A4): a setup is a preset of a game if >= `preset_min_drivers` distinct drivers of that game used it,
  counted once on the parent build before K1 and frozen. A preset row is kept when its driver ran >= 2 distinct setups
  (preset or not) on that (game, layout). The remaining preset rows are capped at `preset_keep_per_cell` rows per
  (game, layout, preset): whole (driver, preset, layout) groups are drawn in a seeded random order
  (`seed_of(salt, game, layout, setup hash)`) and a group is kept if it still fits under the cap.
- K4: CLEAN_TT keeps Time Trial rows; CLEAN_ALL keeps all sessions (session weights are estimated per training fold
  in training, A5; nothing is weighted in the build).
- C3 filters after K1-K3 (and K4): dry / 15 knobs / OCD box are row properties of the build (checked); the B1 hard cut
  lap >= 0.92 x real pole is re-checked on the representative lap time; the robust z <= 3.5 per (game, layout,
  session) with groups < 10 rows exempt is recomputed on the cleaned rows (2 passes, as C3), and the labels (% gap to
  the group median, the median in s) come from it.
"""
from dataclasses import dataclass
import numpy as np
from .config import Config
from .c3_config import C3Config
from .dataset import robust_label
from .train import seed_of


@dataclass(frozen=True)
class C4CleanConfig:
    preset_min_drivers: int = 20                # spec K3: shared by >= 20 distinct drivers of the game
    preset_keep_per_cell: int = 5               # spec K3 / A3: fixed, never tuned on a C4 metric
    preset_seed_salt: str = 'c4preset'          # A4: the fixed seed of the cap draw
    preset_seed_salt_alt: str = 'c4preset_alt'  # A4: the one alternative seed (CLEAN_TT rebuild)
    k2_mode: str = 'median'                     # A1 ('best' = A2 sensitivity build only)
    tt_session: str = 'TT'                      # spec K4
    audit_weight: tuple = (('TT', 1.), ('Quali', .34), ('Race', .30))     # spec K4 (audit; reported next to A5)
    weight_clip: tuple = (.1, 1.)               # A5


def _keys(*cols) -> np.ndarray:
    """(n,) int code of the row-wise tuple of `cols`."""
    arr = np.rec.fromarrays([np.asarray(c) for c in cols])
    return np.unique(arr, return_inverse=True)[1].ravel()


def k1_dedup(key1, exact, rows) -> np.ndarray:
    """K1: one row per key; the row with an exact telemetry lap first, then the lowest index."""
    rows = np.asarray(rows)
    o = rows[np.lexsort((rows, ~np.asarray(exact, bool)[rows]))]
    _, first = np.unique(key1[o], return_index=True)
    return np.sort(o[first])


def k2_collapse(key2, lap_s, date_days, exact, rows, mode: str = 'median'):
    """K2 on `rows`: (representative rows (sorted), lap value per representative, n, ss, telemetry_lost rows).
    mode 'median': value = median lap of the group, representative = the lap closest to it (ties: earlier date,
    unknown dates last, then the lower row); 'best': value = fastest lap, representative = that lap (same ties).
    ss = sum over the group of (g_i - mean g)^2 with g_i = 100 (lap_i / median - 1) (0 for n = 1)."""
    rows = np.asarray(rows)
    k = key2[rows]
    order = np.argsort(k, kind='stable')
    rs, ks = rows[order], k[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(rs)]
    rep, val, n, ss, lost = [], [], [], [], []
    date = np.where(np.asarray(date_days) < 0, np.iinfo(np.int64).max, np.asarray(date_days)).astype(np.int64)
    for a, b in zip(starts, ends):
        g = rs[a:b]
        laps = lap_s[g]
        target = float(np.median(laps)) if mode == 'median' else float(laps.min())
        o = np.lexsort((g, date[g], np.abs(laps - target)))
        r = g[o[0]]
        rep.append(r)
        val.append(target)
        n.append(len(g))
        gg = 100. * (laps / np.median(laps) - 1.)
        ss.append(float(((gg - gg.mean()) ** 2).sum()))
        lost += [int(x) for x in g if exact[x] and x != r]
    rep = np.asarray(rep)
    o = np.argsort(rep)
    return rep[o], np.asarray(val)[o], np.asarray(n)[o], np.asarray(ss)[o], np.asarray(lost, int)


def preset_mask(game, driver, setup_hash, min_drivers: int) -> np.ndarray:
    """(n,) bool: the row's (game, setup) is used by >= min_drivers distinct drivers (A3: on the parent build)."""
    gs = _keys(game, setup_hash)
    pairs = np.unique(np.column_stack([gs, driver]), axis=0)
    n_drv = np.bincount(pairs[:, 0], minlength=gs.max() + 1)
    return n_drv[gs] >= min_drivers


def k3_presets(game, track, driver, setup_hash, pre, rows, cfg: C4CleanConfig, salt: str = None):
    """(kept rows, info) of rule K3 on `rows`; `pre` (n,) the frozen preset flag."""
    rows = np.asarray(rows)
    salt = cfg.preset_seed_salt if salt is None else salt
    gl_drv = _keys(game, track, driver)
    pairs = np.unique(np.column_stack([gl_drv[rows], _keys(setup_hash)[rows]]), axis=0)
    n_setups = np.bincount(pairs[:, 0], minlength=gl_drv.max() + 1)
    within = rows[pre[rows] & (n_setups[gl_drv[rows]] >= 2)]
    other = rows[pre[rows] & (n_setups[gl_drv[rows]] < 2)]
    cellkey = _keys(game, track, setup_hash)
    drawn, kept_keys = [], []
    for k in np.unique(cellkey[other]):
        r = np.sort(other[cellkey[other] == k])
        i = r[0]
        drv = np.unique(driver[r])
        rng = np.random.default_rng(seed_of(salt, int(game[i]), int(track[i]), str(setup_hash[i])))
        total = 0
        for dv in rng.permutation(drv):
            grp = r[driver[r] == dv]
            if total + len(grp) <= cfg.preset_keep_per_cell:
                drawn.append(grp)
                total += len(grp)
                kept_keys.append([int(game[i]), int(track[i]), str(setup_hash[i]), int(dv)])
    drawn = np.concatenate(drawn) if drawn else np.zeros(0, int)
    kept = np.sort(np.concatenate([rows[~pre[rows]], within, drawn]))
    return kept, {'salt': salt, 'preset_rows_in': int(pre[rows].sum()), 'non_preset_rows': int((~pre[rows]).sum()),
                  'kept_within_driver': int(len(within)), 'other_preset_rows': int(len(other)),
                  'kept_drawn': int(len(drawn)), 'kept_group_keys': kept_keys,
                  'n_presets': int(len(np.unique(_keys(game, setup_hash)[pre])))}


def hard_cut_ok(lap_s, game, track, games, track_names, real_pole: dict, ratio: float) -> np.ndarray:
    """(n,) bool: no season-matched real pole, or lap >= ratio x pole (the B1 hard cut, row-level)."""
    t_ref = np.array([real_pole.get((games[g], track_names[t]), np.nan) for g, t in zip(game, track)])
    return ~(np.isfinite(t_ref) & (np.asarray(lap_s) < ratio * t_ref))


def relabel(lap_s, game, track, session, n_tracks: int, n_sessions: int, cfg: Config = Config(),
            cfg3: C3Config = C3Config()):
    """Robust-z filter and labels recomputed on the given rows (arrays already restricted; C3 B1, groups <
    small_group_rows exempt). Returns (keep, gap, median_s, report)."""
    dc = cfg.data
    group = (np.asarray(game) * n_tracks + np.asarray(track)) * n_sessions + np.asarray(session)
    keep, gap, med, rep = robust_label(np.asarray(lap_s, float), group, dc.label_z_max, dc.label_passes, dc.mad_to_sd,
                                       dc.label_retest_all, min_rows=cfg3.data.small_group_rows)
    rep['small_groups'] = len(rep['small_groups'])
    return keep, gap, med, rep


def clean(d, cfg: C4CleanConfig = C4CleanConfig(), real_pole: dict = None, cfg_c: Config = Config(),
          cfg3: C3Config = C3Config(), k2_mode: str = None, salt: str = None, sessions=None) -> dict:
    """Run K1-K3 (+ K4 for `sessions`: None = all) on a loaded C3 build `d`.
    Returns {'rows' (kept parent rows), 'lap_s', 'gap', 'median_s', 'k2_n', 'k2_ss', 'steps': [(name, rows)],
    'info'} with everything aligned to 'rows'."""
    k2_mode = cfg.k2_mode if k2_mode is None else k2_mode
    n = d.n
    idx = np.arange(n)
    exact = np.asarray(d.exact, bool)
    setup = np.asarray(d.setup_hash).astype(str)
    pre = preset_mask(d.game, d.driver, setup, cfg.preset_min_drivers)          # frozen on the parent (A3)
    k1key = _keys(d.game, d.driver, d.track, d.session, setup, np.round(np.asarray(d.lap_s, float), 6))
    k2key = _keys(d.game, d.driver, d.track, d.session, setup)
    r1 = k1_dedup(k1key, exact, idx)
    r2, lap2, n2, ss2, lost = k2_collapse(k2key, np.asarray(d.lap_s, float), d.date_days, exact, r1, k2_mode)
    r3, k3 = k3_presets(d.game, d.track, d.driver, setup, pre, r2, cfg, salt)
    sel3 = np.isin(r2, r3)
    lap3, n3, ss3 = lap2[sel3], n2[sel3], ss2[sel3]
    checks = {'outside_box_rows': int(np.asarray(getattr(d, 'outside_box', np.zeros(n, bool)))[r3].sum()),
              'p_outside_unit_box': int((np.abs(d.p[r3]) > 1 + 1e-9).any(1).sum()),
              'missing_knob_or_lap': int((~np.isfinite(d.p[r3]).all(1) | ~np.isfinite(lap3)).sum())}
    hc = np.ones(len(r3), bool)
    if real_pole is not None:
        hc = hard_cut_ok(lap3, d.game[r3], d.track[r3], d.games, d.track_names, real_pole, cfg_c.data.real_ref_min_ratio)
        checks['hard_cut_fail_rows_dropped'] = int((~hc).sum())
    bad = {k: v for k, v in checks.items() if v and k != 'hard_cut_fail_rows_dropped'}
    if bad:
        raise ValueError(f'C3 row filters fail on cleaned rows: {bad}')
    m4 = hc.copy()
    if sessions is not None:
        m4 &= np.isin(np.array(d.sessions, object)[d.session[r3]], list(sessions))
    r4 = r3[m4]
    keep, gap, med, rep = relabel(lap3[m4], d.game[r4], d.track[r4], d.session[r4], len(d.track_names),
                                  len(d.sessions), cfg_c, cfg3)
    rows = r4[keep]
    return {'rows': rows, 'lap_s': lap3[m4][keep], 'gap': gap[keep], 'median_s': med[keep], 'k2_n': n3[m4][keep],
            'k2_ss': ss3[m4][keep], 'preset': pre,
            'steps': [('K1 exact duplicates', r1), ('K2 repeated laps', r2), ('K3 presets', r3),
                      ('K4 sessions (+ hard cut)', r4), ('robust z recomputed', rows)],
            'info': {'k2_mode': k2_mode, 'k3': k3, 'filter_checks': checks, 'label_report': rep,
                     'k2_telemetry_not_representative': int(len(lost)),
                     'k2_telemetry_not_representative_rows': lost.tolist(),
                     'k2_groups_n_gt1': int((n2 > 1).sum()), 'k2_rows_in_groups_n_gt1': int(n2[n2 > 1].sum()),
                     'k2_n_hist': {int(k): int(v) for k, v in zip(*np.unique(n2, return_counts=True))}}}


def session_sigma(session, k2_n, k2_ss, mask, sessions) -> dict:
    """A5 (frozen choice: pre-K2 within-group spread of the training persons): pooled SD per session of the % gap
    inside the collapsed K2 groups, sqrt(sum ss / sum (n - 1)) over rows `mask` with n > 1."""
    out = {}
    for si, s in enumerate(sessions):
        m = np.asarray(mask, bool) & (np.asarray(session) == si) & (np.asarray(k2_n) > 1)
        dof = float((np.asarray(k2_n)[m] - 1).sum())
        out[s] = float(np.sqrt(np.asarray(k2_ss)[m].sum() / dof)) if dof > 0 else None
    return out


def session_weights(sigma: dict, tt: str = 'TT', clip=(.1, 1.)) -> dict:
    """A5: w_s = clip((sigma_TT / sigma_s)^2, clip); a session without an estimate gets 1."""
    st = sigma.get(tt)
    return {s: (float(np.clip((st / v) ** 2, *clip)) if (st and v) else 1.) for s, v in sigma.items()}


def fold_weights(d, train_rows, k2_n, k2_ss, cfg: C4CleanConfig = C4CleanConfig()) -> tuple:
    """A5 for one training set: (full-length per-row weights by session, sigma per session, weight per session),
    sigma from the training rows `train_rows` only."""
    m = np.zeros(d.n, bool)
    m[np.asarray(train_rows)] = True
    sg = session_sigma(d.session, k2_n, k2_ss, m, d.sessions)
    ws = session_weights(sg, cfg.tt_session, cfg.weight_clip)
    return np.array([ws[d.sessions[s]] for s in d.session]), sg, ws


__all__ = ['C4CleanConfig', 'clean', 'fold_weights', 'hard_cut_ok', 'k1_dedup', 'k2_collapse', 'k3_presets', 'preset_mask', 'relabel',
           'session_sigma', 'session_weights']
