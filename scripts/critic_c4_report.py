"""C4 comparison report (spec 3, 4 with review A2, A4, A8-A13) on the stored out-of-fold predictions.

Models: T0 and T2 per build (OLD = the C3 runs, CLEAN_TT, CLEAN_ALL), plus T0 on CLEAN_TT_BESTN (A2) and CLEAN_TT_SEED2
(A4). The primary score of a model is its critic 3 (the twin mean of the setup part; the part every build trains on
rows A); critic 1 at e = 0 is reported next to it (descriptive).
- A8 common test: all CLEAN_TT rows; each row's prediction comes from the F_person fold that holds its person out,
  for salts r0-r2 (outcomes averaged over the salts per pair, as C3); pairs = C3 pairs_of on CLEAN_TT (session TT).
  MAE: each model's full prediction converted to lap seconds with its own build's group median, then compared with
  the CLEAN_TT label lap; also as a CLEAN_TT % gap.
- OLD-defined TT test: the OLD build's TT rows and OLD pairs; clean models predict them from their saved critic-3
  twins of the fold that holds the person out (setup part, so pair accuracy only).
- Person-cluster bootstrap, 2,000 draws, shared resamples for paired differences (C3 Evaluator seed).
- A9 decision with the frozen rule in the run's decision_rule.json; A11 placebo (bar, real - placebo margin, guard-off
  diagnostic, low-power flag); A10 TD3 floor checks if TD3-test runs are given.
Writes <run>/c4_report.json and prints a short summary.
"""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c4_config import DECISION_RULE, N_BOOT, OLD_RUNS, TIE_BUILD      # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                           # noqa: E402

REPS = (0, 1, 2)
BOOT_SEED = 0


def _avg(a):
    a = np.asarray(a, float)
    cnt = np.isfinite(a).sum(0)
    return np.where(cnt > 0, np.nansum(a, 0) / np.maximum(cnt, 1), np.nan)


class Model:
    """Out-of-fold predictions of one (build, trial) run, mapped to the rows of a target build."""

    def __init__(self, run_dir: Path, label: str):
        import critic_c3_eval as E
        self.run, self.label = Path(run_dir), label
        self.c = E.Ctx(self.run)
        self.d = self.c.d
        z = np.load(Path(self.d.source_dir) / 'dataset.npz')
        self.src = z['c4_source_row'] if 'c4_source_row' in z.files else np.arange(self.d.n)

    def collect(self, key, variant='main', reps=REPS):
        return self.c.collect(self.run, self.label, 'E', variant, 'F_person', reps, key)

    def on(self, target_src, arr):
        """(R, n_target): arr (R, n_self) re-indexed to target rows given by their parent rows `target_src`."""
        pos = {int(s): i for i, s in enumerate(self.src)}
        idx = np.array([pos.get(int(s), -1) for s in target_src])
        out = np.full((arr.shape[0], len(target_src)), np.nan)
        ok = idx >= 0
        out[:, ok] = arr[:, idx[ok]]
        return out


def pair_items(setup, pairs, y):
    from rlsetup.critic.metrics import pair_outcomes
    out = []
    for s in np.atleast_2d(setup):
        ok = np.isfinite(s[pairs[:, 0]]) & np.isfinite(s[pairs[:, 1]])
        o = np.full(len(pairs), np.nan)
        o[ok] = pair_outcomes(pairs[ok], s, y)
        out.append(o)
    return _avg(out)


class Test:
    """A test set: rows (in a target build), its pairs, persons and the bootstrap universe."""

    def __init__(self, d, rows_mask, name):
        from rlsetup.critic.metrics import ClusterBoot, pairs_of
        self.d, self.name = d, name
        m = np.asarray(rows_mask, bool)
        P = pairs_of(d.game, d.driver, d.track, d.session, d.setup_hash, d.gap, np.flatnonzero(m))
        self.pairs = P
        self.pp = d.person[P[:, 0]]
        self.rows = np.flatnonzero(m)
        self.boot_pairs = ClusterBoot(np.unique(self.pp), N_BOOT, BOOT_SEED)
        self.boot_rows = ClusterBoot(np.unique(d.person[self.rows]), N_BOOT, BOOT_SEED)

    def _ratio(self, boot, v, persons):
        from rlsetup.critic.metrics import ratio_metric
        ok = np.isfinite(v)
        if not ok.any():
            return {'point': None, 'ci': [None, None], 'n': 0}
        return ratio_metric(boot, v[ok], np.ones(ok.sum()), persons[ok])

    def pair_acc(self, setup, mask=None):
        o = pair_items(setup, self.pairs, self.d.gap)
        if mask is not None:
            o = np.where(mask, o, np.nan)
        return self._ratio(self.boot_pairs, o, self.pp) | {'n_pairs': int(np.isfinite(o).sum()),
                                                           'n_persons': int(len(np.unique(self.pp[np.isfinite(o)])))}

    def pair_diff(self, a, b, mask=None):
        o = pair_items(a, self.pairs, self.d.gap) - pair_items(b, self.pairs, self.d.gap)
        if mask is not None:
            o = np.where(mask, o, np.nan)
        return self._ratio(self.boot_pairs, o, self.pp) | {'n_pairs': int(np.isfinite(o).sum())}

    def mae(self, err_rows):
        """err_rows (R, n_target) absolute errors; averaged over salts, ratio over persons of the test rows."""
        e = _avg(err_rows)[self.rows]
        return self._ratio(self.boot_rows, e, self.d.person[self.rows])


def verdict(s, s_old_point=None):
    if s is None or s.get('ci', [None])[0] is None:
        return 'not available'
    lo, hi = s['ci']
    if lo > 0 and (s_old_point is None or s_old_point > 0):
        return 'improves'
    if hi < 0:
        return 'worse'
    if lo > 0:
        return 'no measurable change (A8 CI > 0, OLD-test point <= 0)'
    return 'no measurable change'


def old_test_setup(model: Model, d_old, rows_old, folds_old):
    """Critic-3 setup predictions of `model` on OLD rows: (R, n_old), each row by the fold holding its person out."""
    import torch
    from rlsetup.critic.c3_train import predict_twins
    out = np.full((len(REPS), d_old.n), np.nan)
    for i, r in enumerate(REPS):
        f = folds_old['F_person'][r]
        for k in range(5):
            pt = model.run / 'jobs' / f'{model.label}_E_main_F_person_r{r}_f{k}.pt'
            rows = rows_old[f[rows_old] == k]
            if not pt.exists() or not len(rows):
                continue
            fits = torch.load(pt, weights_only=False)
            out[i, rows] = predict_twins(fits, d_old, rows, nuisance=False)['setup']
    return out


def adopt(con: dict) -> dict:
    """A9 step 3 on the contrasts {'T0: CLEAN_TT - OLD': {'A8': summary, 'verdict'}, ...}."""
    worse = {b: any((con.get(f'{t}: {b} - OLD') or {}).get('verdict') == 'worse' for t in ('T0', 'T2'))
             for b in ('CLEAN_TT', 'CLEAN_ALL')}
    cand = [b for b in ('CLEAN_TT', 'CLEAN_ALL') if not worse[b]]
    dirs = []
    if len(cand) == 2:
        for t in ('T0', 'T2'):
            c = con.get(f'{t}: CLEAN_TT - CLEAN_ALL')
            if c and c['A8']['ci'][0] is not None:
                dirs.append('CLEAN_TT' if c['A8']['ci'][0] > 0 else 'CLEAN_ALL' if c['A8']['ci'][1] < 0 else 'tie')
        if dirs and all(x == dirs[0] for x in dirs) and dirs[0] != 'tie':
            chosen, why = dirs[0], f'CLEAN_TT - CLEAN_ALL excludes 0 in the same direction for {len(dirs)} models'
        else:
            chosen, why = TIE_BUILD, f'tie (per model: {dirs}) -> {TIE_BUILD} (Ibrahim)'
    elif cand:
        chosen, why = cand[0], 'the other clean build is worse than OLD'
    else:
        chosen, why = 'OLD', 'both clean builds are worse than OLD'
    return {'worse_than_old': worse, 'tt_vs_all_per_model': dirs, 'chosen_build': chosen, 'why': why,
            'interpretation': 'a build is "worse" if CI high < 0 for T0 or T2; CLEAN_TT vs CLEAN_ALL is decided only '
                              'when both models exclude 0 in the same direction, otherwise the tie rule'}


def report(run: Path, td3_runs=()):
    from rlsetup.critic.c3_config import BARCELONA_TARGET
    from rlsetup.critic.c3_train import set_barcelona
    from rlsetup.critic.c3data import load_c3data
    from rlsetup.critic.folds import load_folds
    set_barcelona(BARCELONA_TARGET)
    rule = json.loads((run / 'decision_rule.json').read_text())
    if rule != json.loads(runs.to_json(DECISION_RULE)):
        raise RuntimeError('decision_rule.json differs from the frozen C4 rule')
    models = {}
    for trial, old in OLD_RUNS.items():
        models[f'OLD|{trial}'] = Model(REPO_ROOT / old, trial)
    for sub in sorted(p for p in run.iterdir() if (p / 'config.json').exists() and (p / 'jobs').exists()):
        cfg = json.loads((sub / 'config.json').read_text())
        models[f"{cfg['build']}|{cfg['trial']}"] = Model(sub, cfg['trial'])
    tt_sub = run / 'CLEAN_TT_T0'
    d_tt = models['CLEAN_TT|T0'].d
    src_tt = models['CLEAN_TT|T0'].src
    d_old = models['OLD|T0'].d
    folds_old = models['OLD|T0'].c.folds
    A8 = Test(d_tt, np.ones(d_tt.n, bool), 'A8 common test (CLEAN_TT rows)')
    tt_old = d_old.session == d_old.sessions.index('TT')
    OT = Test(d_old, tt_old, 'OLD-defined TT test')
    clog = json.loads((Path(d_tt.source_dir).parent / 'clean_log.json').read_text())
    sigma_tt = clog['builds']['CLEAN_ALL']['sigma_all_persons']['TT']
    dy = np.abs(d_tt.gap[A8.pairs[:, 0]] - d_tt.gap[A8.pairs[:, 1]])
    big = dy >= sigma_tt
    lap_tt = d_tt.label_median_s * (1 + d_tt.gap / 100.)
    res = {'tests': {'A8': {'rows': int(d_tt.n), 'pairs': int(len(A8.pairs)), 'persons_in_pairs': int(len(np.unique(A8.pp)))},
                     'OLD_TT': {'rows': int(tt_old.sum()), 'pairs': int(len(OT.pairs)),
                                'persons_in_pairs': int(len(np.unique(OT.pp)))},
                     'big_pairs_sigma_tt': sigma_tt, 'big_pairs': int(big.sum())},
           'models': {}, 'rule': rule}
    S, S1, SO = {}, {}, {}
    for name, m in models.items():
        setup = m.on(src_tt, m.collect('c3_setup'))
        full = m.on(src_tt, m.collect('c3_full'))
        med = m.on(src_tt, np.broadcast_to(m.d.label_median_s, (len(REPS), m.d.n)))
        lap_pred = med * (1 + full / 100.)
        c1 = m.on(src_tt, m.collect('c1_e0_setup'))
        S[name], S1[name] = setup, c1
        r = {'A8_pair_acc': A8.pair_acc(setup), 'A8_pair_acc_big_pairs': A8.pair_acc(setup, big),
             'A8_mae_s': A8.mae(np.abs(lap_pred - lap_tt[None])),
             'A8_mae_pct_clean_tt_gap': A8.mae(np.abs(100 * (lap_pred / d_tt.label_median_s[None] - 1) - d_tt.gap[None])),
             'A8_critic1_e0_pair_acc': A8.pair_acc(c1), 'A8_coverage_rows': float(np.isfinite(_avg(setup)).mean())}
        if name.startswith('OLD'):
            so = m.collect('c3_setup')
        else:
            so = old_test_setup(m, d_old, np.flatnonzero(tt_old), folds_old)
        SO[name] = so
        r['OLD_TT_pair_acc'] = OT.pair_acc(so)
        # review risk: per-game pair accuracy (a game under ~30 pairs is noise)
        r['A8_pair_acc_per_game'] = {g: A8.pair_acc(setup, d_tt.game[A8.pairs[:, 0]] == gi)
                                     for gi, g in enumerate(d_tt.games) if (d_tt.game[A8.pairs[:, 0]] == gi).any()}
        # A12: per-session noise = residual SD after the nuisance-only fit on held-out persons (own build labels)
        nu, c3f = _avg(m.collect('nuis_full')), _avg(m.collect('c3_full'))
        r['residual_sd_own_build'] = {
            sn: {'after_nuisance': float(np.nanstd((m.d.gap - nu)[m.d.session == si])) if (m.d.session == si).any() else None,
                 'after_critic3': float(np.nanstd((m.d.gap - c3f)[m.d.session == si])) if (m.d.session == si).any() else None,
                 'rows': int(((m.d.session == si) & np.isfinite(nu)).sum())}
            for si, sn in enumerate(m.d.sessions)}
        res['models'][name] = r
    # A9 contrasts
    con = {}
    for trial in ('T0', 'T2'):
        for a, b in (('CLEAN_TT', 'OLD'), ('CLEAN_ALL', 'OLD'), ('CLEAN_TT', 'CLEAN_ALL')):
            ka, kb = f'{a}|{trial}', f'{b}|{trial}'
            if ka not in S or kb not in S:
                continue
            a8 = A8.pair_diff(S[ka], S[kb])
            ot = OT.pair_diff(SO[ka], SO[kb])
            con[f'{trial}: {a} - {b}'] = {'A8': a8, 'OLD_TT': ot, 'A8_big_pairs': A8.pair_diff(S[ka], S[kb], big),
                                          'verdict': verdict(a8, ot.get('point')) if b == 'OLD' else None,
                                          'critic1_e0_A8': A8.pair_diff(S1[ka], S1[kb])}
    res['contrasts'] = con
    # A2 / A4 checks
    chk = {}
    if 'CLEAN_TT_BESTN|T0' in S:
        chk['A2_bestn_minus_median_T0'] = A8.pair_diff(S['CLEAN_TT_BESTN|T0'], S['CLEAN_TT|T0'])
        chk['A2_bestn_T0_pair_acc'] = res['models']['CLEAN_TT_BESTN|T0']['A8_pair_acc']
    if 'CLEAN_TT_SEED2|T0' in S:
        chk['A4_seed2_minus_seed1_T0'] = A8.pair_diff(S['CLEAN_TT_SEED2|T0'], S['CLEAN_TT|T0'])
        chk['A4_seed2_T0_pair_acc'] = res['models']['CLEAN_TT_SEED2|T0']['A8_pair_acc']
    res['checks'] = chk
    # A9 step 3: adoption
    res['adoption'] = adopt(con)
    # A11 placebo
    pl = {}
    for name, m in models.items():
        if name.startswith(('CLEAN_TT_BESTN', 'CLEAN_TT_SEED2')):
            continue
        met = m.run / 'metrics.json'
        bar = json.loads(met.read_text()).get(f'{m.label}|E', {}).get('placebo') if met.exists() else None
        real = m.collect('c3_setup', reps=(0,))
        plc = m.collect('c3_setup', 'placebo', reps=(0,))
        own = Test(m.d, np.isfinite(plc).any(0), 'own rows A')
        g_dir = run / 'guardoff' / name.replace('|', '_')
        go = np.full((1, m.d.n), np.nan)
        for k in range(5):
            p = g_dir / f'{m.label}_E_placebo_guardoff_F_person_r0_f{k}.npz'
            if p.exists():
                z = np.load(p)
                go[0, z['c3_setup__rows']] = z['c3_setup']
        pl[name] = {'bar': bar, 'real_minus_placebo_pair_acc': own.pair_diff(real, plc),
                    'placebo_pair_acc_own_rows': own.pair_acc(plc),
                    'guard_off_placebo_pair_acc': own.pair_acc(go) if np.isfinite(go).any() else None}
    for name in pl:
        b = pl[name]['placebo_pair_acc_own_rows']
        old = pl.get(f"OLD|{name.split('|')[1]}", {}).get('placebo_pair_acc_own_rows')
        if b['ci'][0] is not None and old and old['ci'][0] is not None:
            ratio = (b['ci'][1] - b['ci'][0]) / (old['ci'][1] - old['ci'][0])
            pl[name]['ci_width_vs_old'] = ratio
            passes = (pl[name]['bar'] or {}).get('passes')
            pl[name]['label'] = ('pass, low power' if passes and ratio > 1.3 else 'pass' if passes else
                                 'fail (C3 open point 1: guard prior, not leakage)' if passes is False else 'n/a')
    res['placebo'] = pl
    # review risk (A5): per-fold session sigma spread in the weighted build (should stay within +-20 %)
    sw = {}
    for name, m in models.items():
        sig = [json.loads(p.read_text())['info'].get('c4', {}).get('session_weights') for p in sorted((m.run / 'jobs').glob('*.json'))]
        sig = [x['sigma'] for x in sig if x]
        if sig:
            sw[name] = {sn: {'min': min(x[sn] for x in sig), 'max': max(x[sn] for x in sig),
                             'max_rel_dev_from_median': float(np.max(np.abs(np.array([x[sn] for x in sig]) /
                                                              np.median([x[sn] for x in sig]) - 1)))}
                        for sn in sig[0]} | {'n_fits': len(sig)}
    res['session_sigma_per_fold'] = sw
    # A10 TD3 floor checks
    if td3_runs:
        res['td3'] = {}
        for tr in td3_runs:
            rep = tr / 'td3_report.json'
            res['td3'][tr.name] = json.loads(rep.read_text()) if rep.exists() else None
    runs.write_json(run / 'c4_report.json', res)
    for k, v in res['models'].items():
        a, o = v['A8_pair_acc'], v['OLD_TT_pair_acc']
        print(f"{k:22s} A8 pair acc {a['point']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] n {a['n_pairs']:4d} | "
              f"OLD-TT {o['point']:.3f} n {o['n_pairs']} | MAE {v['A8_mae_s']['point']:.3f} s")
    for k, v in con.items():
        print(f"{k:32s} A8 {v['A8']['point']:+.3f} [{v['A8']['ci'][0]:+.3f}, {v['A8']['ci'][1]:+.3f}] OLD-TT "
              f"{v['OLD_TT']['point']:+.3f} -> {v['verdict']}")
    print('adoption:', res['adoption'])
    return res
