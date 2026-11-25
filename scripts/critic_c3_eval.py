#!/usr/bin/env python
"""C3 evaluation (spec section 4, C3-R7.5, R10.2/5, R16, R17, C3-T1.5) on the stored out-of-fold predictions.

Per trial run (T0 / T1 / T2 / REF from scripts/critic_c3.py) and round:
- critic 3: the C2 block (Barcelona first, pooled, per game, per session: R2 gain, MAE, within-Spearman, pair
  accuracy) per fold set; F_person also split into r0 ("selection set" for T1 / T2) and r1-r2 (confirmatory, R7.5);
  the common round-T telemetry test rows; the Barcelona head (with vs without);
- critic 1 on exact rows: delta R2 (critic 1 - c3_exact), R2 gains, e = 0 pair accuracy on rows A vs critic 3, the B23
  ladder (rung 0; rung 2 = per-job level with the lowest summed inner-validation MSE, and L3, each against the
  matched comparator c3E{L}); rung 1 (rows S) is not run (C3 deviation, see the coder report);
- the style-shuffle ablation (5 seeds, descriptive); T0's critic 2 vs nuisance-only (MAE);
- the placebo bars (C3-R17); paired differences vs T0 (descriptive, except R10.2 eligibility: the delivered rung's
  e = 0 pair accuracy on round-E pairs, F_person r1-r2, vs T0's, CI low > -0.02);
- T0 only: the C2 bootstrap twins vs the TD3 twins (C3-T1.5; pair accuracy, R2 gain, |J1 - J2| on training rows and
  2,000 support-box points) and the query-g Spearman table (C3-R16).
T3 run (scripts/critic_c3_t3.py): lap MAE / R2 gain / pair accuracy of the style-off T3; the critic-2 comparison
(R10.5: style-on T3 vs T0's C2 critic 2 and vs nuisance-only on the round-T held-out telemetry rows, F_person r1-r2 and
F_cell r0-r2, paired CI excluding 0; style-off reported); response accuracy per family vs the segment prior (MAE,
R2 = 1 - SSE / SSE_prior; style-off, R8.6); ablations aux-off (R8.7 rule), track-only, placebo.
Only R10.2 / R10.5 / the bars are confirmatory; every other paired difference is descriptive (R10.6).

Usage: .venv/bin/python scripts/critic_c3_eval.py --run runs/critic_c3/T1_<stamp> --t0 runs/critic_c3/T0_<stamp>
       .venv/bin/python scripts/critic_c3_eval.py --t3 runs/critic_c3/T3_<stamp> --t0 runs/critic_c3/T0_<stamp>
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c3_config import BARCELONA_TARGET, BARS_C3                        # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                          # noqa: E402

FS_REPS = {'F_cell': (0, 1, 2), 'F_person': (0, 1, 2), 'F_hash': (0, )}
LEVELS = ('L1', 'L2', 'L3')


class Ctx:
    def __init__(self, run_dir: Path):
        from rlsetup.critic.c2_config import C2bConfig
        from rlsetup.critic.c3_train import set_barcelona
        from rlsetup.critic.c3data import load_c3data
        from rlsetup.critic.evaluate import Evaluator
        from rlsetup.critic.folds import load_folds
        set_barcelona(BARCELONA_TARGET)
        self.run = Path(run_dir)
        self.cfg_run = json.loads((self.run / 'config.json').read_text())
        self.d = load_c3data(REPO_ROOT / self.cfg_run['data_path'] if 'data_path' in self.cfg_run    # C4 builds
                             else REPO_ROOT / 'runs/critic_c3/data' / self.cfg_run['data_dir'])
        self.folds, self.fsha = load_folds(self.run / 'folds.json', self.d.data_hash, self.d.rows_sha256, self.d.build_sha256)
        self.cfg = C2bConfig()
        self.ev = Evaluator(self.d, self.cfg.eval.n_boot, self.cfg.eval.boot_seed, self.cfg.eval.mde_factor)
        self.missing = []

    def universe(self, rnd):
        return np.ones(self.d.n, bool) if rnd == 'E' else self.d.round_T

    def exact(self):
        return self.d.exact & self.d.has_style

    def rows(self, fs, r, k, rnd, exact=False):
        u = self.universe(rnd) & (self.exact() if exact else True)
        f = self.folds[fs][r]
        return np.flatnonzero(u & (f != k)), np.flatnonzero((f == k) & (self.exact() if exact else True))

    def job(self, run, label, rnd, variant, fs, r, k):
        p = Path(run) / 'jobs' / f'{label}_{rnd}_{variant}_{fs}_r{r}_f{k}.npz'
        if not p.exists():
            self.missing.append(p.name)
            return None
        return np.load(p)

    def info(self, run, label, rnd, variant, fs, r, k):
        p = Path(run) / 'jobs' / f'{label}_{rnd}_{variant}_{fs}_r{r}_f{k}.json'
        return json.loads(p.read_text())['info'] if p.exists() else None

    def collect(self, run, label, rnd, variant, fs, reps, key, choose=None):
        """(len(reps), n) out-of-fold predictions; `choose(fs, r, k)` maps the key per job (rung-2 selection)."""
        out = np.full((len(reps), self.d.n), np.nan)
        for i, r in enumerate(reps):
            for k in range(5):
                z = self.job(run, label, rnd, variant, fs, r, k)
                kk = key if choose is None else choose(fs, r, k, key)
                if z is None or kk not in z.files:
                    continue
                out[i, z[f'{kk}__rows']] = z[kk]
        return out

    def sst(self, fs, reps, rnd, exact=False):
        from rlsetup.critic.metrics import sst_w
        out = np.full((len(reps), self.d.n), np.nan)
        for i, r in enumerate(reps):
            for k in range(5):
                tr, te = self.rows(fs, r, k, rnd, exact)
                if len(tr) and len(te):
                    out[i, te] = sst_w(self.d.gap, self.d.group_key(), np.isin(np.arange(self.d.n), tr), te)
        return out


def _fin(a):
    return np.isfinite(a).any(0)


def _pt(x):
    return None if x is None else x.get('point')


# ---------------------------------------------------------------------------------------------------
# critic 3 / critic 1 / critic 2 of one trial
# ---------------------------------------------------------------------------------------------------
def level_choice(c: Ctx, run, label, rnd):
    """Per job: the B23 level (L1-L3) with the lowest summed inner-validation MSE (twins trained jointly: one choice
    per pair, C3-T1)."""
    cache = {}

    def choose(fs, r, k, key):
        if (fs, r, k) not in cache:
            info = c.info(run, label, rnd, 'main', fs, r, k) or {}
            mse = [(info.get(f'c1{lv}') or [{}])[0].get('inner_val_mse_sum', np.inf) for lv in LEVELS]
            cache[(fs, r, k)] = LEVELS[int(np.argmin(mse))] if np.isfinite(mse).any() else None
        return key.replace('{L}', cache[(fs, r, k)] or 'none')
    return choose, cache


def critic1_bars(res: dict) -> dict:
    from rlsetup.critic.c2_config import BARS
    b = BARS['critic1_exact']
    out = {}
    for fs in b['fold_sets']:
        r = res.get(fs)
        if r is None:
            return {'evaluated': False}
        lo = r['delta_r2']['ci'][0]
        e0 = _pt(r['e0_pair_acc_A_minus_critic3'])
        out[fs] = {'delta_r2_ci_low_ok': lo is not None and lo > b['delta_r2_ci_low_gt'],
                   'e0_ok': e0 is not None and abs(e0) <= b['e0_pair_acc_A_max_abs_diff']}
    out['evaluated'] = True
    out['passes'] = bool(all(v['delta_r2_ci_low_ok'] and v['e0_ok'] for v in out.values() if isinstance(v, dict)))
    return out


def eval_trial(c: Ctx, run, label, rnd, t0=None) -> dict:
    d, ev = c.d, c.ev
    res = {'label': label, 'round': rnd}
    blocks = {}
    for fs, reps in FS_REPS.items():
        c3 = c.collect(run, label, rnd, 'main', fs, reps, 'c3_full')
        if not np.isfinite(c3).any():
            continue
        c3s = c.collect(run, label, rnd, 'main', fs, reps, 'c3_setup')
        nu = c.collect(run, label, rnd, 'main', fs, reps, 'nuis_full')
        sst = c.sst(fs, reps, rnd)
        te = _fin(c3)
        b = {'all_repeats': ev.block(c3, c3s, nu, sst, te, pairs=fs != 'F_hash')}
        if fs == 'F_person' and len(reps) == 3:
            if _fin(c3[:1]).any():
                b['r0_selection_set'] = {'pooled': ev.block(c3[:1], c3s[:1], nu[:1], sst[:1], _fin(c3[:1]))['pooled']}
            if _fin(c3[1:]).any():
                b['r1_r2_confirmatory'] = ev.block(c3[1:], c3s[1:], nu[1:], sst[1:], _fin(c3[1:]))
        if (te & d.round_T).any():
            b['common_round_T_rows'] = ev.block(c3, c3s, nu, sst, te & d.round_T, pairs=fs != 'F_hash').get('pooled')
        if fs != 'F_hash':
            nob = c.collect(run, label, rnd, 'main', fs, reps, 'c3_setup_nobcn')
            bm = te & (d.track_key == BARCELONA_TARGET)
            if bm.any():
                b['barcelona_head'] = {'pair_acc_with_head': ev.pair_acc(c3s, bm), 'pair_acc_without_head': ev.pair_acc(nob, bm),
                                       'diff': ev.pair_diff(c3s, nob, bm)}
        blocks[fs] = b
    res['critic3'] = blocks
    # critic 1 on exact rows + B23 ladder
    c1res, ladder = {}, {}
    choose, chosen = level_choice(c, run, label, rnd)
    for fs in ('F_cell', 'F_person'):
        reps = FS_REPS[fs]
        c1 = c.collect(run, label, rnd, 'main', fs, reps, 'c1_full')
        if not np.isfinite(c1).any():
            continue
        c3e = c.collect(run, label, rnd, 'main', fs, reps, 'c3E_full')
        nue = c.collect(run, label, rnd, 'main', fs, reps, 'nuisE_full')
        sste = c.sst(fs, reps, rnd, exact=True)
        te = _fin(c1)
        c3s = c.collect(run, label, rnd, 'main', fs, reps, 'c3_setup')
        e0 = c.collect(run, label, rnd, 'main', fs, reps, 'c1_e0_setup')
        sub = {}
        for name, m in ev.subsets(te).items():
            if m.any() and not name.startswith('session:'):
                sub[name] = {'delta_r2': ev.r2_diff(c1, c3e, sste, m), 'r2_gain_c1': ev.r2_gain(c1, nue, sste, m),
                             'r2_gain_c3E': ev.r2_gain(c3e, nue, sste, m), 'mae_c1': ev.mae(c1, m), 'mae_c3E': ev.mae(c3e, m)}
        r0 = {'delta_r2': sub['pooled']['delta_r2'], 'e0_pair_acc_A_minus_critic3': ev.pair_diff(e0, c3s, _fin(e0)),
              'e0_pair_acc_A': ev.pair_acc(e0, _fin(e0)), 'subsets': sub}
        lv = {}
        for v, ch in (('selected', choose), ('L3', lambda fs_, r_, k_, key: key.replace('{L}', 'L3'))):
            c1l = c.collect(run, label, rnd, 'main', fs, reps, 'c1{L}_full', choose=ch)
            c3l = c.collect(run, label, rnd, 'main', fs, reps, 'c3E{L}_full', choose=ch)
            e0l = c.collect(run, label, rnd, 'main', fs, reps, 'c1{L}_e0_setup', choose=ch)
            if np.isfinite(c1l).any() and np.isfinite(c3l).any() and np.isfinite(e0l).any():
                lv[v] = {'delta_r2': ev.r2_diff(c1l, c3l, sste, _fin(c1l)),
                         'e0_pair_acc_A_minus_critic3': ev.pair_diff(e0l, c3s, _fin(e0l))}
        # style-shuffle ablation (descriptive)
        sh = {}
        for sd in c.cfg.eval.shuffle_seeds:
            cs = c.collect(run, label, rnd, 'main', fs, reps, f'c1shuf{sd}_full')
            if np.isfinite(cs).any():
                sh[str(sd)] = ev.r2_diff(c1, cs, sste, te & _fin(cs))
        r0['style_shuffle_r2_real_minus_shuffled'] = sh
        if sh:
            r0['style_shuffle_mean_point'] = float(np.mean([_pt(x) for x in sh.values() if _pt(x) is not None]))
        c2 = c.collect(run, label, rnd, 'main', fs, reps, 'c2_full')
        if np.isfinite(c2).any():
            m2 = _fin(c2)
            r0['critic2'] = {'mae_c2': ev.mae(c2, m2), 'mae_nuisE': ev.mae(nue, m2), 'mae_c2_minus_nuisE': ev.mae_diff(c2, nue, m2),
                             'round_T_rows': {'mae_c2_minus_nuisE': ev.mae_diff(c2, nue, m2 & d.round_T)}}
        c1res[fs] = r0
        ladder[fs] = lv
    res['critic1'] = c1res
    lad = {'rung0': critic1_bars(c1res)}
    for v in ('selected', 'L3'):
        lad[f'rung2_{v}'] = critic1_bars({fs: ladder.get(fs, {}).get(v) for fs in ('F_cell', 'F_person')
                                          if ladder.get(fs, {}).get(v)})
    lad['rung1'] = 'not run (rows S; C3 deviation)'
    lad['level_choice_counts'] = {lv: int(sum(v == lv for v in chosen.values())) for lv in LEVELS}
    lad['delivered'] = next((r for r in ('rung0', 'rung2_selected', 'rung2_L3') if lad[r].get('passes')), 'implementation_fault'
                            if lad['rung2_L3'].get('evaluated') else 'pending')
    res['b23_ladder'] = lad
    # placebo (C3-R17)
    pl = c.collect(run, label, rnd, 'placebo', 'F_person', (0, ), 'c3_full')
    if np.isfinite(pl).any():
        pls = c.collect(run, label, rnd, 'placebo', 'F_person', (0, ), 'c3_setup')
        pln = c.collect(run, label, rnd, 'placebo', 'F_person', (0, ), 'nuis_full')
        sst = c.sst('F_person', (0, ), rnd)
        m = _fin(pl)
        pa, r2 = ev.pair_acc(pls, m), ev.r2_gain(pl, pln, sst, m)
        ok_pa = rnd != 'E' or (pa['ci'][0] is not None and pa['ci'][0] <= .5 <= pa['ci'][1])
        ok_r2 = r2['ci'][0] is not None and r2['ci'][0] <= 0.
        res['placebo'] = {'pair_acc': pa, 'r2_gain': r2, 'bar_pair_acc_ok': bool(ok_pa), 'bar_r2_ok': bool(ok_r2),
                          'passes': bool(ok_pa and ok_r2), 'rule': BARS_C3['placebo']['rule']}
    # paired vs T0 and R10.2 eligibility
    if t0 is not None and label != 'T0':
        cmp_ = {}
        for fs in ('F_cell', 'F_person', 'F_hash'):
            reps = FS_REPS[fs]
            a = c.collect(run, label, rnd, 'main', fs, reps, 'c3_full')
            b = c.collect(t0, 'T0', rnd, 'main', fs, reps, 'c3_full')
            if not (np.isfinite(a).any() and np.isfinite(b).any()):
                continue
            m = _fin(a) & _fin(b)
            sst = c.sst(fs, reps, rnd)
            cmp_[fs] = {'r2_diff_vs_T0': c.ev.r2_diff(a, b, sst, m)}
            if fs != 'F_hash':
                cmp_[fs]['pair_diff_vs_T0'] = c.ev.pair_diff(c.collect(run, label, rnd, 'main', fs, reps, 'c3_setup'),
                                                             c.collect(t0, 'T0', rnd, 'main', fs, reps, 'c3_setup'), m)
        res['vs_T0_descriptive'] = cmp_
    return res


def eligibility(c: Ctx, cand: tuple, t0: tuple) -> dict:
    """R10.2: candidate (run, label, round, rung) vs T0 (run, round, rung): e = 0 pair accuracy on round-E pairs,
    F_person r1-r2; eligible iff paired CI low > -0.02."""
    def e0(run, label, rnd, rung):
        if rung == 'rung0':
            return c.collect(run, label, rnd, 'main', 'F_person', (1, 2), 'c1_e0_setup')
        if rung == 'rung2_L3':
            return c.collect(run, label, rnd, 'main', 'F_person', (1, 2), 'c1L3_e0_setup')
        ch, _ = level_choice(c, run, label, rnd)
        return c.collect(run, label, rnd, 'main', 'F_person', (1, 2), 'c1{L}_e0_setup', choose=ch)
    a, b = e0(*cand), e0(t0[0], 'T0', t0[1], t0[2])
    m = _fin(a) & _fin(b)
    if not m.any():
        return {'evaluated': False}
    diff = c.ev.pair_diff(a, b, m)
    lo = diff['ci'][0]
    return {'evaluated': True, 'pair_acc_e0': c.ev.pair_acc(a, m), 'pair_acc_e0_T0': c.ev.pair_acc(b, m), 'diff': diff,
            'eligible': bool(lo is not None and lo > BARS_C3['selection']['noninferiority_margin']),
            'rule': 'C3-R10.2 (F_person r1-r2, round-E pairs, e = 0)'}


# ---------------------------------------------------------------------------------------------------
# T0 extras: bootstrap twins (C3-T1.5), query g (C3-R16)
# ---------------------------------------------------------------------------------------------------
def _J(fits, d, rows, P=None, g=None):
    import torch
    from rlsetup.critic.train import _t, context
    out = []
    for f in fits:
        z, gg = context(d, rows, f.scaler)
        if g is not None:
            gg = np.broadcast_to(g, gg.shape)
        with torch.no_grad():
            out.append(f.model(_t(d.p[rows] if P is None else P), _t(z), _t(gg)).double().numpy())
    return np.stack(out)


def boot_vs_td3(c: Ctx, run) -> dict:
    import torch
    d, ev = c.d, c.ev
    res = {}
    for v in ('main', 'boot'):
        a = c.collect(run, 'T0', 'E', v, 'F_person', (0, ), 'c3_full')
        if not np.isfinite(a).any():
            return {'evaluated': False}
    m = _fin(c.collect(run, 'T0', 'E', 'boot', 'F_person', (0, ), 'c3_full'))
    sst = c.sst('F_person', (0, ), 'E')
    nu = c.collect(run, 'T0', 'E', 'main', 'F_person', (0, ), 'nuis_full')
    for v in ('main', 'boot'):
        full = c.collect(run, 'T0', 'E', v, 'F_person', (0, ), 'c3_full')
        setup = c.collect(run, 'T0', 'E', v, 'F_person', (0, ), 'c3_setup')
        res[v] = {'pair_acc': ev.pair_acc(setup, m), 'r2_gain': ev.r2_gain(full, nu, sst, m)}
        dis_tr, dis_box = [], []
        for k in range(5):
            p = Path(run) / 'jobs' / f'T0_E_{v}_F_person_r0_f{k}.pt'
            if not p.exists():
                continue
            fits = torch.load(p, weights_only=False)
            tr, _ = c.rows('F_person', 0, k, 'E')
            rng = np.random.default_rng(k)
            sub = rng.choice(tr, min(2000, len(tr)), replace=False)
            dis_tr.append(float(np.mean(np.abs(np.diff(_J(fits, d, sub), axis=0)))))
            low, high = fits[0].support
            dis_box.append(float(np.mean(np.abs(np.diff(_J(fits, d, sub, P=rng.uniform(low, high, (len(sub), 15))), axis=0)))))
        res[v]['twin_abs_diff_train'] = float(np.mean(dis_tr)) if dis_tr else None
        res[v]['twin_abs_diff_box'] = float(np.mean(dis_box)) if dis_box else None
    res['diff_pair_acc_td3_minus_boot'] = ev.pair_diff(c.collect(run, 'T0', 'E', 'main', 'F_person', (0, ), 'c3_setup'),
                                                       c.collect(run, 'T0', 'E', 'boot', 'F_person', (0, ), 'c3_setup'), m)
    res['note'] = ('C3-T1.5: init-only twins are expected to disagree less than bootstrap twins; the guard pulls both '
                   'to the same +1 % off support, so q_min ~ Q1 and off-support pessimism comes from the guard. The '
                   'q_min-ascent referee gain is in the TD3 test report.')
    return res


def r11_grouping(c: Ctx, run) -> dict:
    """C3-R11 (report once): centred vs the C2 uncentred PCA grouping, round E, F_person r0, 1 twin each."""
    u = c.collect(run, 'T0', 'E', 'uncentred', 'F_person', (0, ), 'c3u_setup')
    if not np.isfinite(u).any():
        return {'evaluated': False}
    cc = c.collect(run, 'T0', 'E', 'uncentred', 'F_person', (0, ), 'c3c_setup')
    uf = c.collect(run, 'T0', 'E', 'uncentred', 'F_person', (0, ), 'c3u_full')
    cf = c.collect(run, 'T0', 'E', 'uncentred', 'F_person', (0, ), 'c3c_full')
    m = _fin(u) & _fin(cc)
    sst = c.sst('F_person', (0, ), 'E')
    infos = [c.info(run, 'T0', 'E', 'uncentred', 'F_person', 0, k) for k in range(5)]
    infos = [i for i in infos if i]
    return {'pair_acc_centred': c.ev.pair_acc(cc, m), 'pair_acc_uncentred': c.ev.pair_acc(u, m),
            'pair_diff_centred_minus_uncentred': c.ev.pair_diff(cc, u, m),
            'r2_diff_centred_minus_uncentred': c.ev.r2_diff(cf, uf, sst, m),
            'ari_per_fold': [i['ari_centred_vs_uncentred'] for i in infos],
            'groups_centred': [i['groups'] for i in infos], 'groups_uncentred': [i['groups_uncentred'] for i in infos]}


def query_g(c: Ctx, run, label, rnd='E') -> dict:
    """C3-R16: Spearman of J over 2,000 support-box setups between single-game g's and uniform g, Barcelona and pooled
    (critic 3 twin mean, setup part without the Barcelona head; F_person r0 folds averaged)."""
    import torch
    from rlsetup.critic.metrics import spearman
    d = c.d
    G = len(d.games)
    gs = {g: np.eye(G)[i] for i, g in enumerate(d.games)} | {'uniform': np.full(G, 1. / G)}
    acc = {}
    for k in range(5):
        p = Path(run) / 'jobs' / f'{label}_{rnd}_main_F_person_r0_f{k}.pt'
        if not p.exists():
            continue
        fits = torch.load(p, weights_only=False)
        rng = np.random.default_rng(1000 + k)
        low, high = fits[0].support
        P = rng.uniform(low, high, (2000, 15))
        bcn = np.flatnonzero(d.track_key == BARCELONA_TARGET)
        tracks = {'barcelona': bcn[:1]} | {f't{t}': np.flatnonzero(d.track == t)[:1] for t in np.unique(d.track)}
        for tname, row in tracks.items():
            if not len(row):
                continue
            rows = np.repeat(row, len(P))
            J = {g: _J(fits, d, rows, P=P, g=v).mean(0) for g, v in gs.items()}
            names = list(gs)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    acc.setdefault((tname == 'barcelona', f'{a}~{b}'), []).append(spearman(J[a], J[b]))
    out = {'barcelona': {}, 'pooled_over_tracks': {}}
    for (is_b, pair), v in acc.items():
        out['barcelona' if is_b else 'pooled_over_tracks'][pair] = float(np.mean(v))
    out['note'] = 'C3-R16: report only; delivered query g = uniform (spec 0d.1).'
    return out


# ---------------------------------------------------------------------------------------------------
# T3
# ---------------------------------------------------------------------------------------------------
def _seg_rows(c, run, rnd, variant, fs, reps):
    """Concatenated per-row segment arrays (with person) over folds and repeats."""
    parts = []
    for r in reps:
        for k in range(5):
            z = c.job(run, 'T3', rnd, variant, fs, r, k)
            if z is not None and 'seg_rows' in z.files:
                parts.append({x: z[x] for x in ('seg_rows', 'seg_time', 'seg_resp', 'seg_y', 'seg_r', 'seg_mu')})
    if not parts:
        return None
    return {x: np.concatenate([p[x] for p in parts]) for x in parts[0]}


def response_accuracy(c: Ctx, S: dict) -> dict:
    """Per family: MAE of the model and of the segment prior (mu_s for time, 0 for the standardised responses) and
    R2 = 1 - SSE_model / SSE_prior, as per-row sums over segments, person-cluster bootstrap."""
    names = ['segment_time'] + [f'resp_{n}' for n in ('mean_speed', 'min_speed', 'max_speed', 'mean_throttle',
                                                       'mean_brake', 'mean_abs_steer')]
    persons = c.d.person[S['seg_rows']]
    out = {}
    for j, name in enumerate(names):
        if j == 0:
            y, pm, pp = S['seg_y'], S['seg_time'], S['seg_mu']
        else:
            y, pm = S['seg_r'][..., j - 1], S['seg_resp'][..., j - 1]
            pp = np.zeros_like(y)
        ok = np.isfinite(y) & np.isfinite(pm)
        cnt = ok.sum(1).astype(float)
        keep = cnt > 0
        am = np.where(ok, np.abs(y - pm), 0.).sum(1)
        ap = np.where(ok, np.abs(y - pp), 0.).sum(1)
        sm = np.where(ok, (y - pm) ** 2, 0.).sum(1)
        sp = np.where(ok, (y - pp) ** 2, 0.).sum(1)
        out[name] = {'mae_model': c.ev.ratio(am[keep], cnt[keep], persons[keep]),
                     'mae_prior': c.ev.ratio(ap[keep], cnt[keep], persons[keep]),
                     'r2_vs_prior': c.ev.ratio((sp - sm)[keep], sp[keep], persons[keep]),
                     'n_rows': int(keep.sum()), 'n_entries': int(cnt.sum())}
    return out


def eval_t3(c: Ctx, run, t0=None) -> dict:
    d, ev = c.d, c.ev
    res = {'selected_size': json.loads((Path(run) / 'selected_size.json').read_text())
           if (Path(run) / 'selected_size.json').exists() else None}
    for rnd in ('E', 'T'):
        R = {}
        for fs, reps in FS_REPS.items():
            t3 = c.collect(run, 'T3', rnd, 'main', fs, reps, 't3_full')
            if not np.isfinite(t3).any():
                continue
            t3s = c.collect(run, 'T3', rnd, 'main', fs, reps, 't3_setup')
            nu = c.collect(run, 'T3', rnd, 'main', fs, reps, 'nuis_full')
            sst = c.sst(fs, reps, rnd)
            te = _fin(t3)
            b = {'style_off_all_rows': ev.block(t3, t3s, nu, sst, te, pairs=fs != 'F_hash'),
                 'style_off_mae_minus_nuis': ev.mae_diff(t3, nu, te)}
            if fs != 'F_hash':
                st = c.collect(run, 'T3', rnd, 'main', fs, reps, 't3s_full')
                nue = c.collect(run, 'T3', rnd, 'main', fs, reps, 'nuisE_full')
                crep = (1, 2) if fs == 'F_person' else (0, 1, 2)
                idx = [reps.index(r) for r in crep]
                mT = _fin(st[idx]) & d.round_T
                crit2 = {'rows': 'round-T held-out telemetry rows', 'repeats': list(crep),
                         'mae_t3_style_on': ev.mae(st[idx], mT), 'mae_nuisE': ev.mae(nue[idx], mT),
                         't3_style_on_minus_nuisE': ev.mae_diff(st[idx], nue[idx], mT),
                         't3_style_off_minus_nuisE': ev.mae_diff(t3[idx], nue[idx], mT & _fin(t3[idx]))}
                if t0 is not None:
                    c2 = c.collect(t0, 'T0', rnd, 'main', fs, reps, 'c2_full')[idx]
                    m2 = mT & _fin(c2)
                    crit2['t3_style_on_minus_c2'] = ev.mae_diff(st[idx], c2, m2)
                    crit2['t3_style_off_minus_c2'] = ev.mae_diff(t3[idx], c2, m2 & _fin(t3[idx]))
                    crit2['mae_c2'] = ev.mae(c2, m2)
                b['critic2_R10_5'] = crit2
                S = _seg_rows(c, run, rnd, 'main', fs, reps)
                if S is not None:
                    b['response_accuracy_style_off'] = response_accuracy(c, S)
            R[fs] = b
        # R10.5 decision for this round (style-on T3, pre-registered here as the critic-2 candidate)
        dec = {}
        for fs in ('F_person', 'F_cell'):
            cr = R.get(fs, {}).get('critic2_R10_5', {})
            a, b = cr.get('t3_style_on_minus_c2'), cr.get('t3_style_on_minus_nuisE')
            dec[fs] = bool(a and b and a['ci'][1] is not None and a['ci'][1] < 0 and b['ci'][1] is not None and b['ci'][1] < 0)
        R['R10_5_replaces_critic2'] = {'per_fold_set': dec, 'passes': bool(dec and all(dec.values())),
                                       'candidate': 'style-on T3 (same inputs as C2 critic 2); style-off reported'}
        # ablations, F_person r0
        abl = {}
        base = c.collect(run, 'T3', rnd, 'main', 'F_person', (0, 1, 2), 't3_full')[:1]
        nu0 = c.collect(run, 'T3', rnd, 'main', 'F_person', (0, 1, 2), 'nuis_full')[:1]
        sst0 = c.sst('F_person', (0, ), rnd)
        for v in ('auxoff', 'trackonly', 'placebo'):
            a = c.collect(run, 'T3', rnd, v, 'F_person', (0, ), 't3_full')
            if not np.isfinite(a).any():
                continue
            m = _fin(a) & _fin(base)
            s = c.collect(run, 'T3', rnd, v, 'F_person', (0, ), 't3_setup')
            abl[v] = {'mae': ev.mae(a, m), 'r2_gain': ev.r2_gain(a, nu0, sst0, m), 'pair_acc': ev.pair_acc(s, m),
                      'main_minus_variant_mae_all_rows': ev.mae_diff(base, a, m),
                      'main_minus_variant_mae_round_T_rows': ev.mae_diff(base, a, m & d.round_T)}
            Sv = _seg_rows(c, run, rnd, v, 'F_person', (0, ))
            if Sv is not None:
                abl[v]['response_accuracy'] = response_accuracy(c, Sv)
        if 'auxoff' in abl:
            dlt = abl['auxoff']['main_minus_variant_mae_round_T_rows']
            abl['R8_7_switch_to_auxoff'] = bool(dlt['ci'][0] is not None and dlt['ci'][0] > 0)
            abl['R8_7_run_cosine_variant'] = bool(_pt(dlt) is not None and _pt(dlt) > 0)
            abl['R8_7_rows'] = 'round-T held-out telemetry rows (the critic-2 rows); all rows reported'
        if 'placebo' in abl:
            pa, r2 = abl['placebo']['pair_acc'], abl['placebo']['r2_gain']
            ok_pa = rnd != 'E' or (pa['ci'][0] is not None and pa['ci'][0] <= .5 <= pa['ci'][1])
            abl['placebo_bars'] = {'pair_acc_ok': bool(ok_pa), 'r2_ok': bool(r2['ci'][0] is not None and r2['ci'][0] <= 0.)}
        abl['segment_prior'] = 'lap: nuisance-only (critic3 blocks); segments: mu_s / 0 (response_accuracy mae_prior)'
        abl['setup_only'] = 'C2 critic 2 (T0 run, critic2_R10_5 mae_c2)'
        R['ablations_F_person_r0'] = abl
        res[rnd] = R
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=None, help='T0 / T1 / T2 / REF run directory')
    ap.add_argument('--t3', default=None, help='T3 run directory')
    ap.add_argument('--t0', default=None, help='T0 run directory (paired comparisons, critic 2)')
    ap.add_argument('--no-extras', action='store_true', help='skip the T0 bootstrap / query-g extras')
    args = ap.parse_args(argv)
    run = Path(args.run or args.t3)
    c = Ctx(run)
    if args.t0:
        t0cfg = json.loads((Path(args.t0) / 'config.json').read_text())
        assert t0cfg['folds_sha256'] == c.fsha, 'T0 and this run use different folds'
    out = {'run': run.name, 'data_dir': c.cfg_run['data_dir'], 'folds_sha256': c.fsha, 'created_utc': runs.utc_now(),
           'confirmatory': 'R10.2 eligibility, R10.5 critic 2, the bars; everything else descriptive (R10.6)'}
    if args.t3:
        out['T3'] = eval_t3(c, run, args.t0)
    else:
        trial = c.cfg_run['trial']
        labels = sorted(c.cfg_run['spec']) if trial == 'REF' else [trial]
        rounds = c.cfg_run.get('rounds', ['E', 'T'])
        t0_rung = 'rung0'
        if args.t0 and (Path(args.t0) / 'metrics.json').exists():   # T0's delivered rung (round E) is the reference
            dl = json.loads((Path(args.t0) / 'metrics.json').read_text()).get('T0|E', {}).get('b23_ladder', {}).get('delivered')
            t0_rung = dl if dl in ('rung0', 'rung2_selected', 'rung2_L3') else 'rung0'
        for label in labels:
            for rnd in rounds:
                r = eval_trial(c, run, label, rnd, args.t0)
                if label == 'T0' and rnd == 'E':
                    dl = r['b23_ladder']['delivered']
                    t0_rung = dl if dl in ('rung0', 'rung2_selected', 'rung2_L3') else 'rung0'
                if args.t0 or label == 'T0':
                    t0run = args.t0 or run
                    r['eligibility_R10_2'] = {rung: eligibility(c, (run, label, rnd, rung), (t0run, 'E', t0_rung))
                                              for rung in ('rung0', 'rung2_selected', 'rung2_L3')}
                    r['eligibility_reference'] = f'T0 round E, {t0_rung}'
                out[f'{label}|{rnd}'] = r
        if trial == 'T0' and not args.no_extras:
            out['bootstrap_vs_td3_twins'] = boot_vs_td3(c, run)
            out['query_g_R16'] = query_g(c, run, 'T0')
            out['grouping_R11'] = r11_grouping(c, run)
    out['missing_jobs'] = sorted(set(c.missing))
    out['complete'] = not c.missing
    runs.write_json(run / 'metrics.json', out)
    print(f"{run / 'metrics.json'} written; missing jobs: {len(set(c.missing))}")
    return out


if __name__ == '__main__':
    main()
