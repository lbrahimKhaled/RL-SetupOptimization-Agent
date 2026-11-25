#!/usr/bin/env python
"""C3 trials: training jobs per (trial, round, fold set, repeat, fold), resumable, on a pool of worker processes.

One data build (scripts/critic_c3_data.py) = round E; round T = its rows with an accepted telemetry lap (C3-R2):
round-T fits train on the round-T rows outside fold k and predict every round-E row of fold k (round E pairs and the
common telemetry test rows are both scored from these predictions; C3-R1). Folds: C2 B6 keyed to the build's data
hash, round T by restriction (asserted). Twins: TD3 twins (C3-T1; init seed per twin, one data seed).

Per fold job ('main'): critic 3 twins (trial spec; groups = PCA k = 4 varimax on p centred per game, in fold, C3-R11);
the Barcelona head per twin on the 0b.2 target layout when the fold has >= `--bcn-min-rows` target training rows;
nuisance-only on rows A; on exact rows with style (F_cell, F_person): the c3_exact comparator, nuisance-only with
style, critic 1 (B9 rung 0) and the B23 rung-2 levels L1-L3, the style-shuffle ablation (5 seeds within
(game, layout), rung-0 L2) and, for T0, critic 2 (C2 FullCritic twins, B10). 'placebo' (C3-R17, F_person r0): critic 3
trained on p permuted within (game, layout) across training rows, scored at the real p. 'boot' (C3-T1.5, T0 round E
F_person r0): the C2 bootstrap twins for the comparison. Each job writes jobs/<id>.npz (out-of-fold predictions on
every round-E row of fold k), jobs/<id>.json (infos, seconds, params hash) and jobs/<id>.pt (critic-3 twins).
bars.json (C3 bars, read-only) and config.json are written before any job runs.

T1 / T2 run at the capacity line's selected size per round (`--sweep DIR`: its sweep_report.json, C3-R7), the full
suite, no critic 2 (C2 critic 2 is T0's) and no bootstrap twins. 'REF' runs the TD3 reference points (`--ref`, default
all four, C3-T4): round E, F_person r1-r2 only (eligibility, C3-T4.3), main jobs without shuffles; critic 1 rung 0 and
B23 levels as every trial (C3-T4.1).

Usage: .venv/bin/python scripts/critic_c3.py --trial T0 --rounds E T [--workers 4] [--smoke] [--resume DIR]
       .venv/bin/python scripts/critic_c3.py --trial T1 --sweep runs/critic_c3/sweep_<stamp> [--workers 2]
       .venv/bin/python scripts/critic_c3.py --trial REF [--ref td3_code_relu ...] [--workers 2]
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import re
import os
import stat
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c3_config import BARCELONA_TARGET, BARS_C3, C3_TRIALS, TD3_POINTS  # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                          # noqa: E402

T3_FILES = ('rlsetup/critic/c3_segment.py', )                # T3 only (scripts/critic_c3_t3.py); not a T0-T2 input
CODE_FILES = sorted(str(p.relative_to(REPO_ROOT)) for p in [*(REPO_ROOT / 'rlsetup/critic').rglob('*.py'),
                                                             *(REPO_ROOT / 'rlsetup/style').glob('*.py')]
                    if str(p.relative_to(REPO_ROOT)) not in T3_FILES) + ['scripts/critic_c3.py']
_G = {}             # per-process globals (data, folds, config)


def code_digest() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode())
        h.update((REPO_ROOT / f).read_bytes())
    return h.hexdigest()


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.int64)).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------
# worker side
# ---------------------------------------------------------------------------------------------------
def _init_worker(data_dir: str, folds_path: str, smoke: bool):
    import torch
    from rlsetup.critic.c2_config import C2bConfig, FineTuneConfig, PretrainConfig
    from rlsetup.critic.c3_train import set_barcelona
    from rlsetup.critic.c3data import load_c3data
    from rlsetup.critic.folds import load_folds
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    set_barcelona(BARCELONA_TARGET)
    d = load_c3data(data_dir)
    folds, _ = load_folds(folds_path, d.data_hash, d.rows_sha256, d.build_sha256)
    cfg = C2bConfig()
    if smoke:
        from dataclasses import replace
        cfg = replace(cfg, pretrain=replace(cfg.pretrain, max_epochs=cfg.pretrain.smoke_epochs, patience=cfg.pretrain.smoke_patience),
                      finetune=replace(cfg.finetune, max_steps=cfg.finetune.smoke_steps))
    _G.update(d=d, folds=folds, cfg=cfg, smoke=smoke)


def centred_groups(d, rows, k: int = 4):
    """C3-R11: PCA (k, varimax, dedup by (layout, setup hash)) on p centred per game over the training rows."""
    from rlsetup.critic.groups import pca_groups
    p = d.p[rows].copy()
    for g in np.unique(d.game[rows]):
        m = d.game[rows] == g
        p[m] -= p[m].mean(0)
    return pca_groups(p, [f'{t}|{h}' for t, h in zip(d.track[rows], d.setup_hash[rows])], k)


def uncentred_groups(d, rows, k: int = 4):
    """The C2 grouping (PCA on raw p, same dedup) for the C3-R11 comparison."""
    from rlsetup.critic.groups import pca_groups
    return pca_groups(d.p[rows], [f'{t}|{h}' for t, h in zip(d.track[rows], d.setup_hash[rows])], k)


def ari(groups_a, groups_b, n: int = 15) -> float:
    """Adjusted Rand index of two partitions of the n knobs."""
    la, lb = np.empty(n, int), np.empty(n, int)
    for i, g in enumerate(groups_a):
        la[list(g)] = i
    for i, g in enumerate(groups_b):
        lb[list(g)] = i
    ct = np.zeros((la.max() + 1, lb.max() + 1))
    np.add.at(ct, (la, lb), 1)
    c2 = lambda x: x * (x - 1) / 2
    sij, sa, sb, tot = c2(ct).sum(), c2(ct.sum(1)).sum(), c2(ct.sum(0)).sum(), c2(n)
    exp = sa * sb / tot
    den = (sa + sb) / 2 - exp
    return float((sij - exp) / den) if den else 1.


def _scatter(store, key, rows, values):
    store[f'{key}'] = np.asarray(values, float)
    store[f'{key}__rows'] = np.asarray(rows, int)


def level_comparators(out, d, etr, ete, fits, cfg):
    """B23 rung 2 matched comparator per level (C2 `_c3E_level`): critic 3 + the exact-row nuisance at the level's
    alpha of m(s~), closed form, per twin; stored as c3E{L}_full / c3E{L}_setup on the exact test rows."""
    from dataclasses import replace
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_train import predict_twins
    for lv in cfg.ladder.levels:
        cl = replace(cfg, nuisance=replace(cfg.nuisance, alpha_style=float(lv[3])))
        pc = predict_twins([T.finetune(d, etr, x, 'c3_exact', cl) for x in fits], d, ete)
        _scatter(out, f'c3E{lv[0]}_full', ete, pc['full'])
        _scatter(out, f'c3E{lv[0]}_setup', ete, pc['setup'])


def fill_job(job: dict) -> dict:
    """Post-hoc additions to a finished main job from its saved critic-3 twins (runs launched before the code had
    them): the matched level comparators. Adds keys to jobs/<id>.npz; records 'filled' in the job json."""
    import torch
    d, folds, cfg = _G['d'], _G['folds'], _G['cfg']
    t0 = time.time()
    rnd, fs, r, k = (job[x] for x in ('round', 'fs', 'r', 'k'))
    f = folds[fs][r]
    universe = np.ones(d.n, bool) if rnd == 'E' else d.round_T
    tr, te = np.flatnonzero(universe & (f != k)), np.flatnonzero(f == k)
    ex = d.exact & d.has_style
    etr, ete = tr[ex[tr]], te[ex[te]]
    z = dict(np.load(job['npz']))
    added, check = [], {}
    if len(etr) >= 20 and len(ete):
        from rlsetup.critic import train as T
        from rlsetup.critic.c3_train import finetune_twins, predict_twins
        fits = torch.load(job['pt'], weights_only=False)
        if 'c3EL1_full' not in z:
            level_comparators(z, d, etr, ete, fits, cfg)
            added.append('c3E{L}_full/_setup')
        if 'c1L1_e0_setup' not in z:                 # refit the levels (same seeds, deterministic) for e = 0 on A
            ft_seed = T.seed_of('c1', job.get('label', job['trial']), rnd, fs, r, k, 'data')
            for lv in cfg.ladder.levels:
                cl = finetune_twins(d, etr, fits, cfg, ft_seed, smoke=_G['smoke'], level=lv)
                _scatter(z, f'c1{lv[0]}_e0_setup', te, predict_twins(cl, d, te, e_zero=True, nuisance=False)['setup'])
                check[lv[0]] = float(np.max(np.abs(predict_twins(cl, d, ete)['full'] - z[f'c1{lv[0]}_full'])))
            added.append('c1{L}_e0_setup')
    if added:
        np.savez_compressed(job['npz'], **z)
        doc = json.loads(Path(job['json']).read_text())
        if isinstance(doc.get('filled'), dict):
            doc['filled'] = [doc['filled']]
        doc.setdefault('filled', []).append({'keys': added, 'refit_max_abs_diff_c1L_full': check, 'utc': runs.utc_now(),
                                             'code_sha256': code_digest()})
        runs.write_json(job['json'], doc)
    return {'id': job['id'], 'seconds': time.time() - t0}


def run_job(job: dict) -> dict:
    """One fold job; returns its info dict (predictions written by the caller-side path in job['out'])."""
    import torch
    from rlsetup.critic import ridge
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_train import finetune_twins, predict_twins, pretrain_twins
    from rlsetup.critic.metrics import strata_shuffle
    d, folds, cfg, smoke = _G['d'], _G['folds'], _G['cfg'], _G['smoke']
    t0 = time.time()
    trial, rnd, fs, r, k, variant = (job[x] for x in ('trial', 'round', 'fs', 'r', 'k', 'variant'))
    spec = C3_TRIALS[trial] if 'spec' not in job else job['spec']
    trial = job.get('label', trial)                  # REF points: the point name keys the seeds
    f = folds[fs][r]
    universe = np.ones(d.n, bool) if rnd == 'E' else d.round_T
    tr, te = np.flatnonzero(universe & (f != k)), np.flatnonzero(f == k)
    data_seed = T.seed_of('c3', trial, rnd, fs, r, k, 'data')
    init_seeds = (T.seed_of('c3', trial, rnd, fs, r, k, 'init', 0), T.seed_of('c3', trial, rnd, fs, r, k, 'init', 1))
    grp = centred_groups(d, tr, cfg.eval.group_k) if spec['c3'].get('grouped', True) else None
    out, info = {}, {'job': {x: job[x] for x in ('trial', 'round', 'fs', 'r', 'k', 'variant')}, 'n_train': int(len(tr)),
                     'n_test': int(len(te)), 'groups': None if grp is None else [list(g) for g in grp]}
    wd = spec['c3'].get('wd_grid')
    strata = np.array([f'{g}|{t}' for g, t in zip(d.game, d.track)], object)
    if variant == 'uncentred':                       # C3-R11: C2 grouping vs centred, round E, F_person r0, 1 twin
        gu = uncentred_groups(d, tr, cfg.eval.group_k)
        fits = pretrain_twins(d, tr, spec['c3'], gu, cfg, data_seed, init_seeds[:1], smoke=smoke, wd_grid=wd)
        pr = predict_twins(fits, d, te)
        _scatter(out, 'c3u_full', te, pr['full'])
        _scatter(out, 'c3u_setup', te, pr['setup'])
        fc = pretrain_twins(d, tr, spec['c3'], grp, cfg, data_seed, init_seeds[:1], smoke=smoke, wd_grid=wd)
        pc = predict_twins(fc, d, te)
        _scatter(out, 'c3c_full', te, pc['full'])
        _scatter(out, 'c3c_setup', te, pc['setup'])
        info.update(groups_uncentred=[list(g) for g in gu], ari_centred_vs_uncentred=ari(grp, gu),
                    c3=[x.info for x in fits + fc])
    elif variant == 'placebo':
        P = strata_shuffle(d.p, strata, tr, T.seed_of('placebo', trial, rnd, k))
        fits = pretrain_twins(d, tr, spec['c3'], grp, cfg, data_seed, init_seeds, smoke=smoke, wd_grid=wd, p_train=P)
        pr = predict_twins(fits, d, te)
        _scatter(out, 'c3_full', te, pr['full'])
        _scatter(out, 'c3_setup', te, pr['setup'])
        info['c3'] = [x.info for x in fits]
        nu = ridge.nuisance_only(d, tr, te, cfg)
        _scatter(out, 'nuis_full', te, nu['full'])
    elif variant == 'boot':
        fits = []
        for twin in (0, 1):
            seed = T.seed_of('c3', trial, rnd, fs, r, k, 'boot', twin)
            w = T.boot_weights(d.setup_hash[tr], T.seed_of('boot_hash', trial, rnd, fs, r, k, twin))
            fits.append(T.pretrain(d, tr, 'critic3', grp, cfg, seed=seed, weights=w, smoke=smoke, salt=f'boot{r}{k}'))
        pr = predict_twins(fits, d, te)
        _scatter(out, 'c3_full', te, pr['full'])
        _scatter(out, 'c3_setup', te, pr['setup'])
        _scatter(out, 'c3_setup_k', te, pr['setup_k'].T)
        info['c3'] = [x.info for x in fits]
        torch.save(fits, job['pt'])
    else:
        fits = pretrain_twins(d, tr, spec['c3'], grp, cfg, data_seed, init_seeds, smoke=smoke, wd_grid=wd)
        nb = int((d.track_key[tr] == BARCELONA_TARGET).sum())
        info['bcn_train_rows'] = nb
        if nb >= job.get('bcn_min_rows', 20):
            for i, ft in enumerate(fits):
                head, hinfo = T.fit_bcn_head(d, tr, ft, cfg.bcn, seed=init_seeds[i], smoke=smoke, salt=f'{data_seed}')
                ft.bcn = head
                ft.info['bcn'] = hinfo
        pr = predict_twins(fits, d, te)
        _scatter(out, 'c3_full', te, pr['full'])
        _scatter(out, 'c3_setup', te, pr['setup'])
        _scatter(out, 'c3_setup_k', te, pr['setup_k'].T)
        pr0 = predict_twins(fits, d, te, with_bcn=False)
        _scatter(out, 'c3_setup_nobcn', te, pr0['setup'])
        info['c3'] = [x.info for x in fits]
        nu = ridge.nuisance_only(d, tr, te, cfg)
        _scatter(out, 'nuis_full', te, nu['full'])
        torch.save(fits, job['pt'])
        if fs != 'F_hash':
            ex = d.exact & d.has_style
            etr, ete = tr[ex[tr]], te[ex[te]]
            if len(etr) >= 20 and len(ete):
                nue = ridge.nuisance_only(d, etr, ete, cfg, style=True)
                _scatter(out, 'nuisE_full', ete, nue['full'])
                cmp_ = [T.finetune(d, etr, x, 'c3_exact', cfg, smoke=smoke) for x in fits]
                pc = predict_twins(cmp_, d, ete)
                _scatter(out, 'c3E_full', ete, pc['full'])
                _scatter(out, 'c3E_setup', ete, pc['setup'])
                ft_seed = T.seed_of('c1', trial, rnd, fs, r, k, 'data')
                c1 = finetune_twins(d, etr, fits, cfg, ft_seed, smoke=smoke)
                p1 = predict_twins(c1, d, ete)
                _scatter(out, 'c1_full', ete, p1['full'])
                _scatter(out, 'c1_setup', ete, p1['setup'])
                p1z = predict_twins(c1, d, te, e_zero=True, nuisance=False)
                _scatter(out, 'c1_e0_setup', te, p1z['setup'])
                info['c1'] = [x.info for x in c1]
                lam = c1[0].info['l2']
                for lv in cfg.ladder.levels:
                    cl = finetune_twins(d, etr, fits, cfg, ft_seed, smoke=smoke, level=lv)
                    pl = predict_twins(cl, d, ete)
                    _scatter(out, f'c1{lv[0]}_full', ete, pl['full'])
                    _scatter(out, f'c1{lv[0]}_setup', ete, pl['setup'])
                    pz = predict_twins(cl, d, te, e_zero=True, nuisance=False)
                    _scatter(out, f'c1{lv[0]}_e0_setup', te, pz['setup'])
                    info[f'c1{lv[0]}'] = [x.info for x in cl]
                level_comparators(out, d, etr, ete, fits, cfg)
                if job.get('shuffles', True):
                    s_all = None
                    for sd in cfg.eval.shuffle_seeds:
                        from rlsetup.critic.style_transform import TrackStyleTransform
                        if s_all is None:
                            tf = TrackStyleTransform(min_track_cells=5).fit(d.style_raw, d.track_key, etr)
                            s_all = tf.transform(d.style_raw[etr], d.track_key[etr])[0]
                        s_sh = strata_shuffle(s_all, strata[etr], np.arange(len(etr)), T.seed_of('shuffle', trial, rnd, fs, r, k, sd))
                        cs = finetune_twins(d, etr, fits, cfg, ft_seed, smoke=smoke, l2=lam, s_head=s_sh)
                        ps = predict_twins(cs, d, ete)
                        _scatter(out, f'c1shuf{sd}_full', ete, ps['full'])
                if spec.get('c2') is not None:
                    c2s = T.seed_of('c2', trial, rnd, fs, r, k)
                    c2i = (T.seed_of('c2', trial, rnd, fs, r, k, 'init', 0), T.seed_of('c2', trial, rnd, fs, r, k, 'init', 1))
                    pre = pretrain_twins(d, tr, spec['c2'], None, cfg, c2s, c2i, guard=False, smoke=smoke, kind='critic2_pre')
                    c2 = finetune_twins(d, etr, pre, cfg, c2s, guard=False, smoke=smoke, mode='critic2')
                    p2 = predict_twins(c2, d, ete)
                    _scatter(out, 'c2_full', ete, p2['full'])
                    info['c2'] = [x.info for x in c2]
                    info['c2_pre'] = [x.info for x in pre]
    np.savez_compressed(job['npz'], **out)
    info['seconds'] = time.time() - t0
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': info['seconds']}


# ---------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------
def _without_tie(doc: dict) -> dict:
    """The bars with the activation-tie default blanked: spec 0d.2 switched it (silu_ln -> relu) after the 22 Nov runs
    froze their bars.json; that one clause may differ on a resume (QA m1), nothing else may."""
    d = json.loads(json.dumps(doc))
    sel = d.get('bars', {}).get('selection', {})
    if isinstance(sel.get('rule'), str):
        sel['rule'] = re.sub(r'activation tie at equal size -> [a-z_]+', 'activation tie at equal size -> *', sel['rule'])
    return d


def write_bars(out: Path):
    p = out / 'bars.json'
    doc = {'source': 'docs/specs/C3_review.md (C3-R7, R8.7, R10, R17), C3_review_td3.md (C3-T4.5, T5.3)', 'bars': BARS_C3}
    text = runs.to_json(doc, indent=1)
    if p.exists():
        old, new = json.loads(p.read_text()), json.loads(text)
        if old != new:
            if _without_tie(old) != _without_tie(new):
                raise RuntimeError('bars.json in the run directory differs from the C3 bars')
            print(f'{p}: frozen bars keep the old activation-tie clause; spec 0d.2 (ReLU) supersedes it', flush=True)
        return
    p.write_text(text + '\n')
    os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def trial_specs(trial: str, rounds, args) -> dict:
    """{label: {round: spec}}: T0 from C3_TRIALS; T1 / T2 at the sweep line's selected size per round; REF points."""
    if trial == 'T0':
        return {'T0': {rnd: C3_TRIALS['T0'] for rnd in rounds}}
    if trial == 'REF':
        return {f'REF_{n}': {'E': {'c3': TD3_POINTS[n], 'c2': None, 'size': n}} for n in (args.ref or sorted(TD3_POINTS))}
    import critic_c3_sweep as S
    if not args.sweep:
        raise SystemExit(f'{trial} needs --sweep DIR (sweep_report.json with the line)')
    line = json.loads((Path(args.sweep) / 'sweep_report.json').read_text())['line']
    sizes = S.size_specs(trial)
    return {trial: {rnd: {'c3': sizes[line[f'{trial}|{rnd}']['selected']], 'c2': None,
                          'size': line[f'{trial}|{rnd}']['selected']} for rnd in rounds}}


def plan(trial: str, rounds, smoke: bool, args) -> list:
    if getattr(args, 'r11', False):
        return [dict(trial=trial, round='E', fs='F_person', r=0, k=k, variant='uncentred') for k in ([0] if smoke else range(5))]
    if trial in ('T1', 'T2', 'REF'):
        return plan_line(trial, rounds, smoke, args)
    jobs = []
    sets = [('F_person', 0)] if smoke else [(fs, r) for fs in ('F_cell', 'F_person') for r in range(3)] + [('F_hash', 0)]
    folds = [0] if smoke else range(5)
    for rnd in rounds:
        for fs, r in sets:
            for k in folds:
                jobs.append(dict(trial=trial, round=rnd, fs=fs, r=r, k=k, variant='main',
                                 shuffles=not args.no_shuffles, bcn_min_rows=args.bcn_min_rows))
        for k in folds:
            jobs.append(dict(trial=trial, round=rnd, fs='F_person', r=0, k=k, variant='placebo'))
        if trial == 'T0' and rnd == 'E' and not args.no_boot:
            for k in folds:
                jobs.append(dict(trial=trial, round=rnd, fs='F_person', r=0, k=k, variant='boot'))
    return jobs


def plan_line(trial: str, rounds, smoke: bool, args) -> list:
    """T1 / T2 at the line (full suite, both rounds, placebo; no boot, no critic 2) and the REF points."""
    jobs = []
    folds = [0] if smoke else range(5)
    for label, per_round in trial_specs(trial, rounds, args).items():
        ref = trial == 'REF'
        sets = [('F_person', 1)] if smoke and ref else [('F_person', 0)] if smoke else \
            [('F_person', 1), ('F_person', 2)] if ref else \
            [(fs, r) for fs in ('F_cell', 'F_person') for r in range(3)] + [('F_hash', 0)]
        for rnd, spec in per_round.items():
            for fs, r in sets:
                for k in folds:
                    jobs.append(dict(trial=trial, label=label, round=rnd, fs=fs, r=r, k=k, variant='main', spec=spec,
                                     shuffles=not (args.no_shuffles or ref), bcn_min_rows=args.bcn_min_rows))
            if not ref:
                for k in folds:
                    jobs.append(dict(trial=trial, label=label, round=rnd, fs='F_person', r=0, k=k, variant='placebo',
                                     spec=spec))
    return jobs


def _write_config(out, args, specs, data_dir, d, fsha, code, rp, libs, torch_version):
    runs.write_json(out / 'config.json', {'argv': sys.argv[1:], 'trial': args.trial, 'spec': specs,
                                          'rounds': args.rounds, 'workers': args.workers, 'smoke': args.smoke,
                                          'data_dir': data_dir.name, 'data_hash': d.data_hash, 'build_sha256': d.build_sha256,
                                          'folds_sha256': fsha, 'code_sha256': code, 'code_files': CODE_FILES,
                                          'barcelona_target': BARCELONA_TARGET, 'round_T_rows': int(d.round_T.sum()),
                                          'provenance': {'run_provenance': rp, 'libraries': libs | {'torch': torch_version}}})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trial', required=True, choices=sorted(set(C3_TRIALS) | {'T1', 'T2', 'REF'}))
    ap.add_argument('--sweep', default=None, help='T1 / T2: the sweep run directory (its sweep_report.json line)')
    ap.add_argument('--ref', nargs='*', default=None, choices=sorted(TD3_POINTS), help='REF: points (default all)')
    ap.add_argument('--rounds', nargs='+', default=['E', 'T'], choices=['E', 'T'])
    ap.add_argument('--data', default=None)
    ap.add_argument('--out', default=str(REPO_ROOT / 'runs/critic_c3'))
    ap.add_argument('--resume', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-shuffles', action='store_true')
    ap.add_argument('--no-boot', action='store_true')
    ap.add_argument('--bcn-min-rows', type=int, default=20)
    ap.add_argument('--only', nargs='*', default=None, help='job ids to run (debug)')
    ap.add_argument('--fill', action='store_true', help='with --resume: add the level comparators to finished main jobs')
    ap.add_argument('--r11', action='store_true', help='T0: the C3-R11 uncentred-grouping jobs (keeps the run config)')
    args = ap.parse_args(argv)
    if args.workers > 4:
        raise SystemExit('at most 4 worker processes (C3-R14 / the shared Mac)')
    from rlsetup.critic.c3data import latest_c3_dir, load_c3data, restrict_folds
    from rlsetup.critic.folds import load_folds, make_folds, write_folds
    from rlsetup.critic.provenance import library_versions
    from rlsetup.provenance import run_provenance
    data_dir = Path(args.data) if args.data else latest_c3_dir()
    d = load_c3data(data_dir)
    if args.resume:
        out = Path(args.resume)
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
        out = Path(args.out) / f"{args.trial}{'_smoke' if args.smoke else ''}_{stamp}"
    (out / 'jobs').mkdir(parents=True, exist_ok=True)
    write_bars(out)
    fpath = out / 'folds.json'
    if not fpath.exists():
        folds = make_folds(d.data_hash, np.array(d.games)[d.game], d.driver, d.track_key, d.person, d.setup_hash)
        write_folds(fpath, folds, d.data_hash, d.rows_sha256, d.build_sha256)
    folds, fsha = load_folds(fpath, d.data_hash, d.rows_sha256, d.build_sha256)
    from rlsetup.critic.c3data import restrict
    dT = restrict(d, d.round_T)
    fT = make_folds(dT.data_hash, np.array(dT.games)[dT.game], dT.driver, dT.track_key, dT.person, dT.setup_hash)
    rT = restrict_folds(folds, dT)
    assert all(np.array_equal(fT[k], rT[k]) for k in fT), 'C3-R2.3: folds_T != folds_E[T]'
    code = code_digest()
    import torch
    base = {'build_sha256': d.build_sha256, 'code': code, 'smoke': bool(args.smoke), 'torch': torch.__version__,
            'numpy': np.__version__, 'trial_spec': C3_TRIALS.get(args.trial)}
    rp = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
          for k, v in run_provenance().items()}
    specs = C3_TRIALS[args.trial] if args.trial in C3_TRIALS else trial_specs(args.trial, args.rounds, args)
    if args.fill or args.r11:                       # keep the run's config; log the addition
        c0 = json.loads((out / 'config.json').read_text())
        c0.setdefault('fills', []).append({'utc': runs.utc_now(), 'argv': sys.argv[1:], 'code_sha256_now': code})
        runs.write_json(out / 'config.json', c0)
    else:
        _write_config(out, args, specs, data_dir, d, fsha, code, rp, library_versions(), torch.__version__)
    jobs = plan(args.trial, args.rounds, args.smoke, args)
    todo = []
    for j in jobs:
        j['id'] = f"{j.get('label', j['trial'])}_{j['round']}_{j['variant']}_{j['fs']}_r{j['r']}_f{j['k']}"
        j['hash'] = hashlib.sha256(json.dumps({**base, **{x: j[x] for x in sorted(j) if x != 'id'}}, sort_keys=True,
                                              default=str).encode()).hexdigest()
        j.update(npz=str(out / 'jobs' / f"{j['id']}.npz"), json=str(out / 'jobs' / f"{j['id']}.json"),
                 pt=str(out / 'jobs' / f"{j['id']}.pt"))
        jp = Path(j['json'])
        if jp.exists() and Path(j['npz']).exists() and json.loads(jp.read_text()).get('hash') == j['hash']:
            continue
        if args.only is None or j['id'] in args.only:
            todo.append(j)
    if args.fill:
        todo = [j for j in jobs if j['variant'] == 'main' and j['fs'] != 'F_hash' and Path(j['npz']).exists()
                and Path(j['pt']).exists()]
        print(f'{out}: filling {len(todo)} finished main jobs on {args.workers} workers', flush=True)
        with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                 initargs=(str(data_dir), str(fpath), bool(args.smoke))) as ex:
            for i, fu in enumerate(as_completed([ex.submit(fill_job, j) for j in todo]), 1):
                print(f"[fill {i}/{len(todo)}] {fu.result()['id']}", flush=True)
        return out
    print(f'{out}: {len(jobs)} jobs, {len(todo)} to run on {args.workers} workers', flush=True)
    t0 = time.time()
    timing = []
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(str(data_dir), str(fpath), bool(args.smoke))) as ex:
        futs = {ex.submit(run_job, j): j for j in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            timing.append(res)
            print(f"[{i}/{len(todo)}] {res['id']}: {res['seconds']:.1f} s (wall {time.time() - t0:.0f} s)", flush=True)
    runs.write_json(out / f"timing_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')}.json",
                    {'wall_s': time.time() - t0, 'workers': args.workers, 'jobs': timing})
    print(f'done in {time.time() - t0:.0f} s', flush=True)
    return out


if __name__ == '__main__':
    main()
