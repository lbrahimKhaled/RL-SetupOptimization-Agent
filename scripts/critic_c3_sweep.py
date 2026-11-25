#!/usr/bin/env python
"""C3-R7 capacity sweep (T1 fused, T2 deep group heads) and the TD3 reference points (0c.3, C3-T3), F_person r0.

Per (trial, round, size, fold k): critic 3 with the guard on and the weight-decay grid {0, 1e-5, 1e-4, 1e-3} (C3-R7.2;
1 twin for the grid sizes; the reference points: TD3 twins, wd 0, round E only, C3-T3.2). Records per fit: held-out
predictions on every round-E row of fold k, in-sample predictions and nuisance-only on the training rows (train R2
gain / MSE), inner-validation MSE, chosen wd, best epoch, parameter count (LayerNorm affine excluded), mean ||dq/dp||
on up to 2,000 training rows and on 2,000 points uniform in the training support box (contexts drawn from training
rows) (C3-R7.4). The line is computed by `--report` (scripts in this file): smallest parameter count within one paired
person-cluster bootstrap SE of the best held-out R2 gain (primary) and, round E only, of the best pair accuracy.

Usage: .venv/bin/python scripts/critic_c3_sweep.py --trials T1 T2 REF --rounds E T [--workers 2] [--smoke]
       .venv/bin/python scripts/critic_c3_sweep.py --report --resume DIR
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import critic_c3 as C                                                                # noqa: E402
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c3_config import (BARCELONA_TARGET, SWEEP_DEPTHS, SWEEP_WD, SWEEP_WIDTHS, TD3_POINTS)  # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                          # noqa: E402


def size_specs(trial: str) -> dict:
    if trial == 'T1':
        return {f'w{w}_d{d}': {'arch': 'fused', 'widths': (w,) * d, 'act': 'silu', 'layernorm': True, 'grouped': False,
                               'wd_grid': SWEEP_WD} for d in SWEEP_DEPTHS for w in SWEEP_WIDTHS}
    if trial == 'T2':
        return {f'w{w}_d{d}': {'arch': 'group_deep', 'width': w, 'depth': d, 'layernorm': True, 'grouped': True,
                               'wd_grid': SWEEP_WD} for d in SWEEP_DEPTHS for w in SWEEP_WIDTHS}
    if trial == 'REF':
        return dict(TD3_POINTS)
    if trial in ('T1_noLN', 'T2_noLN'):                 # C3-R7.1: the selected size without LayerNorm, reported once
        return {k: dict(v, layernorm=False) for k, v in size_specs(trial[:2]).items()}
    raise ValueError(trial)


def grad_norms(model, P, Z, G) -> float:
    import torch
    P = P.clone().requires_grad_(True)
    (-model(P, Z, G)).sum().backward()
    return float(P.grad.norm(dim=1).mean())


def run_sweep_job(job: dict) -> dict:
    import torch
    from rlsetup.critic import ridge
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_models import n_params
    from rlsetup.critic.c3_train import predict_twins, pretrain_twins
    d, folds, cfg, smoke = C._G['d'], C._G['folds'], C._G['cfg'], C._G['smoke']
    t0 = time.time()
    trial, rnd, size, k, spec = job['trial'], job['round'], job['size'], job['k'], job['spec']
    f = folds['F_person'][0]
    universe = np.ones(d.n, bool) if rnd == 'E' else d.round_T
    tr, te = np.flatnonzero(universe & (f != k)), np.flatnonzero(f == k)
    data_seed = T.seed_of('sweep', trial, rnd, size, k, 'data')
    n_tw = 2 if trial == 'REF' else 1
    init_seeds = tuple(T.seed_of('sweep', trial, rnd, size, k, 'init', i) for i in range(n_tw))
    grp = C.centred_groups(d, tr, cfg.eval.group_k) if spec.get('grouped') else None
    fits = pretrain_twins(d, tr, spec, grp, cfg, data_seed, init_seeds, smoke=smoke, wd_grid=spec.get('wd_grid'))
    pr = predict_twins(fits, d, te)
    ptr = predict_twins(fits, d, tr)
    nu_tr = ridge.nuisance_only(d, tr, tr, cfg)
    nu_te = ridge.nuisance_only(d, tr, te, cfg)
    rng = np.random.default_rng(T.seed_of('sweep_grad', k))
    sub = rng.choice(tr, min(2000, len(tr)), replace=False)
    z, g = T.context(d, sub, fits[0].scaler)
    low, high = fits[0].support
    box = rng.uniform(low, high, size=(2000, 15))
    cidx = rng.choice(len(sub), 2000)
    gn = {'train': [], 'box': []}
    for ft in fits:
        gn['train'].append(grad_norms(ft.model, T._t(d.p[sub]), T._t(z), T._t(g)))
        gn['box'].append(grad_norms(ft.model, T._t(box), T._t(z[cidx]), T._t(g[cidx])))
    out = {'te': te, 'te_full': pr['full'], 'te_setup': pr['setup'], 'te_nuis': nu_te['full'], 'tr': tr,
           'tr_full': ptr['full'], 'tr_nuis': nu_tr['full']}
    if n_tw == 2:
        out['te_setup_k'] = pr['setup_k']
    np.savez_compressed(job['npz'], **out)
    info = {'job': {x: job[x] for x in ('trial', 'round', 'size', 'k')}, 'spec': spec, 'n_params': n_params(fits[0].model),
            'weight_decay': fits[0].info['weight_decay'], 'best_epoch': fits[0].info['best_epoch'],
            'epochs_run': fits[0].info['epochs_run'], 'inner_val_mse': [x.info['inner_val_mse'] for x in fits],
            'grad_norm_train': float(np.mean(gn['train'])), 'grad_norm_box': float(np.mean(gn['box'])),
            'seconds': time.time() - t0}
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    if job.get('save_pt'):
        torch.save(fits, job['pt'])
    return {'id': job['id'], 'seconds': info['seconds']}


# ---------------------------------------------------------------------------------------------------
# report: metrics per size and the line
# ---------------------------------------------------------------------------------------------------
def report(out: Path):
    from rlsetup.critic.c3_train import set_barcelona
    from rlsetup.critic.c3data import load_c3data
    from rlsetup.critic.evaluate import Evaluator
    from rlsetup.critic.folds import load_folds
    from rlsetup.critic.metrics import sst_w
    set_barcelona(BARCELONA_TARGET)
    cfgd = json.loads((out / 'config.json').read_text())
    d = load_c3data(Path(REPO_ROOT / 'runs/critic_c3/data' / cfgd['data_dir']))
    folds, _ = load_folds(out / 'folds.json', d.data_hash, d.rows_sha256, d.build_sha256)
    ev = Evaluator(d)
    f = folds['F_person'][0]
    infos = {}
    for j in sorted((out / 'jobs').glob('*.json')):
        doc = json.loads(j.read_text())['info']
        key = (doc['job']['trial'], doc['job']['round'], doc['job']['size'])
        infos.setdefault(key, []).append((doc, np.load(j.with_suffix('.npz'))))
    res = {}
    nk = max((len(v) for v in infos.values()), default=0)
    for (trial, rnd, size), items in sorted(infos.items()):
        if len(items) < nk:                         # incomplete size: not reported yet
            continue
        n = d.n
        te_full, te_setup, te_nuis = (np.full((1, n), np.nan) for _ in range(3))
        tr_sq, tr_nsq, tr_sst = np.zeros(n), np.zeros(n), np.zeros(n)
        sst = np.full((1, n), np.nan)
        universe = np.ones(n, bool) if rnd == 'E' else d.round_T
        for doc, z in items:
            te, tr = z['te'], z['tr']
            te_full[0, te], te_setup[0, te], te_nuis[0, te] = z['te_full'], z['te_setup'], z['te_nuis']
            trm = np.isin(np.arange(n), tr)
            sst[0, te] = sst_w(d.gap, d.group_key(), trm, te)
        test_mask = np.isfinite(te_full[0]) & universe
        r = {'n_params': items[0][0]['n_params'], 'spec': items[0][0]['spec'],
             'heldout_r2_gain': ev.r2_gain(te_full, te_nuis, sst, test_mask),
             'heldout_mse': float(np.nanmean((d.gap[test_mask] - te_full[0, test_mask]) ** 2)),
             'pair_acc_roundE': ev.pair_acc(te_setup, np.isfinite(te_setup[0])),
             'weight_decay': [doc['weight_decay'] for doc, _ in items], 'best_epoch': [doc['best_epoch'] for doc, _ in items],
             'inner_val_mse': float(np.mean([np.mean(doc['inner_val_mse']) for doc, _ in items])),
             'grad_norm_train': float(np.mean([doc['grad_norm_train'] for doc, _ in items])),
             'grad_norm_box': float(np.mean([doc['grad_norm_box'] for doc, _ in items]))}
        tr_gain, tr_mse = [], []
        for doc, z in items:
            tr = z['tr']
            yy = d.gap[tr]
            sst_tr = sst_w(d.gap, d.group_key(), np.isin(np.arange(n), tr), tr)
            tr_gain.append(float(((yy - z['tr_nuis']) ** 2 - (yy - z['tr_full']) ** 2).sum() / np.nansum(sst_tr)))
            tr_mse.append(float(np.mean((yy - z['tr_full']) ** 2)))
        r['train_r2_gain'], r['train_mse'] = float(np.mean(tr_gain)), float(np.mean(tr_mse))
        r['_pred'] = (te_full, te_setup, sst, test_mask)
        res[(trial, rnd, size)] = r
    lines = {}
    for trial, rnd in sorted({(a, b) for a, b, _ in res}):
        if trial == 'REF' or trial.endswith('_noLN'):
            continue
        sizes = {s: r for (a, b, s), r in res.items() if (a, b) == (trial, rnd)}
        best = max(sizes, key=lambda s: sizes[s]['heldout_r2_gain']['point'] or -np.inf)
        bp = max(sizes, key=lambda s: sizes[s]['pair_acc_roundE']['point'] or -np.inf)
        ok = {}
        for s, r in sizes.items():
            fa, sa, sst, m = r['_pred']
            fb, _, _, _ = sizes[best]['_pred']
            dr = ev.r2_diff(fa, fb, sst, m & sizes[best]['_pred'][3])
            dp = ev.pair_diff(sa, sizes[bp]['_pred'][1], np.isfinite(sa[0]) & np.isfinite(sizes[bp]['_pred'][1][0]))
            c1 = dr['point'] is not None and dr['point'] >= -(dr['se'] or 0.)
            c2 = rnd == 'T' or (dp['point'] is not None and dp['point'] >= -(dp['se'] or 0.))
            r['diff_vs_best_r2'], r['diff_vs_best_pair'] = dr, dp
            ok[s] = c1 and c2
        sel = min((s for s in sizes if ok[s]), key=lambda s: sizes[s]['n_params'])
        lines[f'{trial}|{rnd}'] = {'best_r2': best, 'best_pair': bp, 'selected': sel, 'within_one_se': ok,
                                   'selected_n_params': sizes[sel]['n_params'], 'label': 'F_person r0 = selection set'}
    clean = {f'{a}|{b}|{s}': {k: v for k, v in r.items() if k != '_pred'} for (a, b, s), r in res.items()}
    runs.write_json(out / 'sweep_report.json', {'sizes': clean, 'line': lines})
    plot(out, res, lines)
    for k, v in lines.items():
        print(k, 'selected', v['selected'], 'params', v['selected_n_params'], 'best R2', v['best_r2'], 'best pair', v['best_pair'])
    return lines


def plot(out, res, lines):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for key, ln in lines.items():
        trial, rnd = key.split('|')
        sizes = sorted((r['n_params'], s, r) for (a, b, s), r in res.items() if (a, b) == (trial, rnd))
        x = [n for n, _, _ in sizes]
        fig, ax = plt.subplots(1, 2 if rnd == 'E' else 1, figsize=(11 if rnd == 'E' else 6, 4), squeeze=False)
        ax[0, 0].plot(x, [r['train_r2_gain'] for _, _, r in sizes], 'o-', label='train')
        ax[0, 0].plot(x, [r['heldout_r2_gain']['point'] for _, _, r in sizes], 's-', label='held out (F_person r0)')
        ax[0, 0].set_xscale('log')
        ax[0, 0].set_xlabel('parameters (LayerNorm affine excluded)')
        ax[0, 0].set_ylabel('R2 gain over nuisance only')
        ax[0, 0].axvline(ln['selected_n_params'], color='k', ls='--', label=f"line: {ln['selected']}")
        ax[0, 0].legend(fontsize=7)
        if rnd == 'E':
            ax[0, 1].plot(x, [r['pair_acc_roundE']['point'] for _, _, r in sizes], 's-', label='held-out pair accuracy')
            ax[0, 1].set_xscale('log')
            ax[0, 1].axvline(ln['selected_n_params'], color='k', ls='--')
            ax[0, 1].legend(fontsize=7)
        fig.suptitle(f'{trial} capacity sweep, round {rnd} (selection set)')
        fig.tight_layout()
        fig.savefig(out / f'sweep_{trial}_{rnd}.png', dpi=110)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trials', nargs='+', default=['T1', 'T2', 'REF'])
    ap.add_argument('--rounds', nargs='+', default=['E', 'T'])
    ap.add_argument('--sizes', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', default=None)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--folds', nargs='*', type=int, default=None)
    ap.add_argument('--pin-code', action='store_true',
                    help='on --resume: keep the run\'s recorded code digest (edits since launch did not touch the sweep '
                         'path); the current digest is logged under config.json resumes')
    args = ap.parse_args(argv)
    if args.report:
        return report(Path(args.resume))
    if args.workers > 4:
        raise SystemExit('at most 4 worker processes')
    from rlsetup.critic.c3data import latest_c3_dir, load_c3data
    from rlsetup.critic.folds import load_folds, make_folds, write_folds
    data_dir = latest_c3_dir()
    d = load_c3data(data_dir)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.resume) if args.resume else REPO_ROOT / 'runs/critic_c3' / f"sweep{'_smoke' if args.smoke else ''}_{stamp}"
    (out / 'jobs').mkdir(parents=True, exist_ok=True)
    C.write_bars(out)
    fpath = out / 'folds.json'
    if not fpath.exists():
        write_folds(fpath, make_folds(d.data_hash, np.array(d.games)[d.game], d.driver, d.track_key, d.person,
                                      d.setup_hash), d.data_hash, d.rows_sha256, d.build_sha256)
    load_folds(fpath, d.data_hash, d.rows_sha256, d.build_sha256)
    code = C.code_digest()
    from rlsetup.critic.provenance import library_versions
    from rlsetup.provenance import run_provenance
    import torch
    rp = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
          for k, v in run_provenance().items()}        # git state of both repos, rlsetup sources, ocd_lap code_version
    prov = {'run_provenance': rp, 'libraries': library_versions() | {'torch': torch.__version__}}
    cpath = out / 'config.json'
    if args.resume and cpath.exists():
        cfg0 = json.loads(cpath.read_text())
        cfg0.setdefault('resumes', []).append({'utc': runs.utc_now(), 'argv': sys.argv[1:], 'code_sha256_now': code,
                                               'pinned': bool(args.pin_code), 'workers': args.workers,
                                               'provenance': prov})
        if args.pin_code:
            code = cfg0['code_sha256']
        runs.write_json(cpath, cfg0)
    else:
        runs.write_json(cpath, {'argv': sys.argv[1:], 'data_dir': data_dir.name, 'data_hash': d.data_hash,
                                'build_sha256': d.build_sha256, 'code_sha256': code, 'smoke': args.smoke,
                                'workers': args.workers, 'provenance': prov})
    folds_k = args.folds if args.folds is not None else ([0] if args.smoke else list(range(5)))
    jobs = []
    for trial in args.trials:
        for size, spec in size_specs(trial).items():
            if args.sizes and size not in args.sizes:
                continue
            for rnd in args.rounds:
                if trial == 'REF' and rnd != 'E':
                    continue
                for k in folds_k:
                    j = dict(trial=trial, round=rnd, size=size, k=k, spec=spec, id=f'{trial}_{rnd}_{size}_f{k}')
                    j['hash'] = hashlib.sha256(json.dumps({'code': code, 'build': d.build_sha256, 'smoke': args.smoke,
                                                           **{x: j[x] for x in ('trial', 'round', 'size', 'k', 'spec')}},
                                                          sort_keys=True, default=str).encode()).hexdigest()
                    j.update(npz=str(out / 'jobs' / f"{j['id']}.npz"), json=str(out / 'jobs' / f"{j['id']}.json"),
                             pt=str(out / 'jobs' / f"{j['id']}.pt"))
                    jp = Path(j['json'])
                    if jp.exists() and json.loads(jp.read_text()).get('hash') == j['hash']:
                        continue
                    jobs.append(j)
    jobs.sort(key=lambda j: -len(json.dumps(j['spec'])) - 1000 * (j['spec'].get('widths', (j['spec'].get('width', 1),))[0]))
    print(f'{out}: {len(jobs)} sweep jobs on {args.workers} workers', flush=True)
    t0 = time.time()
    timing = []
    with ProcessPoolExecutor(args.workers, initializer=C._init_worker, initargs=(str(data_dir), str(fpath), bool(args.smoke))) as ex:
        futs = [ex.submit(run_sweep_job, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            timing.append(res)
            print(f"[{i}/{len(jobs)}] {res['id']}: {res['seconds']:.1f} s (wall {time.time() - t0:.0f} s)", flush=True)
    runs.write_json(out / f"timing_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')}.json",
                    {'wall_s': time.time() - t0, 'jobs': timing})
    print(f'done in {time.time() - t0:.0f} s', flush=True)
    return out


if __name__ == '__main__':
    main()
