#!/usr/bin/env python
"""C3 trial T3: the segment-response critic 2 (spec section 3 T3, C3-R8, [ARCH] 2-3), sweep + main + ablations.

Phase 'sweep' (spec: "the T1 sweep rule applied once to the trunk on round T"): setup-tower width {16..256} x depth
{1, 2, 3} on round T, F_person r0, 5 folds, one twin per size (as the T1 sweep), aux-on, style-off; the line is the
sweep report's rule (scripts/critic_c3_sweep.py `report`, run on <run>/sweep). Phase 'main' at the selected size
(or --size): per (round E/T, F_cell r0-2, F_person r0-2, F_hash r0, fold) TD3 twins of the aux-on style-off T3,
out-of-fold lap predictions on every round-E row of the fold, per-segment time / response predictions with their
in-fold targets and the segment prior on the fold's telemetry rows, nuisance-only, and on exact rows with style
(not F_hash) the style-on T3 (critic-1 analogue, the critic-2 role) with nuisance-only-with-style. Ablations on
F_person r0, both rounds: 'auxoff' (lap loss only, C3-R8.7), 'trackonly' (p never enters, no style), 'placebo'
(p permuted within (game, layout) across training rows, scored at the real p, C3-R17). The setup-only ablation is
C2 critic 2, scored in the T0 run on the same folds; the segment prior is stored with every main job.

Usage: .venv/bin/python scripts/critic_c3_t3.py --phase all [--workers 2] [--smoke] [--resume DIR] [--size w64_d1]
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import shutil
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import critic_c3 as C                                                                # noqa: E402
import critic_c3_sweep as S                                                          # noqa: E402
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.c3_config import SWEEP_DEPTHS, SWEEP_WIDTHS                       # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                          # noqa: E402

CODE_FILES = sorted(set(C.CODE_FILES) | set(C.T3_FILES)) + ['scripts/critic_c3_t3.py']
SIZES = {f'w{w}_d{dp}': {'width': w, 'depth': dp} for w in SWEEP_WIDTHS for dp in SWEEP_DEPTHS}
N_SEG = 50                     # segment count of the delivered T3 (C3-R3; 40 / 100 are built for sensitivity)


def code_digest() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode())
        h.update((REPO_ROOT / f).read_bytes())
    return h.hexdigest()


def t3_n_params(m) -> int:
    """Weights + biases of the two towers' Linear layers (LayerNorm affine and the style columns excluded, as
    c3_models.n_params)."""
    from torch import nn
    return int(sum(q.numel() for mod in m.modules() if isinstance(mod, nn.Linear) for q in mod.parameters()))


def _split(d, folds, fs, r, k, rnd):
    f = folds[fs][r]
    universe = np.ones(d.n, bool) if rnd == 'E' else d.round_T
    return np.flatnonzero(universe & (f != k)), np.flatnonzero(f == k)


def _grad_norm(fits, d, rows, P=None):
    import torch
    from rlsetup.critic.c3_segment import _ctx_tensor
    from rlsetup.critic.train import _t, context
    out = []
    for ft in fits:
        z, g = context(d, rows, ft.scaler)
        p = _t(d.p[rows] if P is None else P).requires_grad_(True)
        ft.model(p, _t(z), _t(g), _ctx_tensor(ft.seg, rows)).sum().backward()
        out.append(float(p.grad.norm(dim=-1).mean()))
    return float(np.mean(out))


def run_sweep_job(job: dict) -> dict:
    from rlsetup.critic import ridge
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_segment import fit_segment_twins, predict_segment
    d, folds, cfg, smoke = C._G['d'], C._G['folds'], C._G['cfg'], C._G['smoke']
    t0 = time.time()
    rnd, size, k, spec = job['round'], job['size'], job['k'], job['spec']
    tr, te = _split(d, folds, 'F_person', 0, k, rnd)
    seed = T.seed_of('sweep', 'T3', rnd, size, k, 'data')
    fits = fit_segment_twins(d, tr, cfg, seed, (T.seed_of('sweep', 'T3', rnd, size, k, 'init', 0), ),
                             width=spec['width'], depth=spec['depth'], smoke=smoke, n_seg=N_SEG)
    pr, ptr = predict_segment(fits, d, te), predict_segment(fits, d, tr)
    nu_tr, nu_te = ridge.nuisance_only(d, tr, tr, cfg), ridge.nuisance_only(d, tr, te, cfg)
    rng = np.random.default_rng(T.seed_of('sweep_grad', k))
    sub = rng.choice(tr, min(2000, len(tr)), replace=False)
    low, high = fits[0].support
    box = rng.uniform(low, high, size=(len(sub), 15))
    np.savez_compressed(job['npz'], te=te, te_full=pr['full'], te_setup=pr['setup'], te_nuis=nu_te['full'], tr=tr,
                        tr_full=ptr['full'], tr_nuis=nu_tr['full'])
    info = {'job': {x: job[x] for x in ('trial', 'round', 'size', 'k')}, 'spec': spec, 'n_params': t3_n_params(fits[0].model),
            'weight_decay': 0., 'best_epoch': fits[0].info['best_epoch'], 'epochs_run': fits[0].info['epochs_run'],
            'inner_val_mse': [x.info['inner_val_mse_sum'] for x in fits],
            'grad_norm_train': _grad_norm(fits, d, sub), 'grad_norm_box': _grad_norm(fits, d, sub, box),
            't3': {kk: fits[0].info[kk] for kk in ('s2_lap', 's2_time', 'n_fit', 'n_tele_fit', 'rows_without_context')},
            'seconds': time.time() - t0}
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': info['seconds']}


def _seg_store(out, prefix, fits, pr, te, tele):
    """Segment predictions, in-fold targets and the segment prior on the fold's telemetry rows (float32)."""
    seg = fits[0].seg
    rows = te[tele]
    out[f'{prefix}seg_rows'] = rows
    out[f'{prefix}seg_time'] = pr['seg_time'][tele].astype(np.float32)
    out[f'{prefix}seg_resp'] = pr['resp'][tele].astype(np.float32)
    out[f'{prefix}seg_y'] = seg.y_time[rows].astype(np.float32)
    out[f'{prefix}seg_r'] = seg.resp[rows].astype(np.float32)
    out[f'{prefix}seg_mu'] = seg.mu[rows].astype(np.float32)
    out[f'{prefix}seg_share'] = np.nan_to_num(seg.share[rows], nan=1. / seg.ctx.shape[1]).astype(np.float32)


def run_main_job(job: dict) -> dict:
    import torch
    from rlsetup.critic import ridge
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_segment import finetune_segment_style, fit_segment_twins, predict_segment
    from rlsetup.critic.metrics import strata_shuffle
    d, folds, cfg, smoke = C._G['d'], C._G['folds'], C._G['cfg'], C._G['smoke']
    t0 = time.time()
    rnd, fs, r, k, variant, spec = (job[x] for x in ('round', 'fs', 'r', 'k', 'variant', 'spec'))
    tr, te = _split(d, folds, fs, r, k, rnd)
    data_seed = T.seed_of('c3', 'T3', rnd, fs, r, k, 'data')
    init_seeds = (T.seed_of('c3', 'T3', rnd, fs, r, k, 'init', 0), T.seed_of('c3', 'T3', rnd, fs, r, k, 'init', 1))
    kw = dict(width=spec['width'], depth=spec['depth'], smoke=smoke, n_seg=N_SEG)
    P = None
    if variant == 'auxoff':
        kw['aux'] = False
    elif variant == 'trackonly':
        kw['use_p'] = False
    elif variant == 'placebo':
        strata = np.array([f'{g}|{t}' for g, t in zip(d.game, d.track)], object)
        P = strata_shuffle(d.p, strata, tr, T.seed_of('placebo', 'T3', rnd, k))
    fits = fit_segment_twins(d, tr, cfg, data_seed, init_seeds, p_train=P, **kw)
    pr = predict_segment(fits, d, te)
    out = {}
    C._scatter(out, 't3_full', te, pr['full'])
    C._scatter(out, 't3_setup', te, pr['setup'])
    C._scatter(out, 't3_setup_k', te, pr['setup_k'].T)
    nu = ridge.nuisance_only(d, tr, te, cfg)
    C._scatter(out, 'nuis_full', te, nu['full'])
    tele = np.isfinite(fits[0].seg.y_time[te]).any(1)
    _seg_store(out, '', fits, pr, te, tele)
    out['segprior_time'] = (fits[0].seg.mu[te[tele]] + nu['full'][tele][:, None] * out['seg_share']).astype(np.float32)
    info = {'job': {x: job[x] for x in ('trial', 'round', 'fs', 'r', 'k', 'variant')}, 'spec': spec,
            'n_train': int(len(tr)), 'n_test': int(len(te)), 'n_test_tele': int(tele.sum()),
            'n_params': t3_n_params(fits[0].model), 't3': [x.info for x in fits]}
    if variant == 'main':
        torch.save(fits, job['pt'])
        if fs != 'F_hash':
            ex = d.exact & d.has_style
            etr, ete = tr[ex[tr]], te[ex[te]]
            if len(etr) >= 20 and len(ete):
                nue = ridge.nuisance_only(d, etr, ete, cfg, style=True)
                C._scatter(out, 'nuisE_full', ete, nue['full'])
                st = finetune_segment_style(d, etr, fits, cfg, T.seed_of('c1', 'T3', rnd, fs, r, k, 'data'), smoke=smoke)
                ps = predict_segment(st, d, ete, style=True)
                C._scatter(out, 't3s_full', ete, ps['full'])
                C._scatter(out, 't3s_setup', ete, ps['setup'])
                info['t3s'] = [x.info for x in st]
                torch.save(st, job['pt'].replace('.pt', '_style.pt'))
    np.savez_compressed(job['npz'], **out)
    info['seconds'] = time.time() - t0
    runs.write_json(job['json'], {'hash': job['hash'], 'info': info, 'created_utc': runs.utc_now()})
    return {'id': job['id'], 'seconds': info['seconds']}


# ---------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------
def _jobs_todo(jobs, base, out):
    todo = []
    for j in jobs:
        j['hash'] = hashlib.sha256(json.dumps({**base, **{x: j[x] for x in sorted(j) if x != 'id'}}, sort_keys=True,
                                              default=str).encode()).hexdigest()
        j.update(npz=str(out / 'jobs' / f"{j['id']}.npz"), json=str(out / 'jobs' / f"{j['id']}.json"),
                 pt=str(out / 'jobs' / f"{j['id']}.pt"))
        jp = Path(j['json'])
        if jp.exists() and Path(j['npz']).exists() and json.loads(jp.read_text()).get('hash') == j['hash']:
            continue
        todo.append(j)
    return todo


def _pool(fn, todo, workers, data_dir, fpath, smoke, out, tag):
    t0, timing = time.time(), []
    print(f'{out} [{tag}]: {len(todo)} jobs on {workers} workers', flush=True)
    if todo:
        with ProcessPoolExecutor(workers, initializer=C._init_worker, initargs=(str(data_dir), str(fpath), bool(smoke))) as ex:
            futs = [ex.submit(fn, j) for j in todo]
            for i, fu in enumerate(as_completed(futs), 1):
                res = fu.result()
                timing.append(res)
                print(f"[{tag} {i}/{len(todo)}] {res['id']}: {res['seconds']:.1f} s (wall {time.time() - t0:.0f} s)", flush=True)
    runs.write_json(out / f"timing_{tag}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')}.json",
                    {'wall_s': time.time() - t0, 'workers': workers, 'jobs': timing})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--phase', choices=['sweep', 'main', 'all'], default='all')
    ap.add_argument('--rounds', nargs='+', default=['E', 'T'], choices=['E', 'T'])
    ap.add_argument('--size', default='auto', help="'auto' = the sweep line's selection (T3|T), else e.g. w64_d1")
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', default=None)
    ap.add_argument('--no-ablations', action='store_true')
    args = ap.parse_args(argv)
    if args.workers > 4:
        raise SystemExit('at most 4 worker processes (C3-R14 / the shared Mac)')
    from rlsetup.critic.c3data import latest_c3_dir, load_c3data, restrict, restrict_folds
    from rlsetup.critic.folds import load_folds, make_folds, write_folds
    from rlsetup.critic.provenance import library_versions
    from rlsetup.provenance import run_provenance
    import torch
    data_dir = latest_c3_dir()
    d = load_c3data(data_dir)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.resume) if args.resume else REPO_ROOT / 'runs/critic_c3' / f"T3{'_smoke' if args.smoke else ''}_{stamp}"
    sw = out / 'sweep'
    for o in (out, sw):
        (o / 'jobs').mkdir(parents=True, exist_ok=True)
        C.write_bars(o)
    fpath = out / 'folds.json'
    if not fpath.exists():
        write_folds(fpath, make_folds(d.data_hash, np.array(d.games)[d.game], d.driver, d.track_key, d.person,
                                      d.setup_hash), d.data_hash, d.rows_sha256, d.build_sha256)
    folds, fsha = load_folds(fpath, d.data_hash, d.rows_sha256, d.build_sha256)
    shutil.copyfile(fpath, sw / 'folds.json')
    dT = restrict(d, d.round_T)
    fT = make_folds(dT.data_hash, np.array(dT.games)[dT.game], dT.driver, dT.track_key, dT.person, dT.setup_hash)
    rT = restrict_folds(folds, dT)
    assert all(np.array_equal(fT[k], rT[k]) for k in fT), 'C3-R2.3: folds_T != folds_E[T]'
    code = code_digest()
    base = {'build_sha256': d.build_sha256, 'code': code, 'smoke': bool(args.smoke), 'torch': torch.__version__,
            'numpy': np.__version__}
    rp = {k: ({kk: (Path(vv).name if kk == 'path' and vv else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
          for k, v in run_provenance().items()}
    conf = {'argv': sys.argv[1:], 'trial': 'T3', 'n_seg': N_SEG, 'rounds': args.rounds, 'workers': args.workers,
            'smoke': args.smoke, 'data_dir': data_dir.name, 'data_hash': d.data_hash, 'build_sha256': d.build_sha256,
            'folds_sha256': fsha, 'code_sha256': code, 'code_files': CODE_FILES, 'round_T_rows': int(d.round_T.sum()),
            'provenance': {'run_provenance': rp, 'libraries': library_versions() | {'torch': torch.__version__}}}
    runs.write_json(out / 'config.json', conf)
    runs.write_json(sw / 'config.json', conf)
    folds_k = [0] if args.smoke else list(range(5))
    if args.phase in ('sweep', 'all'):
        sizes = {s: SIZES[s] for s in (['w16_d1', 'w64_d2'] if args.smoke else SIZES)}
        jobs = [dict(trial='T3', round='T', size=s, k=k, spec=sp, id=f'T3_T_{s}_f{k}') for s, sp in sizes.items() for k in folds_k]
        jobs.sort(key=lambda j: -j['spec']['width'] * j['spec']['depth'])
        _pool(run_sweep_job, _jobs_todo(jobs, base, sw), args.workers, data_dir, fpath, args.smoke, sw, 'sweep')
        S.report(sw)
    if args.phase in ('main', 'all'):
        if args.size == 'auto':
            rep = json.loads((sw / 'sweep_report.json').read_text())
            size = rep['line']['T3|T']['selected']
        else:
            size = args.size
        spec = SIZES[size]
        runs.write_json(out / 'selected_size.json', {'size': size, 'spec': spec, 'source': 'auto (sweep line T3|T)'
                                                     if args.size == 'auto' else 'command line'})
        sets = [('F_person', 0)] if args.smoke else [(fs, r) for fs in ('F_cell', 'F_person') for r in range(3)] + [('F_hash', 0)]
        jobs = []
        for rnd in args.rounds:
            for fs, r in sets:
                for k in folds_k:
                    jobs.append(dict(trial='T3', round=rnd, fs=fs, r=r, k=k, variant='main', spec=spec))
            if not args.no_ablations:
                for v in ('auxoff', 'trackonly', 'placebo'):
                    for k in folds_k:
                        jobs.append(dict(trial='T3', round=rnd, fs='F_person', r=0, k=k, variant=v, spec=spec))
        for j in jobs:
            j['id'] = f"T3_{j['round']}_{j['variant']}_{j['fs']}_r{j['r']}_f{j['k']}"
        jobs.sort(key=lambda j: (j['round'] != 'E', j['variant'] != 'main'))      # round E (slow) first
        _pool(run_main_job, _jobs_todo(jobs, base, out), args.workers, data_dir, fpath, args.smoke, out, 'main')
    print('done', flush=True)
    return out


if __name__ == '__main__':
    main()
