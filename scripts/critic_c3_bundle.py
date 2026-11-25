#!/usr/bin/env python
"""C3 delivery bundles (C3-R15, 0c.1): train a selected candidate on every row of its round exactly as in production
(`critic_c3_td3.fit_candidate`, seeds keyed 'final') and save it behind the TD3 interface (rlsetup/critic/c3_bundle).

T0 / T1 / T2 / REF: critic 1 at the delivered rung -> role 'td3_q'; its critic 3 -> 'style_free_reference'.
T3: style-on -> 't3_style_on', style-off -> 't3_style_off' (role 'critic2_candidate'). Every bundle passes the
hard-rule test on 256 training rows and 256 support-box points before it is written (raises otherwise).

Usage: .venv/bin/python scripts/critic_c3_bundle.py --cand 'T1|E' --sweep runs/critic_c3/sweep_<stamp>
           [--t3 runs/critic_c3/T3_<stamp>] [--metrics .../metrics.json ...] [--smoke] [--out DIR]
"""
from pathlib import Path
import argparse
import datetime
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import critic_c3_td3 as TD                                                           # noqa: E402
from rlsetup import runs                                                              # noqa: E402
from rlsetup.critic.config import REPO_ROOT                                          # noqa: E402


def check_hard_rule(b, d, rows, game_names, seed=0):
    """C3-R15 on 256 training rows (their own state) and 256 support-box points (states of training rows)."""
    import torch
    from rlsetup.critic.c3_bundle import hard_rule
    rng = np.random.default_rng(seed)
    sub = rng.choice(rows, min(256, len(rows)), replace=False)
    out = {}
    for name, P in (('train', d.p[sub]), ('box', rng.uniform(*b.support_box(), size=(len(sub), 15)))):
        g = []
        for (t, src), idx in _groups(d, sub, game_names).items():
            cr = b.critic(t, src)
            st = torch.stack([b.state(t, d.style_raw[r] if d.has_style[r] else None, src) for r in sub[idx]])
            g.append(hard_rule(cr, st, P[idx], tol=0.) * len(idx))
        mean = np.sum(g, 0) / len(sub)
        if not (mean > 1e-6).all():
            raise AssertionError(f'hard rule failed on {name}: {mean}')
        out[name] = mean.tolist()
    return out


def _groups(d, rows, game_names):
    out = {}
    for i, r in enumerate(rows):
        out.setdefault((str(d.track_key[r]), game_names[d.game[r]]), []).append(i)
    return {k: np.array(v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cand', required=True, help="candidate name as in the TD3 test, e.g. 'T0|E', 'T1|T', 'T3|E'")
    ap.add_argument('--sweep', default=None)
    ap.add_argument('--t3', default=None)
    ap.add_argument('--metrics', nargs='*', default=[])
    ap.add_argument('--rungs', nargs='*', default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    from rlsetup.critic import train as T
    from rlsetup.critic.c3_bundle import C3Bundle, save_c3_bundle
    from rlsetup.critic.c3data import latest_c3_dir
    data_dir = latest_c3_dir()
    TD._init(str(data_dir), args.smoke, None)
    d, cfg = TD.C._G['d'], TD.C._G['cfg']
    targs = argparse.Namespace(sweep=args.sweep, t3=args.t3, rungs=args.rungs, metrics=args.metrics, smooth=None,
                               only_cands=[args.cand])
    cand = TD.candidate_table(targs)[args.cand]
    rows = np.flatnonzero(np.ones(d.n, bool) if cand['round'] == 'E' else d.round_T)
    fit = TD.fit_candidate(d, cfg, rows, args.cand, cand, 'final', args.smoke)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SZ')
    out = Path(args.out) if args.out else REPO_ROOT / 'runs/critic_c3' / f"bundles{'_smoke' if args.smoke else ''}_{stamp}"
    tz = {t: d.z_raw[i] for i, t in enumerate(d.track_names)}
    zp = {t: bool(d.z_provisional[i]) for i, t in enumerate(d.track_names)}
    prov = {'cand': args.cand, 'cand_spec': cand, 'data_dir': data_dir.name, 'data_hash': d.data_hash,
            'build_sha256': d.build_sha256, 'code_sha256': TD.code_digest(), 'level': fit.get('level'), 'smoke': args.smoke,
            'n_train': fit['n_train'], 'n_exact': fit['n_exact']}
    tag = TD._cid(args.cand)
    kinds = (('t3_style_on', 'c1'), ('t3_style_off', 'c3')) if cand['kind'] == 't3' else (('critic1', 'c1'), ('critic3', 'c3'))
    res = {}
    ex_rows = rows[(d.exact & d.has_style)[rows]]
    for kind, key in kinds:
        if fit.get(key) is None:
            continue
        path = save_c3_bundle(out / f'{tag}_{kind}.pt', kind, fit[key], member_spec=cand['spec'], sources=d.games,
                              track_z_raw=tz, z_provisional=zp, p_train=d.p[rows], game_train=d.game[rows], provenance=prov)
        b = C3Bundle.load(path, require_td3_q=kind == 'critic1')
        res[kind] = {'path': f'{out.name}/{path.name}', 'role': b.role,
                     'hard_rule': check_hard_rule(b, d, ex_rows if key == 'c1' else rows, list(d.games))}
    runs.write_json(out / f'{tag}_bundles.json', {'cand': args.cand, 'bundles': res, 'provenance': prov,
                                                 'created_utc': runs.utc_now()})
    print(out, {k: v['path'] for k, v in res.items()})
    return out


if __name__ == '__main__':
    main()
