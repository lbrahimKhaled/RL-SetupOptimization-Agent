"""Re-score a finished job under the round-2 driven label (§0b.7, review B3): no new fine-tune. The stored stochastic
episodes (seeds 0..k) are kept; if they hold fewer than 7 clean laps, more episodes of the stored kept checkpoint are
run with the next seeds (same env, same R5 start speed) until 7 are clean or 30 episodes exist. Writes label7.json in
the job folder; result.json is not touched. The kept checkpoint is checked against the policy digest the job logged.
A3 S1 D-1 (`rescore_snapshot`): the snapshot a job did not keep gets the same label, as a job of its own.
"""
import json
import math
import time
from pathlib import Path
import torch as th
from .labels import label7, N_CLEAN, CAP


def rescore_job(job_dir, ctx, log=print):
    from ..runs import write_json
    from . import setup_map, tables
    from .job import run_episode, policy_digest
    job_dir = Path(job_dir)
    out = job_dir / 'label7.json'
    res = json.loads((job_dir / 'result.json').read_text())
    if res['status'] == 'infeasible':
        write_json(out, {'job': res['job'], 'label': label7([]), 'extra': [], 'note': 'infeasible'})
        return
    sto = list(res['stochastic'])
    lab = label7(sto)
    extra, ck = [], None
    if not lab['complete']:
        setup = setup_map.setup_from_physical(res['physical_applied'], ctx.r5_setup, ctx.a2.snap_rel_tol)
        qss, table, _ = tables.setup_tables(ctx.track, ctx.ref, ctx.cfg.env, setup, ctx.table_r5, ctx.cache_dir)
        env = ctx.eval_env(setup, qss, table, 1, ctx.report_start)
        em = ctx.eval_model()
        if res['finetune']:
            f = job_dir / f"policy_{res['kept_step'] // 1000}k.pt"
            if not f.exists():
                write_json(out, {'job': res['job'], 'label': lab, 'extra': [], 'missing_checkpoint': f.name})
                return
            em.policy.load_state_dict(th.load(f))
        want = next(c['policy_sha256'] for c in res['candidates'] if c['step'] == res['kept_step'])
        ck = policy_digest(em.policy)
        if ck != want:
            raise ValueError(f'{job_dir.name}: kept checkpoint digest differs from the logged one')
        s = max(x['seed'] for x in sto) + 1
        while not label7(sto + extra)['complete']:
            ep, _ = run_episode(em, env, deterministic=False, seed=s, n_laps=1)
            extra.append(dict(ep, seed=s))
            s += 1
        lab = label7(sto + extra)
    write_json(out, {'job': res['job'], 'label': lab, 'extra': extra, 'kept_step': res.get('kept_step'),
                     'checkpoint_digest_checked': ck, 'n_clean_rule': N_CLEAN, 'cap': CAP,
                     'created': time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())})
    log(f"{job_dir.name}: {lab['n_clean']} clean in {lab['attempts']} reliable={lab['reliable']} extra={len(extra)}")


# --- A3 S1 D-1: score the snapshot a finished A2 job did NOT keep (spec A3 §3) -------------------------------------
RESCORE_KIND = 'rescore_snapshot'


def rescore_id(source, config, tag=''):
    """Job id of a D-1 re-score: sha256 of (kind, source job id, source result.json sha256, step, config, tag)[:12]."""
    import hashlib
    d = {'kind': RESCORE_KIND, 'source_job': source['job_id'], 'result_sha256': source['result_sha256'],
         'step': int(source['step']), 'config': config, 'tag': tag}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def rescore_source(job_dir, result, step=None):
    """Frozen description of the snapshot to re-score in a finished job folder (default: the one not kept). Pins the
    result.json and policy file by sha256 and the policy by its logged state-dict digest."""
    from ..provenance import sha256_file
    job_dir = Path(job_dir)
    steps = [c['step'] for c in result['candidates']]
    if step is None:
        other = [s for s in steps if s != result['kept_step']]
        if len(other) != 1:
            raise ValueError(f'{job_dir.name}: expected exactly one not-kept snapshot, got {other}')
        step = other[0]
    cand = next(c for c in result['candidates'] if c['step'] == step)
    kept = next(c for c in result['candidates'] if c['step'] == result['kept_step'])
    pf = job_dir / f'policy_{step // 1000}k.pt'
    kf = job_dir / f"policy_{result['kept_step'] // 1000}k.pt"
    return {'job_dir': str(job_dir), 'job_id': result['job'], 'result_sha256': sha256_file(job_dir / 'result.json'),
            'step': int(step), 'policy_file': pf.name, 'policy_file_sha256': sha256_file(pf),
            'policy_sha256': cand['policy_sha256'], 'kept_step': int(result['kept_step']),
            'kept_policy_file': kf.name, 'kept_policy_file_sha256': sha256_file(kf),
            'kept_policy_sha256': kept['policy_sha256']}


def check_source(source):
    """Raise if the source job folder changed since the manifest was frozen; returns its result dict."""
    from ..provenance import sha256_file
    d = Path(source['job_dir'])
    if sha256_file(d / 'result.json') != source['result_sha256']:
        raise ValueError(f'{d.name}: result.json differs from the frozen manifest')
    for f, h in ((source['policy_file'], source['policy_file_sha256']),
                 (source['kept_policy_file'], source['kept_policy_file_sha256'])):
        if sha256_file(d / f) != h:
            raise ValueError(f'{d.name}: {f} differs from the frozen manifest')
    res = json.loads((d / 'result.json').read_text())
    if res['job'] != source['job_id'] or res['kept_step'] != source['kept_step']:
        raise ValueError(f'{d.name}: job id / kept step differ from the frozen manifest')
    return res


def _strip_wall(x):
    if isinstance(x, dict):
        return {k: _strip_wall(v) for k, v in x.items() if 'wall' not in k}
    if isinstance(x, list):
        return [_strip_wall(v) for v in x]
    return x


def rescore_snapshot(spec, ctx, out, log=print):
    """D-1 job: the not-kept snapshot of a finished A2 job gets the 7-clean-in-30 stochastic label (seeds 0, 1, ... in
    a fresh 1-lap env, as the kept snapshot had). Its deterministic reporting episode is the stored candidate report
    (copied, not re-run). Reproduction check first: the kept snapshot's first stored stochastic episode is re-run in
    another fresh env and must be identical (wall-clock fields aside), else the job fails. Writes out/result.json."""
    from ..runs import write_json
    from . import setup_map, tables
    from .job import run_episode, policy_digest, stochastic_laps
    t0 = time.perf_counter()
    out = Path(out)
    src = spec['source']
    res = check_source(src)
    e = ctx.a2.eval
    if (e.sto_until_clean, e.sto_max) != (N_CLEAN, CAP):
        raise ValueError(f'D-1 needs the {N_CLEAN}-clean-in-{CAP} label: eval has {e.sto_until_clean} / {e.sto_max}')
    if json.dumps(res['starts']['report'], sort_keys=True) != json.dumps(ctx.report_start, sort_keys=True):
        raise ValueError('reporting start differs from the source job')
    setup = setup_map.setup_from_physical(res['physical_applied'], ctx.r5_setup, ctx.a2.snap_rel_tol)
    qss, table, tinfo = tables.setup_tables(ctx.track, ctx.ref, ctx.cfg.env, setup, ctx.table_r5, ctx.cache_dir)
    if tinfo['cache_key'] != res['tables']['cache_key']:
        raise ValueError('setup tables differ from the source job')
    em = ctx.eval_model()
    d = Path(src['job_dir'])

    def load(f, digest):
        em.policy.load_state_dict(th.load(d / f))
        if policy_digest(em.policy) != digest:
            raise ValueError(f'{d.name}/{f}: policy digest differs from the logged one')

    load(src['kept_policy_file'], src['kept_policy_sha256'])
    ref = res['stochastic'][0]
    ep, _ = run_episode(em, ctx.eval_env(setup, qss, table, 1, ctx.report_start), deterministic=False,
                        seed=ref['seed'], n_laps=1)
    from ..runs import to_json                 # compare as stored: write_json turns NaN (e.g. mean_flying_s) into null
    live = json.loads(to_json(dict(ep, seed=ref['seed'])))
    same = json.dumps(_strip_wall(live), sort_keys=True) == json.dumps(_strip_wall(ref), sort_keys=True)
    if not same:
        raise ValueError(f'{d.name}: kept snapshot stochastic seed {ref["seed"]} does not reproduce')
    load(src['policy_file'], src['policy_sha256'])
    sto = stochastic_laps(em, ctx.eval_env(setup, qss, table, 1, ctx.report_start), e)
    lab = label7(sto)
    cand = next(c for c in res['candidates'] if c['step'] == src['step'])
    r = {'job': spec['job_id'], 'kind': RESCORE_KIND, 'group': spec['group'], 'name': spec['name'],
         'seed': spec['seed'], 'source': src, 'step': src['step'], 'policy_sha256': policy_digest(em.policy),
         'report_stored': cand['report'], 'stochastic': sto, 'label': lab,
         'repro_check': {'step': src['kept_step'], 'seed': ref['seed'], 'identical': same}, 'status': 'scored',
         'J': math.nan, 'tables_cache_key': tinfo['cache_key'], 'wall_s': time.perf_counter() - t0}
    write_json(out / 'result.json', r)
    log(f"{d.name} step {src['step']}: {lab['n_clean']} clean in {lab['attempts']} mean7 {lab['mean7_s']}")
    return r
