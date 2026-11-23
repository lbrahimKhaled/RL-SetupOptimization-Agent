"""Re-score a finished job under the round-2 driven label (§0b.7, review B3): no new fine-tune. The stored stochastic
episodes (seeds 0..k) are kept; if they hold fewer than 7 clean laps, more episodes of the stored kept checkpoint are
run with the next seeds (same env, same R5 start speed) until 7 are clean or 30 episodes exist. Writes label7.json in
the job folder; result.json is not touched. The kept checkpoint is checked against the policy digest the job logged.
"""
import json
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
