"""One A2 scoring job = (setup, fine-tune seed) (spec §2, review A1-A11).

Order: feasibility gate -> per-setup QSS profile + frozen-topology corner table -> frozen-driver reporting episode
(logged extra, A11) -> fine-tune 20k env steps from the source checkpoint (policy snapshots at 10k / 20k) -> per snapshot a
deterministic selection episode (A5: 1200 m run-in, 4 laps, laps 2-4 flying) and the reporting episode (6 laps from
the 200 m run-in, laps 2-6 flying) -> keep the snapshot ranked best on the selection episode (more completed flying
laps first, then lower mean flying lap, then more distance, then the later snapshot) -> 10 stochastic 1-lap episodes
(seeds 0-9) of the kept snapshot. A frozen job (no fine-tune) keeps the source weights.

J [s] = mean of the completed flying laps of the kept snapshot's reporting episode; status (A8): 'clean5' (5 of 5),
'partial' (1-4), 'undrivable' (0, J = NaN), 'infeasible' (gate failed, not driven).
Every evaluation episode starts at the speed for the source driver's original setup (A7).

A3 S1 (A2Config.scoring set, config.SnapshotScoring): no selection episode, no kept snapshot; every snapshot gets the
reporting episode and the 7-clean-in-30 stochastic label (`run_scored`), plus the D-2 diagnostics.

Determinism (A4): one process, torch 1 thread, CPU; `model.set_random_seed(seed)` seeds python / numpy / torch, the
action space and the 4 envs (seed + i at the first reset); stochastic evaluation laps use torch seed k inside a
context that restores the RNG. Remaining nondeterminism: none known on CPU (checked by running a job twice).
"""
from dataclasses import replace
import json
import math
import time
from pathlib import Path
import numpy as np
import gymnasium as gym
import torch as th

STATUSES = ('clean5', 'partial', 'undrivable', 'infeasible')


# --- pure helpers ----------------------------------------------------------------------------------------------
def label(n_flying, n_expected=5, feasible=True):
    """A8 status of a reporting episode with n_flying completed flying laps."""
    if not feasible:
        return 'infeasible'
    if n_flying >= n_expected:
        return 'clean5'
    return 'partial' if n_flying >= 1 else 'undrivable'


def j_of(flying):
    """J [s] = mean of the completed flying laps (NaN if none)."""
    return float(np.mean(flying)) if len(flying) else math.nan


def selection_key(ep):
    """Sort key (smaller = better) of a selection episode summary: more flying laps, lower mean, more distance."""
    m = ep['mean_flying_s']
    return (-ep['n_flying'], m if m == m else math.inf, -ep['distance_m'])


def pick(sel):
    """Index of the kept snapshot from a list of selection summaries (ordered by step; ties -> the later one)."""
    best = 0
    for i in range(1, len(sel)):
        if selection_key(sel[i]) <= selection_key(sel[best]):
            best = i
    return best


def eval_start_speed(qss, env_cfg, s0):
    """The env's evaluation start-speed rule (DrivingEnv._sample_start) at s0 with profile `qss`:
    f x min v_qss over [s0, s0 + f v_qss(s0) settle_s + margin], f = eval_speed_fraction."""
    f = env_cfg.eval_speed_fraction
    window = f * float(qss.speed(s0)) * env_cfg.settle_s + env_cfg.settle_window_margin_m
    return f * qss.min_speed(s0, window)


class StartOptions(gym.Wrapper):
    """Adds fixed reset options (start_s, start_speed) to every reset (flying_lap passes only 'evaluation')."""

    def __init__(self, env, **options):
        super().__init__(env)
        self.extra = options

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options={**(options or {}), **self.extra})


def episode_summary(rep, wall_s, n_laps):
    """JSON-ready summary of a LapReport (lap 1 = from the run-in; laps 2.. flying)."""
    times = [float(t) for t in rep.lap_times_s]
    flying = times[1:]
    tr = rep.trace
    return {'clean': bool(rep.clean), 'termination': rep.termination, 'truncation': rep.truncation,
            'lap_times_s': times, 'flying_s': flying, 'n_flying': len(flying), 'n_flying_expected': n_laps - 1,
            'mean_flying_s': j_of(flying), 'decisions': int(rep.decisions),
            'end_s_track': float(tr['s'][-1]) if len(tr['s']) else None,
            'end_lap_index': int(tr['lap_index'][-1]) if len(tr['lap_index']) else None,
            'distance_m': float(tr['progress_m'][-1]) if len(tr['progress_m']) else 0.,
            'sim_s': float(tr['time_s'][-1]) if len(tr['time_s']) else 0., 'wall_s': wall_s}


def policy_digest(policy):
    import hashlib
    h = hashlib.sha256()
    for k, v in policy.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def stochastic_laps(model, env, e):
    """Stochastic 1-lap episodes, seeds e.stochastic_seed0, +1, ...: exactly e.stochastic_laps of them (round 1), or
    (e.sto_until_clean > 0, round 2) until that many are clean or e.sto_max episodes were run."""
    sto, s = [], e.stochastic_seed0
    while True:
        if e.sto_until_clean > 0:
            if sum(x['clean'] for x in sto) >= e.sto_until_clean or len(sto) >= e.sto_max:
                break
        elif len(sto) >= e.stochastic_laps:
            break
        ep, _ = run_episode(model, env, deterministic=False, seed=s, n_laps=1)
        sto.append(dict(ep, seed=s))
        s += 1
    return sto


# --- the job -----------------------------------------------------------------------------------------------------
class Context:
    """Source driver, saved config, track, and common original-setup profile, table and evaluation starts."""

    def __init__(self, a2cfg, cache_dir):
        from ocd_lap.track import Track
        from ..driving.train_config import train_config_from_dict
        from ..driving import setups
        from ..driving.reference import ReferenceLine
        from .config import R5_MODEL_DIR
        from . import tables
        self.a2 = a2cfg
        if a2cfg.driver is None:
            config = json.loads((R5_MODEL_DIR / 'config.json').read_text())
            self.model_zip = R5_MODEL_DIR / 'checkpoints/last.zip'
        else:
            config, self.model_zip = a2cfg.driver.load_inputs()
        self.cfg = train_config_from_dict(config)
        self.track = Track(self.cfg.env.track)
        self.ref = ReferenceLine.for_track(self.track, self.cfg.env.reference)
        self.r5_setup = setups.get(self.cfg.env.setup)
        self.cache_dir = Path(cache_dir)
        self.qss_r5, self.table_r5 = tables.r5_tables(self.track, self.ref, self.cfg.env, self.r5_setup, cache_dir)
        L, e = float(self.track.length), a2cfg.eval
        self.report_start = {'start_s': (-self.cfg.env.eval_run_in_m) % L,
                             'start_speed': eval_start_speed(self.qss_r5, self.cfg.env, (-self.cfg.env.eval_run_in_m) % L)}
        self.select_start = {'start_s': (-e.select_run_in_m) % L,
                             'start_speed': eval_start_speed(self.qss_r5, self.cfg.env, (-e.select_run_in_m) % L)}

    def eval_env(self, setup, qss, table, laps, start):
        from ..driving.env import DrivingEnv
        env = DrivingEnv(replace(self.cfg.env, evaluation=True, eval_laps=laps), track=self.track, reference=self.ref,
                         qss=qss, corners=table, setup=setup)
        return StartOptions(env, **start)

    def eval_model(self):
        from ..driving.agent import StagedSAC
        return StagedSAC.load(str(self.model_zip), device='cpu', custom_objects={'buffer_size': 1})


def run_episode(model, env, *, deterministic, seed, n_laps):
    from ..driving.evaluate import flying_lap
    t = time.perf_counter()
    rep = flying_lap(model, env, deterministic=deterministic, seed=seed)
    return episode_summary(rep, time.perf_counter() - t, n_laps), rep


def finetune(ctx, setup, qss, table, seed, out, log):
    """Fine-tune the source driver on `setup` (A1-A3). Returns (snapshots {step: policy state_dict}, record)."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    from stable_baselines3.common.callbacks import BaseCallback
    from ..driving.env import DrivingEnv, TERMINAL_FAILURES
    from ..driving.agent import StagedSAC
    ft, cfg = ctx.a2.finetune, ctx.cfg
    vec = VecMonitor(DummyVecEnv([lambda: DrivingEnv(cfg.env, track=ctx.track, reference=ctx.ref, qss=qss,
                                                     corners=table, setup=setup) for _ in range(ft.n_envs)]))
    model = StagedSAC.load(str(ctx.model_zip), env=vec, device='cpu', custom_objects={'buffer_size': ft.buffer_size})
    checks = {'batch_size': (model.batch_size, ft.batch_size), 'gradient_steps': (model.gradient_steps, ft.gradient_steps),
              'gamma': (model.gamma, ft.gamma), 'n_steps': (model.replay_buffer.n_steps, ft.n_steps),
              'n_envs': (vec.num_envs, ft.n_envs), 'actor_lr': (model.actor_lr, ft.actor_lr), 'buffer_rows_x_envs': (model.replay_buffer.buffer_size * ft.n_envs,
                                                                          ft.buffer_size)}
    bad = {k: v for k, v in checks.items() if not (v[0] == v[1] or (k == 'buffer_rows_x_envs' and abs(v[0] - v[1]) < ft.n_envs))}
    if bad:
        raise ValueError(f'fine-tune protocol mismatch: {bad}')
    model.lr_scale = ft.lr_scale          # apply the same A2 multiplier to both checked learning rates
    model.min_train_transitions = ft.batch_size * ft.min_buffer_batches
    model.low_noise_envs = ()
    model.set_frozen(False, ft.freeze_alpha)
    rb = model.replay_buffer
    rb.stores_bonus = bool(cfg.env.corner_bonus.enabled)
    rb.crash_horizon = int(round(ft.crash_horizon_s / (0.002 * 10 * cfg.env.action_repeat)))
    rb.crash_factor = ft.crash_factor
    for e in vec.venv.envs:
        e.set_retry(ft.retry_starts)
    model.set_random_seed(int(seed))
    alpha0, steps0, upd0 = model.alpha, int(model.num_timesteps), int(model._n_updates)
    snaps, timing = {}, []
    stats = {'episodes': 0, 'terminal_failures': 0}
    failures = [] if ctx.a2.scoring is not None else None     # A3 D-2: training-episode failure positions

    class Snap(BaseCallback):
        def _on_training_start(self):
            self.t0 = time.perf_counter()

        def _on_step(self):
            n = self.model.num_timesteps - steps0
            for i, (info, done) in enumerate(zip(self.locals['infos'], self.locals['dones'])):
                if done:
                    stats['episodes'] += 1
                    stats['terminal_failures'] += int(info.get('termination') in TERMINAL_FAILURES)
                    if failures is not None and info.get('termination') in TERMINAL_FAILURES:
                        failures.append({'step': int(n), 'env': i, 'termination': info['termination'],
                                         's_track_m': float(info['s_track']), 'progress_m': float(info['progress_m'])})
            for c in ft.checkpoints:
                if n >= c and c not in snaps:
                    snaps[c] = {k: v.detach().clone() for k, v in self.model.policy.state_dict().items()}
                    th.save(snaps[c], out / f'policy_{c // 1000}k.pt')
                    rec = {'step': c, 'wall_s': time.perf_counter() - self.t0,
                           'grad_updates': int(self.model._n_updates) - upd0, 'alpha': self.model.alpha,
                           'policy_sha256': policy_digest(self.model.policy), **stats}
                    timing.append(rec)
                    log(f'snapshot {c}: {rec}')
            return True

    t = time.perf_counter()
    model.learn(total_timesteps=ft.total_steps, callback=Snap(), reset_num_timesteps=False, log_interval=None,
                progress_bar=False)
    record = {'wall_s': time.perf_counter() - t, 'alpha_start': alpha0, 'alpha_end': model.alpha,
              'alpha_frozen': ft.freeze_alpha, 'grad_updates': int(model._n_updates) - upd0,
              'env_steps': int(model.num_timesteps) - steps0, 'snapshots': timing, 'checks': {k: list(map(float, v)) for k, v in checks.items()},
              'lr_scale': model.lr_scale, 'actor_lr_base': model.actor_lr,
              'lr_effective': {'actor': [g['lr'] for g in model.actor.optimizer.param_groups][0],
                               'critic': [g['lr'] for g in model.critic.optimizer.param_groups][0]},
              'crash_horizon': rb.crash_horizon, 'crash_factor': rb.crash_factor,
              'min_train_transitions': model.min_train_transitions,
              'retry_on': [bool(e._retry_on) for e in vec.venv.envs], **stats}
    if failures is not None:
        record['training_failures'] = failures
    vec.close()
    return snaps, record


def run_job(spec, a2cfg, out, ctx=None, log=print):
    """Run job `spec` (dict from the job list) into folder `out`; returns the result dict (also result.json)."""
    from ..runs import write_json
    from . import setup_map, tables
    from .config import R5_MODEL_DIR
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    th.set_num_threads(a2cfg.finetune.torch_threads)
    t_job = time.perf_counter()
    ctx = ctx or Context(a2cfg, out.parent.parent / 'cache')
    setup = setup_map.setup_from_physical(spec['physical'], ctx.r5_setup, a2cfg.snap_rel_tol)
    p = setup_map.p_of(setup)
    res = {'job': spec['job_id'], 'group': spec['group'], 'name': spec['name'], 'seed': spec['seed'],
           'finetune': spec['finetune'], 'p_applied': p.tolist(), 'physical_applied': setup_map.physical_of(setup).tolist(),
           'setup': setup.to_dict(), 'critic': spec.get('critic')}
    if a2cfg.driver is not None:
        res['driver'] = a2cfg.to_dict()['driver']
    feas = setup_map.feasibility(p, setup, car=ctx.cfg.env.car, max_brake_torque_Nm=ctx.cfg.env.max_brake_torque_Nm)
    res['feasibility'] = feas
    diff, _ = setup_map.applied_diff(setup, ctx.r5_setup, car=ctx.cfg.env.car,
                                     max_brake_torque_Nm=ctx.cfg.env.max_brake_torque_Nm)
    res['applied_diff_vs_r5'] = {k: list(v) for k, v in diff.items()}
    if not feas['feasible']:
        res.update(status='infeasible', J=math.nan, wall_s=time.perf_counter() - t_job)
        write_json(out / 'result.json', res)
        return res
    qss, table, tinfo = tables.setup_tables(ctx.track, ctx.ref, ctx.cfg.env, setup, ctx.table_r5, ctx.cache_dir)
    tinfo['max_abs_dv_qss_path_mps'] = float(np.max(np.abs(qss.v - ctx.qss_r5.v)))
    res['tables'] = tinfo
    res['starts'] = {'report': ctx.report_start, 'select': ctx.select_start}
    e = a2cfg.eval
    if a2cfg.scoring is not None:
        return run_scored(spec, a2cfg, out, ctx, setup, qss, table, res, t_job, log)
    rep_env = ctx.eval_env(setup, qss, table, e.report_laps, ctx.report_start)
    sel_env = ctx.eval_env(setup, qss, table, e.select_laps, ctx.select_start)
    sto_env = ctx.eval_env(setup, qss, table, 1, ctx.report_start)
    em = ctx.eval_model()
    source_policy = {k: v.detach().clone() for k, v in em.policy.state_dict().items()}
    res['frozen_report'], _ = run_episode(em, rep_env, deterministic=True, seed=e.det_seed, n_laps=e.report_laps)
    log(f"frozen report: {res['frozen_report']['flying_s']} {res['frozen_report']['termination']}")
    cands = []
    if spec['finetune']:
        snaps, res['finetune_record'] = finetune(ctx, setup, qss, table, spec['seed'], out, log)
        for c in sorted(snaps):
            em.policy.load_state_dict(snaps[c])
            sel, _ = run_episode(em, sel_env, deterministic=True, seed=e.det_seed, n_laps=e.select_laps)
            rep, rp = run_episode(em, rep_env, deterministic=True, seed=e.det_seed, n_laps=e.report_laps)
            cands.append({'step': c, 'select': sel, 'report': rep, 'policy_sha256': policy_digest(em.policy),
                          'trace': rp.trace})
            log(f"{c}: select {sel['flying_s']} report {rep['flying_s']} {rep['termination']}")
    else:
        rep, rp = run_episode(em, rep_env, deterministic=True, seed=e.det_seed, n_laps=e.report_laps)
        cands.append({'step': 0, 'select': None, 'report': rep, 'policy_sha256': policy_digest(em.policy),
                      'trace': rp.trace})
    k = pick([c['select'] for c in cands]) if spec['finetune'] else 0
    kept = cands[k]
    em.policy.load_state_dict(snaps[kept['step']] if spec['finetune'] else source_policy)
    sto = stochastic_laps(em, sto_env, e)
    clean_laps = [x['lap_times_s'][0] for x in sto if x['clean']]
    rep = kept['report']
    tr = kept['trace']
    np.savez_compressed(out / 'report_trace.npz', **{k2: tr[k2] for k2 in ('s', 'speed', 'e', 'time_s', 'lap_index')},
                        actions=tr['actions'])
    res.update({
        'candidates': [{kk: vv for kk, vv in c.items() if kk != 'trace'} for c in cands],
        'kept_step': kept['step'], 'report': rep, 'stochastic': sto,
        'J': rep['mean_flying_s'], 'n_flying': rep['n_flying'], 'status': label(rep['n_flying'], e.report_laps - 1),
        'J_by_step': {str(c['step']): c['report']['mean_flying_s'] for c in cands},
        'n_flying_by_step': {str(c['step']): c['report']['n_flying'] for c in cands},
        'sto_clean': len(clean_laps), 'sto_n': len(sto),
        'sto_mean_clean_s': float(np.mean(clean_laps)) if clean_laps else math.nan,
        'sto_sd_clean_s': float(np.std(clean_laps, ddof=1)) if len(clean_laps) > 1 else math.nan,
        'qss_lap_s': tinfo['qss_lap_s'], 'line_qss_lap_s': tinfo['line_qss_lap_s'],
        'wall_s': time.perf_counter() - t_job})
    if a2cfg.driver is None:
        res['r5_model'] = R5_MODEL_DIR.name
    write_json(out / 'result.json', res)
    return res


# --- A3 S1: every snapshot scored (config.SnapshotScoring) ---------------------------------------------------------
TRACE_SAVE = ('s', 'speed', 'e', 'time_s', 'lap_index', 'track_position', 'track_width')


def window_stats(trace, window_m, half_width_m):
    """Per timed lap (trace lap_index >= 1) on window_m = (s0, s1) [m, Track.path s]: number of decisions, e [m] min /
    max / mean (+ = left of the line, env e_ref), speed [m/s] min / mean, edge margin [m] min
    ((1 - |track_position|) w / 2 - half car width, evaluate.edge_margin). A lap that never reaches the window is absent."""
    from ..driving.evaluate import edge_margin
    s, li = np.asarray(trace['s'], float), np.asarray(trace['lap_index'])
    out = []
    for lap in sorted(set(int(x) for x in li if x >= 1)):
        m = (li == lap) & (s >= window_m[0]) & (s <= window_m[1])
        if not m.any():
            continue
        e, v = np.asarray(trace['e'], float)[m], np.asarray(trace['speed'], float)[m]
        em = edge_margin(np.asarray(trace['track_position'], float)[m], np.asarray(trace['track_width'], float)[m],
                         half_width_m)
        out.append({'lap_index': lap, 'n': int(m.sum()), 'e_min_m': float(np.nanmin(e)), 'e_max_m': float(np.nanmax(e)),
                    'e_mean_m': float(np.nanmean(e)), 'speed_min_mps': float(np.nanmin(v)),
                    'speed_mean_mps': float(np.nanmean(v)), 'edge_margin_min_m': float(np.nanmin(em))})
    return out


def mean_actions(policy, obs):
    """Deterministic actions tanh(mu(obs)) (n, 3) of an SB3 SAC policy / actor on a fixed observation batch."""
    from ..driving.evaluate import actor_of
    actor = actor_of(policy)
    with th.no_grad():
        mean, _, _ = actor.get_action_dist_params(th.as_tensor(np.asarray(obs, np.float32), device=actor.device))
    return th.tanh(mean).cpu().numpy().astype(np.float64)


def action_drift(a, a0):
    """Drift of actions a (n, 3) from the source's a0 (n, 3): mean |da| per action dim, mean and max ||da||_2."""
    d = np.asarray(a, float) - np.asarray(a0, float)
    n = np.linalg.norm(d, axis=1)
    return {'mean_abs_per_dim': np.mean(np.abs(d), axis=0).tolist(), 'mean_l2': float(np.mean(n)),
            'max_l2': float(np.max(n))}


def drift_state_set(ctx, em, every):
    """Fixed state set (SnapshotScoring.drift_every): observations of the frozen source driver's det 1-lap episode on
    its own setup (ctx.r5_setup, ctx.qss_r5 / ctx.table_r5) from the reporting start; the same in every job. The lap
    must end 'lap_complete' (a crash would give a short set with the same digest in every job)."""
    import hashlib
    env = ctx.eval_env(ctx.r5_setup, ctx.qss_r5, ctx.table_r5, 1, ctx.report_start)
    ep, rp = run_episode(em, env, deterministic=True, seed=ctx.a2.eval.det_seed, n_laps=1)
    if ep['termination'] != 'lap_complete':
        raise ValueError(f"drift-state lap ended {ep['termination']} at s = {ep['end_s_track']} m, not lap_complete")
    obs = np.ascontiguousarray(rp.observations[::every], np.float32)
    s_obs = np.r_[np.nan, np.asarray(rp.trace['s'], float)][::every]   # observations[0] = the reset state
    return obs, {'n': int(len(obs)), 'every': int(every), 'source_decisions': int(rp.decisions),
                 'termination': ep['termination'], 's_m': [float(x) for x in s_obs],
                 'sha256': hashlib.sha256(obs.tobytes()).hexdigest()}


def run_scored(spec, a2cfg, out, ctx, setup, qss, table, res, t_job, log):
    """A3 S1 job body after the feasibility gate and tables (run_job): frozen report (logged extra), fine-tune (if any),
    then per snapshot: reporting episode + its trace and window stats, 7-clean-in-30 stochastic label, action drift."""
    from ..runs import write_json
    from .labels import label7, N_CLEAN, CAP
    e, sc = a2cfg.eval, a2cfg.scoring
    if (e.sto_until_clean, e.sto_max) != (N_CLEAN, CAP):
        raise ValueError(f'A3 scoring needs the {N_CLEAN}-clean-in-{CAP} label: eval has {e.sto_until_clean} / {e.sto_max}')
    rep_env = ctx.eval_env(setup, qss, table, e.report_laps, ctx.report_start)   # shared, as in the A2 path
    em = ctx.eval_model()
    source_policy = {k: v.detach().clone() for k, v in em.policy.state_dict().items()}
    obs, res['drift_states'] = drift_state_set(ctx, em, sc.drift_every)
    a0 = mean_actions(em.policy, obs)
    res['frozen_report'], _ = run_episode(em, rep_env, deterministic=True, seed=e.det_seed, n_laps=e.report_laps)
    log(f"frozen report: {res['frozen_report']['flying_s']} {res['frozen_report']['termination']}")
    if spec['finetune']:
        snaps, res['finetune_record'] = finetune(ctx, setup, qss, table, spec['seed'], out, log)
    else:
        snaps = {0: source_policy}
    scored = []
    for c in sorted(snaps):
        em.policy.load_state_dict(snaps[c])
        rep, rp = run_episode(em, rep_env, deterministic=True, seed=e.det_seed, n_laps=e.report_laps)
        tf = f'report_trace_{c // 1000}k.npz'
        np.savez_compressed(out / tf, **{k: rp.trace[k] for k in TRACE_SAVE}, actions=rp.trace['actions'])
        sto = stochastic_laps(em, ctx.eval_env(setup, qss, table, 1, ctx.report_start), e)   # fresh env per
        lab = label7(sto)                                       # snapshot, as the A2 kept snapshot and D-1 rescoring
        scored.append({'step': c, 'policy_sha256': policy_digest(em.policy), 'report': rep, 'trace_file': tf,
                       'window': window_stats(rp.trace, sc.window_m, ctx.cfg.eval.car_half_width_m),
                       'drift': action_drift(mean_actions(em.policy, obs), a0), 'stochastic': sto, 'label': lab})
        log(f"{c}: report {rep['flying_s']} {rep['termination']}; label {lab['n_clean']} clean in {lab['attempts']} "
            f"mean7 {lab['mean7_s']}")
    res.update({
        'protocol': 'a3-s1', 'snapshots': scored, 'status': 'scored', 'J': math.nan,
        'J_by_step': {str(x['step']): x['report']['mean_flying_s'] for x in scored},
        'n_flying_by_step': {str(x['step']): x['report']['n_flying'] for x in scored},
        'label_by_step': {str(x['step']): x['label']['mean7_s'] for x in scored},
        'qss_lap_s': res['tables']['qss_lap_s'], 'line_qss_lap_s': res['tables']['line_qss_lap_s'],
        'wall_s': time.perf_counter() - t_job})
    write_json(out / 'result.json', res)
    return res
