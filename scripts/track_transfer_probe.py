#!/usr/bin/env python3
"""Track-transfer probe: how well a trained driver (default R6b) drives another OCD track zero-shot, and what a short
fine-tune there costs. Measurement only; no long run (Monza probe, 27 Nov 2026).

    export PYTHONPATH=/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-f1:. OMP_NUM_THREADS=1
    .venv/bin/python scripts/track_transfer_probe.py build --track Monza                 # ~2 min
    .venv/bin/python scripts/track_transfer_probe.py zeroshot --track Monza              # ~1 min
    .venv/bin/python scripts/track_transfer_probe.py zeroshot --track Catalunya          # control (R6b's own track)
    .venv/bin/python scripts/track_transfer_probe.py finetune --track Monza --tag lr1 --lr-scale 1

build     what the driver needs on the new track, written under --out (never data/): xi_ref = the iterated-QP
          minimum-curvature line with the source line's width allowance (scripts/sha_line_setup.min_curv_line, the
          call that made docs/results/bcn_line_setup/line_iqp_w3.csv), its footprint fit / clearance
          (sha_line_setup.footprint_check, the car's footprint), the QSS profile of the driver's setup on Track.path
          (qss_profile.load_or_build), the corner table on the line (corners.load_or_build: windows, apexes, QSS on
          the line = speed-potential and exit-speed targets) and the settle check of the env's start rule every
          --step m (check_line_starts.settle_check) plus the evaluation start.
zeroshot  the frozen driver, no training: one deterministic episode of --det-laps laps from the env's evaluation start
          (200 m run-in at 0.5 x v_qss; laps 2.. are flying), --sto stochastic 1-lap episodes (torch seeds 0..n-1)
          from the same start (the A2 / A3 stochastic-lap protocol; lap 1 includes the run-in acceleration) and one
          deterministic episode per corner unit from --corner-lead m before its window (which corners it takes when not
          already lost at an earlier one). --checkpoint evaluates another zip (e.g. a fine-tune snapshot) the same way.
finetune  SAC from the driver checkpoint on the new track with the driver's training settings (4 subprocess envs,
          UTD 0.5, batch 512, n-step 3, gamma 0.992, crash retries + crash emphasis on, alpha learned), an EMPTY
          replay buffer (no update before 10 x 512 transitions, the train.py resume rule), lr = base lr x --lr-scale
          (actor 1e-4, critic 3e-4 at scale 1; R6b itself trained at scale 0.01), evaluation (as zeroshot, --eval-sto
          stochastic laps) at step 0 and every --eval-every env steps, stop at --steps or --max-wall-h.

Env transfer (transfer_env_config): only the track, xi_ref and the manual apex split points change. The driver's
reward weights (line k sized on Barcelona's corner windows, exit-speed k per metre, speed potential, penalties),
observation layout / scales, setup, car, brakes and the training aids stay as in the driver's config.json. Manual
split points (DECISIONS #33, Barcelona T2 at 930 m) are track-specific and are dropped: every unit splits at its last
apex. Units: env steps = decisions at 25 Hz summed over the envs (SB3 num_timesteps); s = Track.path arc length [m].
Determinism: torch 1 thread on CPU, model.set_random_seed(seed) (python / numpy / torch, env i seeded seed + i);
evaluation episodes use their own envs and restore the torch RNG. No known nondeterminism on CPU.
"""
import argparse
from dataclasses import replace
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

DRIVER_RUN = ROOT / 'runs/mac/D2/bcn_f1_r6b/seed0'
DRIVER_CKPT = 'checkpoints/best_aided.zip'
DRIVER_SHA = 'a57d0136aa1a7a7fcafeee7f7e9375fcc7797a8ce088088b0b9ad5152bb69654'   # A3 driver (memory a3 notes)
OUT_ROOT = ROOT / 'runs/monza_probe'
SOURCE_LINE_WIDTH_M = 3.0          # R6b's xi_ref = IQP w3.0 (LINE_BCN_IQP_W3)
MIN_BATCHES = 10                   # train.py resume_empty_buffer_min_batches: no update before 10 x batch transitions


# --- pure helpers (tests/test_track_transfer_probe.py) ---------------------------------------------------------
def line_reference(out, track_name, width_m):
    """('csv:<repo-relative path>', absolute path) of the probe's xi_ref CSV for track_name."""
    p = Path(out) / f'line_{track_name}_iqp_w{width_m:g}.csv'
    rel = p.resolve().relative_to(ROOT)
    return f'csv:{rel.as_posix()}', p


def transfer_env_config(env_cfg, track_name, reference):
    """(EnvConfig on `track_name` with xi_ref `reference`, list of changed fields). Same track: unchanged, []."""
    if track_name == env_cfg.track:
        return env_cfg, []
    rw = env_cfg.reward
    changes = [f'track {env_cfg.track} -> {track_name}', f'reference {env_cfg.reference} -> {reference}']
    if rw.split_units:
        changes.append(f'reward.split_units {tuple(rw.split_units)} / split_at_m {tuple(rw.split_at_m)} -> () '
                       '(track-specific manual apex split points dropped: last apex of every unit)')
    cfg = replace(env_cfg, track=track_name, reference=reference,
                  reward=replace(rw, split_units=(), split_at_m=()))
    return cfg, changes


def failure_site(s, units, length):
    """Where Track.path station s [m] lies relative to the corner units (dicts with name, start_m, exit_m, apexes_m;
    windows may wrap through 0): inside a window -> {where: name, in_window, m_from_start, m_from_last_apex (+ =
    after it)}; else {where: 'after <name>', m_after_exit, m_to_next_start} of the unit whose exit precedes s."""
    s, L = float(s) % length, float(length)
    for u in units:
        d = (s - u['start_m']) % L
        if d <= (u['exit_m'] - u['start_m']) % L:
            a = (u['apexes_m'][-1] - u['start_m']) % L
            return {'s_m': s, 'where': u['name'], 'in_window': True, 'm_from_start': d, 'm_from_last_apex': d - a}
    prev = min(units, key=lambda u: (s - u['exit_m']) % L)
    nxt = min(units, key=lambda u: (u['start_m'] - s) % L)
    return {'s_m': s, 'where': f"after {prev['name']}", 'in_window': False, 'm_after_exit': (s - prev['exit_m']) % L,
            'next': nxt['name'], 'm_to_next_start': (nxt['start_m'] - s) % L}


def sto_summary(eps):
    """Clean count / rate and clean-lap stats [s] of stochastic 1-lap episode summaries (episode_summary dicts)."""
    laps = [e['lap_times_s'][0] for e in eps if e['clean']]
    return {'n': len(eps), 'clean': len(laps), 'clean_rate': len(laps) / len(eps) if eps else math.nan,
            'mean_clean_s': float(np.mean(laps)) if laps else math.nan,
            'sd_clean_s': float(np.std(laps, ddof=1)) if len(laps) > 1 else math.nan,
            'min_clean_s': float(np.min(laps)) if laps else math.nan,
            'mean7_s': float(np.mean(laps[:7])) if len(laps) >= 7 else math.nan,
            'fail_where': [e['fail']['where'] for e in eps if e.get('fail')]}


def rates(env_steps, grad_updates, wall_s):
    """Throughput: env steps / s, grad updates / s and wall [s] per 100k env steps."""
    return {'env_steps_per_s': env_steps / wall_s, 'grad_updates_per_s': grad_updates / wall_s,
            'wall_s_per_100k': 1e5 * wall_s / env_steps}


# --- context ---------------------------------------------------------------------------------------------------
class Context:
    """Driver config + checkpoint and the track-side tables of `track_name` (built by `build` for a new track; the
    driver's own data/ caches for its own track)."""

    def __init__(self, track_name, out, width_m=SOURCE_LINE_WIDTH_M, driver_run=DRIVER_RUN, ckpt=DRIVER_CKPT,
                 build_missing=False):
        from ocd_lap.track import Track
        from rlsetup.driving.train_config import train_config_from_dict
        from rlsetup.driving.reference import ReferenceLine
        from rlsetup.driving import qss_profile, corners
        from rlsetup.provenance import sha256_file
        self.driver_run, self.ckpt = Path(driver_run), Path(driver_run) / ckpt
        self.ckpt_sha = sha256_file(self.ckpt)
        if Path(driver_run) == DRIVER_RUN and ckpt == DRIVER_CKPT and self.ckpt_sha != DRIVER_SHA:
            raise ValueError(f'{self.ckpt}: sha256 {self.ckpt_sha} != the A3 R6b driver {DRIVER_SHA}')
        self.config_json = json.loads((self.driver_run / 'config.json').read_text())
        self.train_cfg = train_config_from_dict(self.config_json)
        src = self.train_cfg.env
        self.out = Path(out)
        self.track = Track(track_name)
        if track_name == src.track:
            self.env_cfg, self.changes = src, []
            self.ref = ReferenceLine.for_track(self.track, src.reference)
            self.qss = qss_profile.for_env(self.track, src)
            self.table = corners.for_env(self.track, src, self.qss, self.ref)
            self.qss_path = self.table_path = None          # the driver's own data/ caches (keys checked)
        else:
            reference, line_path = line_reference(self.out, track_name, width_m)
            if not line_path.exists():
                raise FileNotFoundError(f'{line_path} missing: run `build --track {track_name}` first')
            self.env_cfg, self.changes = transfer_env_config(src, track_name, reference)
            self.ref = ReferenceLine.for_track(self.track, reference)
            self.qss_path = self.out / qss_profile.default_path(track_name, src.setup, car=src.car, ers=src.ers,
                                                                brake_torque_Nm=src.max_brake_torque_Nm).name
            if not (self.qss_path.exists() or build_missing):
                raise FileNotFoundError(f'{self.qss_path} missing: run `build --track {track_name}` first')
            self.qss = qss_profile.load_or_build(self.track, self.qss_path, car=src.car, ers=src.ers, setup=src.setup,
                                                 brake_torque_Nm=src.max_brake_torque_Nm)
            self.table_path = self.out / f'corner_table_{track_name}.json'
            self.table = corners.load_or_build(self.track, self.ref, self.qss, self.env_cfg, path=self.table_path)

    def env(self, **kw):
        from rlsetup.driving.env import DrivingEnv
        return DrivingEnv(replace(self.env_cfg, **kw), track=self.track, reference=self.ref, qss=self.qss,
                          corners=self.table)

    def meta(self):
        return {'track': self.track.name, 'driver_run': str(self.driver_run), 'checkpoint': str(self.ckpt),
                'checkpoint_sha256': self.ckpt_sha, 'env_changes_vs_driver': self.changes,
                'reference': self.env_cfg.reference, 'reference_digest': self.ref.digest,
                'reference_length_m': self.ref.length, 'qss_profile': str(self.qss_path or 'data/ (driver cache)'),
                'qss_lap_path_s': float(self.qss.lap_time_s), 'qss_lap_line_s': float(self.table.lap_time_s),
                'corner_table': str(self.table_path or 'data/ (driver cache)'), 'corner_key': self.table.meta.get('key'),
                'units': [{k: u[k] for k in ('name', 'start_m', 'apexes_m', 'exit_m', 'v_apex', 'v_qss_exit')}
                          for u in self.table.units]}

    def load_model(self, **kw):
        from rlsetup.driving.agent import StagedSAC
        return StagedSAC.load(str(self.ckpt), device='cpu', **kw)


# --- evaluation ------------------------------------------------------------------------------------------------
def episode_summary(rep, wall_s, units, length):
    """JSON-ready summary of a LapReport (lap 1 from the run-in, laps 2.. flying) + failure site."""
    times = [float(t) for t in rep.lap_times_s]
    tr = rep.trace
    end_s = float(tr['s'][-1]) if len(tr['s']) else None
    out = {'clean': bool(rep.clean), 'termination': rep.termination, 'truncation': rep.truncation,
           'lap_times_s': times, 'flying_s': times[1:], 'n_flying': max(0, len(times) - 1),
           'mean_flying_s': float(np.mean(times[1:])) if len(times) > 1 else math.nan,
           'decisions': int(rep.decisions), 'end_s_track': end_s,
           'end_lap_index': int(tr['lap_index'][-1]) if len(tr['lap_index']) else None,
           'distance_m': float(tr['progress_m'][-1]) if len(tr['progress_m']) else 0.,
           'end_speed_mps': float(tr['speed'][-1]) if len(tr['speed']) else None,
           'end_e_m': float(tr['e'][-1]) if len(tr['e']) else None,
           'top_speed_mps': float(np.nanmax(tr['speed'])) if len(tr['speed']) else None, 'wall_s': wall_s}
    if rep.termination not in (None, 'lap_complete') and end_s is not None:
        out['fail'] = failure_site(end_s, units, length)
    return out


def unit_breakdown(rep, table, lap, decision_dt):
    """Per corner unit on timed lap `lap` of a trace: min speed vs the QSS apex speed (line profile) and the time in the
    window vs the QSS time over the same Track.path span (evaluate.span_qss_time)."""
    from rlsetup.driving.evaluate import span_qss_time
    s, li, v = (np.asarray(rep.trace[k], float) for k in ('s', 'lap_index', 'speed'))
    out = []
    for k, u in enumerate(table.units):
        m = (li == lap) & np.array([table.in_window(x, k) for x in s])
        if not m.any():
            continue
        out.append({'unit': u['name'], 'start_m': u['start_m'], 'exit_m': u['exit_m'],
                    'v_min_mps': float(v[m].min()), 'v_qss_apex_min_mps': float(min(u['v_apex'])),
                    'time_s': float(m.sum() * decision_dt),
                    'qss_time_s': span_qss_time(table, u['start_m'], u['exit_m'])})
    return out


def evaluate(model, ctx, det_laps, n_sto, log=print):
    """Deterministic det_laps-lap episode + n_sto stochastic 1-lap episodes; (summary dict, det LapReport)."""
    from rlsetup.driving.evaluate import flying_lap
    units, L = ctx.table.units, float(ctx.track.length)
    det_env, sto_env = ctx.env(evaluation=True, eval_laps=det_laps), ctx.env(evaluation=True, eval_laps=1)
    t = time.perf_counter()
    rep = flying_lap(model, det_env, deterministic=True, seed=0)
    det = episode_summary(rep, time.perf_counter() - t, units, L)
    if det['n_flying']:
        det['units_lap2'] = unit_breakdown(rep, ctx.table, 2, det_env.decision_dt)
    log(f"  det: {det['n_flying']}/{det_laps - 1} flying {[round(x, 2) for x in det['flying_s']]} "
        f"lap1 {det['lap_times_s'][:1]} end {det['termination']} {det.get('fail', {}).get('where', '')} "
        f"top {det['top_speed_mps']:.1f} m/s")
    sto = []
    for seed in range(n_sto):
        t = time.perf_counter()
        r = flying_lap(model, sto_env, deterministic=False, seed=seed)
        sto.append(dict(episode_summary(r, time.perf_counter() - t, units, L), seed=seed))
    summ = sto_summary(sto)
    log(f"  sto: {summ['clean']}/{summ['n']} clean, mean {summ['mean_clean_s']:.2f} sd {summ['sd_clean_s']:.2f} "
        f"min {summ['min_clean_s']:.2f}; fails {summ['fail_where']}")
    return {'det': det, 'sto': sto, 'sto_summary': summ}, rep


def corner_starts(model, ctx, lead_m, log=print):
    """Per-corner zero-shot check: for every corner unit a deterministic 1-lap episode starting lead_m before its
    window start (the evaluation settle rule there: 0.5 x min v_qss); passed = the car got beyond the unit's exit. Shows
    which corners the driver takes when it is not already lost at an earlier one."""
    import gymnasium as gym
    from rlsetup.driving.evaluate import flying_lap

    class Start(gym.Wrapper):
        def reset(self, *, seed=None, options=None):
            return self.env.reset(seed=seed, options={**(options or {}), 'start_s': self.s0})

    L, out = float(ctx.track.length), []
    env = Start(ctx.env(evaluation=True, eval_laps=1))
    for u in ctx.table.units:
        env.s0 = (u['start_m'] - lead_m) % L
        rep = flying_lap(model, env, deterministic=True, seed=0)
        ep = episode_summary(rep, 0., ctx.table.units, L)
        need = (u['exit_m'] - env.s0) % L
        out.append({'unit': u['name'], 'start_s': env.s0, 'passed': ep['distance_m'] > need,
                    'distance_m': ep['distance_m'], 'termination': ep['termination'], 'fail': ep.get('fail')})
    log('  corners: ' + ', '.join(f"{c['unit']} {'ok' if c['passed'] else 'OFF'}"
                                  f"{'' if c['passed'] or not c['fail'] else ' @' + str(round(c['fail']['s_m']))}"
                                  f"{' (then ' + c['fail']['where'] + ')' if c['passed'] and c['fail'] else ''}"
                                  for c in out))
    return out


def save_trace(rep, path):
    np.savez_compressed(path, **{k: rep.trace[k] for k in ('s', 'x', 'y', 'speed', 'e', 'time_s', 'lap_index',
                                                            'track_position', 'track_width')},
                        actions=rep.trace['actions'])


# --- commands --------------------------------------------------------------------------------------------------
def cmd_build(a):
    import sha_line_setup as sls
    from ocd_lap import cars
    from ocd_lap.track import Track
    from rlsetup.driving.train_config import train_config_from_dict
    from rlsetup.provenance import run_provenance
    from rlsetup.runs import write_json
    from check_line_starts import settle_check
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = train_config_from_dict(json.loads((Path(a.driver_run) / 'config.json').read_text())).env
    track = Track(a.track)
    t = time.perf_counter()
    line = sls.min_curv_line(a.width, track, iterate=True)
    t_line = time.perf_counter() - t
    _, line_path = line_reference(out, a.track, a.width)
    np.savetxt(line_path, line[:-1, 1:], delimiter=',', header='x_m,y_m', fmt='%.6f')
    fp = sls.footprint_check(line, track, cars.get(src.car).footprint)
    res = {'track': a.track, 'line': {'width_allowance_m': a.width, 'method': 'IQP min curvature (sha_line_setup)',
                                      'csv': str(line_path), 'wall_s': t_line, **sls.curvature_stats(line), **fp}}
    print(f"line IQP w{a.width:g}: L {line[-1, 0]:.1f} m, fit {fp['fit_fraction'] * 100:.2f} %, min clearance "
          f"{fp['min_clearance_m']:+.3f} m ({t_line:.0f} s)")
    ctx = Context(a.track, out, a.width, a.driver_run, build_missing=True)
    res['context'] = ctx.meta()
    print(f"QSS on Track.path {ctx.qss.lap_time_s:.3f} s, on the line {ctx.table.lap_time_s:.3f} s; "
          f"{len(ctx.table.units)} corner units; v_qss {ctx.qss.v.min():.1f}-{ctx.qss.v.max():.1f} m/s")
    env = ctx.env()
    t = time.perf_counter()
    rows = settle_check(env, a.step, a.fractions)
    bad = [r for r in rows if not r['ok']]
    ok = [r for r in rows if r['ok']]
    res['settle'] = {'step_m': a.step, 'fractions': a.fractions, 'starts': len(rows), 'failures': len(bad),
                     'failed': bad, 'max_abs_e_ref_at_handover_m': max(abs(r['e_ref']) for r in ok) if ok else None,
                     'max_abs_track_position': max(abs(r['track_position']) for r in ok) if ok else None,
                     'wall_s': time.perf_counter() - t}
    _, info = ctx.env(evaluation=True).reset(seed=0)
    res['eval_start'] = {'s0': info['start']['s0'], 'v0': info['start']['v0'], 'e_ref': info['e_ref']}
    print(f"settle: {len(ok)}/{len(rows)} starts on track; eval start s0 {info['start']['s0']:.1f} m "
          f"v0 {info['start']['v0']:.2f} m/s")
    for r in bad:
        print(f"  FAIL s0 {r['s0']:.0f} m f {r['f']}: {r['error']}")
    res['provenance'] = run_provenance(a.track)
    write_json(out / f'build_{a.track}.json', res)


def cmd_zeroshot(a):
    from rlsetup.provenance import run_provenance
    from rlsetup.runs import write_json
    import torch as th
    th.set_num_threads(1)
    from rlsetup.driving.agent import StagedSAC
    from rlsetup.provenance import sha256_file
    ctx = Context(a.track, a.out, a.width, a.driver_run)
    if a.checkpoint is None:
        model, ckpt = ctx.load_model(custom_objects={'buffer_size': 1}), {'path': str(ctx.ckpt), 'sha256': ctx.ckpt_sha}
    else:      # e.g. a fine-tune snapshot (finetune_*/step_<k>k.zip)
        model = StagedSAC.load(a.checkpoint, device='cpu', custom_objects={'buffer_size': 1})
        ckpt = {'path': str(Path(a.checkpoint).resolve()), 'sha256': sha256_file(a.checkpoint)}
    print(f'zero-shot {a.track}: QSS path {ctx.qss.lap_time_s:.2f} s, line {ctx.table.lap_time_s:.2f} s; {ckpt["path"]}')
    t = time.perf_counter()
    res, rep = evaluate(model, ctx, a.det_laps, a.sto)
    res['corner_starts'] = corner_starts(model, ctx, a.corner_lead)
    out = Path(a.out) / (f'zeroshot_{a.track}' + (f'_{a.tag}' if a.tag else ''))
    out.mkdir(parents=True, exist_ok=True)
    save_trace(rep, out / 'det_trace.npz')
    write_json(out / 'result.json', {**res, 'context': ctx.meta(), 'evaluated_checkpoint': ckpt, 'det_laps': a.det_laps,
                                     'n_sto': a.sto, 'corner_lead_m': a.corner_lead, 'wall_s': time.perf_counter() - t,
                                     'provenance': run_provenance(a.track)})
    print(f'-> {out}')


def cmd_finetune(a):
    import torch as th
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from rlsetup.driving.vec import build_vec_env
    from rlsetup.driving.env import TERMINAL_FAILURES
    from rlsetup.driving.callbacks import RetryCallback, CrashEmphasisCallback
    from rlsetup.provenance import run_provenance
    from rlsetup.runs import write_json, append_jsonl
    th.set_num_threads(1)
    ctx = Context(a.track, a.out, a.width, a.driver_run)
    tc = ctx.train_cfg
    out = Path(a.out) / f'finetune_{a.track}_{a.tag}'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    status = json.loads((ctx.driver_run / 'status.json').read_text())
    vec = build_vec_env(ctx.env_cfg, tc.n_envs, ctx.track, ctx.qss, start_method=tc.vec_start_method,
                        corners=ctx.table)
    model = ctx.load_model(env=vec, custom_objects={'buffer_size': tc.agent.buffer_size})
    offset = int(status.get('lifetime_steps_offset') or 0) + int(model.num_timesteps) if tc.lifetime_schedules else 0
    model.lr_scale = float(a.lr_scale)
    model.min_train_transitions = tc.agent.batch_size * MIN_BATCHES
    model.low_noise_envs = ()
    model.set_frozen(False, a.freeze_alpha)
    model.tensorboard_log = None
    model.set_logger(configure(None, []))           # values readable in name_to_value, nothing written
    model.replay_buffer.stores_bonus = bool(ctx.env_cfg.corner_bonus.enabled)
    model._last_obs = None                          # = SB3 load(env=, force_reset=True): learn() resets the seeded envs
    model.set_random_seed(a.seed)
    checks = {'batch_size': model.batch_size, 'gradient_steps': model.gradient_steps, 'gamma': model.gamma,
              'n_steps': model.replay_buffer.n_steps, 'n_envs': vec.num_envs, 'actor_lr_base': model.actor_lr,
              'critic_lr_base': model.learning_rate, 'buffer_rows': model.replay_buffer.buffer_size,
              'buffer_transitions_at_start': model.buffer_transitions(), 'alpha_start': model.alpha,
              'target_entropy': float(model.target_entropy), 'lifetime_offset': offset, 'lr_scale': model.lr_scale,
              'effective_lr': {'actor': model.actor_lr * model.lr_scale, 'critic': model.learning_rate * model.lr_scale},
              'alpha_frozen': a.freeze_alpha, 'min_train_transitions': model.min_train_transitions}
    cfg_out = {'args': vars(a), 'checks': checks, 'context': ctx.meta(), 'env_config': ctx.env_cfg.to_dict(),
               'driver_train_config': ctx.config_json, 'provenance': run_provenance(a.track)}
    write_json(out / 'config.json', cfg_out)
    print(json.dumps(checks, default=str))
    steps0, upd0 = int(model.num_timesteps), int(model._n_updates)
    curve = out / 'curve.jsonl'
    win = {'episodes': 0, 'terminal_failures': 0, 'fail_where': {}}

    def do_eval(n, train_wall, eval_wall):
        print(f'eval @ {n} env steps (train wall {train_wall:.0f} s)', flush=True)
        t = time.perf_counter()
        r, rep = evaluate(model, ctx, a.det_laps, a.eval_sto)
        save_trace(rep, out / f'det_trace_{n // 1000}k.npz')
        model.save(out / f'step_{n // 1000}k.zip')
        nv = model.logger.name_to_value
        rec = {'step': n, 'grad_updates': int(model._n_updates) - upd0, 'train_wall_s': train_wall,
               'eval_wall_s_before': eval_wall, 'alpha': float(model.alpha),
               'critic_loss': nv.get('train/critic_loss'), 'actor_loss': nv.get('train/actor_loss'),
               'buffer_transitions': model.buffer_transitions(), 'train_window': dict(win), **r}
        append_jsonl(curve, rec)
        win.update(episodes=0, terminal_failures=0, fail_where={})
        return time.perf_counter() - t

    class Probe(BaseCallback):
        def _on_training_start(self):
            self.t0, self.eval_wall, self.next_eval = time.perf_counter(), 0., a.eval_every
            self.eval_wall += do_eval(0, 0., 0.)

        def _on_step(self):
            n = self.model.num_timesteps - steps0
            for info, done in zip(self.locals['infos'], self.locals['dones']):
                if done:
                    win['episodes'] += 1
                    if info.get('termination') in TERMINAL_FAILURES:
                        win['terminal_failures'] += 1
                        w = failure_site(info['s_track'], ctx.table.units, ctx.track.length)['where']
                        win['fail_where'][w] = win['fail_where'].get(w, 0) + 1
            train_wall = time.perf_counter() - self.t0 - self.eval_wall
            if n >= self.next_eval:
                self.eval_wall += do_eval(n, train_wall, self.eval_wall)
                self.next_eval += a.eval_every
            if train_wall + self.eval_wall > a.max_wall_h * 3600.:
                print(f'wall cap {a.max_wall_h} h reached at {n} env steps')
                return False
            return True

    probe = Probe()
    cbs = [probe]
    if ctx.env_cfg.retry.enabled:
        cbs.append(RetryCallback(ctx.env_cfg.retry.start_step, offset))
    if tc.crash_emphasis.enabled:
        cbs.append(CrashEmphasisCallback(tc.crash_emphasis, offset))
    t = time.perf_counter()
    model.learn(total_timesteps=a.steps, callback=cbs, reset_num_timesteps=False, log_interval=None,
                progress_bar=False)
    wall = time.perf_counter() - t
    n, upd = int(model.num_timesteps) - steps0, int(model._n_updates) - upd0
    train_wall = wall - probe.eval_wall
    summary = {'env_steps': n, 'grad_updates': upd, 'wall_s': wall, 'eval_wall_s': probe.eval_wall,
               'train_wall_s': train_wall, 'rates_train_only': rates(n, upd, train_wall),
               'rates_incl_eval': rates(n, upd, wall), 'alpha_end': float(model.alpha),
               'retry_on': [bool(x) for x in vec.get_attr('_retry_on')],
               'crash_factor': float(getattr(model.replay_buffer, 'crash_factor', 1.)),
               'crash_horizon': int(getattr(model.replay_buffer, 'crash_horizon', 0))}
    write_json(out / 'summary.json', summary)
    vec.close()
    print(json.dumps(summary, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('build', 'zeroshot', 'finetune'):
        p = sub.add_parser(name)
        p.add_argument('--track', required=True, help='racetrack-database / OCD track name')
        p.add_argument('--out', default=str(OUT_ROOT))
        p.add_argument('--width', type=float, default=SOURCE_LINE_WIDTH_M, help='IQP width allowance of xi_ref [m]')
        p.add_argument('--driver-run', default=str(DRIVER_RUN))
        if name == 'build':
            p.add_argument('--step', type=float, default=100., help='settle-check start spacing [m]')
            p.add_argument('--fractions', type=float, nargs='+', default=[.3, .5, .7])
        else:
            p.add_argument('--det-laps', type=int, default=6, help='laps of the deterministic episode (2.. flying)')
        if name == 'zeroshot':
            p.add_argument('--sto', type=int, default=20, help='stochastic 1-lap attempts')
            p.add_argument('--checkpoint', default=None, help='evaluate this zip instead of the driver checkpoint')
            p.add_argument('--tag', default='', help='output folder suffix (zeroshot_<track>_<tag>)')
            p.add_argument('--corner-lead', type=float, default=300., help='per-corner starts: m before the window')
        if name == 'finetune':
            p.add_argument('--tag', required=True)
            p.add_argument('--steps', type=int, default=100_000)
            p.add_argument('--eval-every', type=int, default=25_000)
            p.add_argument('--eval-sto', type=int, default=10)
            p.add_argument('--lr-scale', type=float, default=1.)
            p.add_argument('--freeze-alpha', action='store_true')
            p.add_argument('--seed', type=int, default=0)
            p.add_argument('--max-wall-h', type=float, default=1.)
    a = ap.parse_args(argv)
    {'build': cmd_build, 'zeroshot': cmd_zeroshot, 'finetune': cmd_finetune}[a.cmd](a)


if __name__ == '__main__':
    main()
