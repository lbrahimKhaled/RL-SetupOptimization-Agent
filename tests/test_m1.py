"""M1 Monza driver (docs/specs/MONZA_driver_m1.md): presets, cross-track warm start, best rule, second evaluation set,
stop rules E1 / E2, start checks, checkpoint_interval None, evaluation fields, resume refusal after a stop rule.
Fast (numpy-only TinyEnv models, fake records); the real Monza / Barcelona pieces are exercised by the smoke run."""
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch as th
from stable_baselines3.common.vec_env import DummyVecEnv
from rlsetup import runs
from rlsetup.driving import callbacks as C
from rlsetup.driving.agent import build_model, warm_start, transfer_env_diffs, InitMismatch
from rlsetup.driving.config import EnvConfig
from rlsetup.driving.evaluate import transfer_fields, failure_site
from rlsetup.driving.train_config import (PRESETS, BestRuleConfig, EscalateConfig, SecondEvalConfig, TrainConfig,
                                          WarmStartConfig, LINE_MONZA_IQP_W3, R6B_BEST_AIDED_SHA256, apply_overrides,
                                          config_json, train_config_from_dict)
from sb3_helpers import TinyEnv, tiny_cfg, make_model

ROOT = Path(__file__).resolve().parents[1]
R6B = ROOT / 'runs/mac/D2/bcn_f1_r6b/seed0'
ALLOWED = {'track', 'reference', 'reward.split_units', 'reward.split_at_m', 'retry.start_step', 'eval_laps'}


# --- presets ---------------------------------------------------------------------------------------------------
def test_m1_preset_settings():
    c, r6 = PRESETS['monza_f1_m1'](), PRESETS['bcn_f1_r6']()
    assert train_config_from_dict(json.loads(config_json(c))) == c
    diffs, bad = transfer_env_diffs(r6.env.to_dict(), c.env.to_dict(), c.warm.transfer_env_diffs)
    assert not bad and {k for k, _, _ in diffs} == ALLOWED
    assert (c.env.track, c.env.reference, c.env.eval_laps) == ('Monza', LINE_MONZA_IQP_W3, 6)
    assert c.env.reward.split_units == () and c.env.reward.split_at_m == () and c.env.retry.start_step == 0
    assert c.env.reward == dataclasses.replace(r6.env.reward, split_units=(), split_at_m=())   # weights per metre
    w = c.warm
    assert (c.agent.init_mode, w.transfer, w.init_sha256, w.init_buffer) == ('warm', True, R6B_BEST_AIDED_SHA256, None)
    assert c.init_from.endswith('runs/mac/D2/bcn_f1_r6b/seed0/checkpoints/best_aided.zip')
    assert (w.critic_warmup_steps, w.offline_critic_grad_steps, w.actor_lr, w.throttle_relabel) == (20_000, 0, 1e-4, False)
    assert w.load_critics and w.load_alpha and w.load_optimizers
    assert not c.lifetime_schedules and c.total_timesteps == 6_500_000 and c.max_wall_h is None
    assert (c.lr_decay.enabled, c.lr_decay.start_step, c.lr_decay.end_step, c.lr_decay.floor) == (True, 3_000_000, 6_000_000, .01)
    assert c.lr_decay.scale(0) == 1. and c.lr_decay.scale(3_000_000) == 1. and c.lr_decay.scale(6_500_000) == pytest.approx(.01)
    assert (c.agent.learning_rate, c.agent.ent_coef, c.agent.target_entropy) == (3e-4, 'auto_0.1', 'auto')
    assert (c.crash_emphasis.enabled, c.crash_emphasis.factor, c.crash_emphasis.start_step) == (True, 3., 0)
    assert c.demos == r6.demos and c.demos.n_transitions == 200_000 and c.demos.fraction_range == (.5, .8)
    assert c.demos.noise_std == (.05, .1, .1) and c.demos.min_clean_fraction == .8
    assert (c.eval.interval, c.eval.stochastic_laps, c.eval.seed) == (100_000, 10, 0)
    assert c.checkpoint_interval is None and c.replay_buffer_save_every == 100_000 and c.save_replay_buffer
    assert c.best == BestRuleConfig(enabled=True, name='monza', min_det_flying=2, min_sto_clean=7, tie_s=.05)
    s = c.second_eval
    assert (s.enabled, s.name, s.interval, s.stochastic_laps, s.same_env_as_init) == (True, 'bcn', 250_000, 10, True)
    assert s.env == dataclasses.replace(r6.env, eval_laps=6)
    assert c.escalate == EscalateConfig(enabled=True, e1_step=750_000, e1_min_det_flying=1, e1_max_sto_clean=2,
                                        e2_step=2_000_000, e2_max_fastest_s=94.)
    assert (c.guard.threshold, c.guard.window, c.guard.n_starts) == (.4, 200_000, 8)
    assert (c.n_envs, c.gradient_steps, c.torch_threads, c.agent.batch_size, c.agent.n_steps) == (4, 2, 1, 512, 3)
    assert c.env.reward.gamma == .992 and c.vec_start_method == 'spawn' and not c.stop.plateau
    assert c.strict_provenance
    assert c.utd == .5


def test_smoke_preset_only_compresses():
    c, s = PRESETS['monza_f1_m1'](), PRESETS['monza_f1_m1_smoke']()
    assert (s.total_timesteps, s.eval.interval, s.eval.stochastic_laps, s.second_eval.interval,
            s.second_eval.stochastic_laps, s.best.min_sto_clean, s.strict_provenance) == (150_000, 25_000, 3, 150_000, 3, 2,
                                                                                           False)
    same = dataclasses.replace(s, preset=c.preset, total_timesteps=c.total_timesteps, max_wall_h=c.max_wall_h,
                               strict_provenance=True, eval=c.eval, best=c.best, second_eval=c.second_eval,
                               replay_buffer_save_every=c.replay_buffer_save_every)
    assert same == c


def test_new_blocks_are_omitted_while_off():
    for name, make in PRESETS.items():
        j = json.loads(config_json(make()))
        m1 = name.startswith('monza_f1_m1')
        ac4b = name.startswith('bcn_ac_f4b')      # AC 4b: M1 recipe on the same track: best rule + stop rules, no second evaluation set
        for k in ('best', 'second_eval', 'escalate'):
            assert (k in j) == (m1 or (ac4b and k != 'second_eval')), (name, k)
        assert ('transfer' in j['warm']) == (m1 or ac4b), name
    j = json.loads(config_json(PRESETS['monza_f1_m1']()))
    assert j['second_eval']['env'] == json.loads(json.dumps(PRESETS['monza_f1_m1']().second_eval.env.to_dict()))
    assert j['checkpoint_interval'] is None


@pytest.mark.skipif(not (R6B / 'config.json').is_file(), reason='needs the R6b run folder')
def test_preset_env_against_the_real_r6b_config():
    src = json.loads((R6B / 'config.json').read_text())['env']
    c = PRESETS['monza_f1_m1']()
    diffs, bad = transfer_env_diffs(src, c.env.to_dict(), c.warm.transfer_env_diffs)
    assert not bad and {k for k, _, _ in diffs} == ALLOWED
    diffs2, _ = transfer_env_diffs(src, c.second_eval.env.to_dict())
    assert [k for k, _, _ in diffs2] == ['eval_laps']                      # Barcelona eval env = R6b's verbatim


def test_line_csv_is_the_probe_line():
    p = ROOT / LINE_MONZA_IQP_W3[len('csv:'):]
    assert p.is_file()
    probe = ROOT / 'runs/monza_probe/line_Monza_iqp_w3.csv'
    if probe.is_file():
        assert p.read_bytes() == probe.read_bytes()


# --- transfer env check and warm start ---------------------------------------------------------------------------
def test_transfer_env_diffs_whitelist():
    a = EnvConfig()
    b = dataclasses.replace(a, track='Monza', eval_laps=6, retry=dataclasses.replace(a.retry, start_step=0))
    diffs, bad = transfer_env_diffs(a.to_dict(), b.to_dict(), ALLOWED)
    assert {k for k, _, _ in diffs} == {'track', 'eval_laps'} and not bad   # retry default start_step is already 0
    c = dataclasses.replace(b, setup='bcn_f1_best', reward=dataclasses.replace(a.reward, c=.2))
    _, bad = transfer_env_diffs(a.to_dict(), c.to_dict(), ALLOWED)
    assert {k for k, _, _ in bad} == {'setup', 'reward.c'}
    on = dataclasses.replace(a, corner_bonus=dataclasses.replace(a.corner_bonus, enabled=True))   # training aid too
    _, bad = transfer_env_diffs(a.to_dict(), on.to_dict(), ALLOWED)
    assert [k for k, _, _ in bad] == ['corner_bonus.enabled']


def _source(tmp_path, cfg):
    src = build_model(cfg, DummyVecEnv([TinyEnv]))
    with th.no_grad():
        for p in src.policy.parameters():
            p.add_(.01)
        src.log_ent_coef.fill_(-2.8)
    src.num_timesteps = 1_000_000
    d = tmp_path / 'src' / 'seed0'
    (d / 'checkpoints').mkdir(parents=True)
    src.save(d / 'checkpoints' / 'best_aided.zip')
    (d / 'config.json').write_text(config_json(cfg))
    runs.write_json(d / 'status.json', {'lifetime_steps_offset': 7_000_000})
    return src, d / 'checkpoints' / 'best_aided.zip'


def _transfer_cfg(path, env, **warm):
    c = tiny_cfg()
    return dataclasses.replace(c, env=env, agent=dataclasses.replace(c.agent, init_mode='warm'), init_from=str(path),
                               warm=dataclasses.replace(c.warm, transfer=True, **warm))


def test_warm_start_transfer_loads_everything_and_checks_sha_and_env(tmp_path):
    src_cfg = tiny_cfg()
    src, path = _source(tmp_path, src_cfg)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    env = dataclasses.replace(src_cfg.env, track='Monza', eval_laps=6)
    cfg = _transfer_cfg(path, env, init_sha256=sha)
    model = build_model(cfg, DummyVecEnv([TinyEnv]))
    info = warm_start(model, path, cfg)
    a, b = src.policy.state_dict(), model.policy.state_dict()
    assert all(th.equal(a[k], b[k]) for k in a)
    assert th.equal(model.log_ent_coef, src.log_ent_coef) and model.num_timesteps == 0
    assert model.freeze_actor and model.freeze_ent_coef and model.lr_scale is None
    assert info['sha256'] == sha and info['lifetime_steps_offset'] == 8_000_000
    assert sorted(k for k, _, _ in info['transfer_env_diffs']) == ['eval_laps', 'track']
    with pytest.raises(InitMismatch, match='sha256'):
        warm_start(build_model(cfg, DummyVecEnv([TinyEnv])), path, dataclasses.replace(
            cfg, warm=dataclasses.replace(cfg.warm, init_sha256='0' * 64)))
    bad = _transfer_cfg(path, dataclasses.replace(env, max_episode_s=30.))
    with pytest.raises(InitMismatch, match='max_episode_s'):
        warm_start(build_model(bad, DummyVecEnv([TinyEnv])), path, bad)
    # without transfer the track change is refused as before
    plain = dataclasses.replace(cfg, warm=dataclasses.replace(cfg.warm, transfer=False))
    with pytest.raises(InitMismatch, match='env config'):
        warm_start(build_model(plain, DummyVecEnv([TinyEnv])), path, plain)


# --- best rule ---------------------------------------------------------------------------------------------------
def _rec(step=100_000, fastest=90., n_flying=3, sto_clean=8, sto_fastest=91., sto_n=10):
    return {'step': step, 'det_fastest_s': fastest, 'det_n_flying': n_flying, 'sto_clean': sto_clean,
            'sto_n': sto_n, 'sto_fastest_s': sto_fastest, 'gap': None}


def test_eligibility():
    r = BestRuleConfig(enabled=True)
    assert C.m1_eligible(_rec(), r)
    assert not C.m1_eligible(_rec(step=0), r)                       # step 0 = the reference, never best
    assert not C.m1_eligible(_rec(n_flying=1), r)
    assert C.m1_eligible(_rec(n_flying=2, sto_clean=7), r)          # bars inclusive
    assert not C.m1_eligible(_rec(sto_clean=6), r)
    assert not C.m1_eligible(_rec(fastest=None, n_flying=0), r)


def test_better_with_the_tie_rule():
    b = _rec(fastest=90.)
    assert C.m1_better(_rec(), None, .05)
    assert C.m1_better(_rec(fastest=89.9), b, .05) and not C.m1_better(_rec(fastest=90.1), b, .05)
    # within 0.05 s: more clean stochastic laps win even if slower, fewer lose even if faster
    assert C.m1_better(_rec(fastest=90.04, sto_clean=9), b, .05)
    assert not C.m1_better(_rec(fastest=89.96, sto_clean=7), b, .05)
    assert C.m1_better(_rec(fastest=90.05, sto_clean=9), b, .05)    # 0.05 inclusive
    # same clean count: lower sto_fastest_s; equal everything: the old best stays
    assert C.m1_better(_rec(fastest=90.02, sto_fastest=90.5), b, .05)
    assert not C.m1_better(_rec(fastest=89.98, sto_fastest=91.2), b, .05)
    assert not C.m1_better(_rec(), b, .05)


class _Saver:
    def __init__(self):
        self.saved = []

    def save(self, path):
        Path(path).write_bytes(b'model')
        self.saved.append(Path(path).name)


def test_best_tracker_files_status_and_history(tmp_path):
    rule = BestRuleConfig(enabled=True)
    ck, laps = tmp_path / 'checkpoints', tmp_path / 'laps'
    ck.mkdir()
    laps.mkdir()
    last = laps / 'monza_last_det.npz'
    seen = []
    t = C.BestTracker(rule, 'monza', ck, last, on_new=lambda n, s: seen.append((n, s['step'])))
    m = _Saver()
    last.write_bytes(b'trace1')
    r0 = _rec(step=0, fastest=80.)
    assert not t.update(m, r0) and r0['best_eligible'] is False and not (ck / 'best_monza.zip').exists()
    r1 = _rec(step=100_000, fastest=90.)
    assert t.update(m, r1) and r1['new_best'] and (ck / 'best_monza.zip').exists()
    assert (laps / 'monza_best_det.npz').read_bytes() == b'trace1'
    last.write_bytes(b'trace2')
    r2 = _rec(step=200_000, fastest=91.)
    assert not t.update(m, r2) and 'new_best' not in r2 and (laps / 'monza_best_det.npz').read_bytes() == b'trace1'
    r3 = _rec(step=300_000, fastest=89.)
    last.write_bytes(b'trace3')
    assert t.update(m, r3) and (laps / 'monza_best_det.npz').read_bytes() == b'trace3'
    assert seen == [('monza', 100_000), ('monza', 300_000)] and m.saved == ['best_monza.zip.tmp'] * 2
    assert sorted(p.name for p in ck.iterdir()) == ['best_monza.zip']
    # resume: the best is rebuilt from the records
    t2 = C.BestTracker(rule, 'monza', ck, last, history=[r0, r1, r2, r3])
    assert t2.best['step'] == 300_000 and not t2.update(m, _rec(step=400_000, fastest=89.2))


# --- evaluation fields ---------------------------------------------------------------------------------------------
UNITS = [{'name': 'U1', 'start_m': 824., 'exit_m': 1113., 'apexes_m': [934., 963.]},
         {'name': 'U2', 'start_m': 5700., 'exit_m': 100., 'apexes_m': [5750.]}]       # wraps through 0


def test_transfer_fields():
    table = SimpleNamespace(units=UNITS, length=5776.4, lap_time_s=86.54)
    rec = {'det_lap_times_s': [95., 90., 89.5], 'det_termination': 'off_track', 'det_end_s': 930.,
           'sto_laps': [{'clean': True, 'lap_s': 92.}, {'clean': False, 'lap_s': None, 'fail_s': 931.},
                        {'clean': True, 'lap_s': 91.}, {'clean': False, 'lap_s': None, 'fail_s': 50.},
                        {'clean': False, 'lap_s': None, 'fail_s': 2000.}]}
    out = transfer_fields(rec, table, table.lap_time_s)
    assert out['det_flying_s'] == [90., 89.5] and out['det_fastest_s'] == 89.5 and out['det_n_flying'] == 2
    assert out['sto_fastest_s'] == 91. and out['sto_mean_clean_s'] == 91.5
    assert out['gap'] == pytest.approx(89.5 / 86.54)
    assert out['fail_sites']['det']['where'] == 'U1' and out['fail_sites']['det']['m_from_last_apex'] == -33.
    assert out['fail_sites']['sto'] == {'U1': 1, 'U2': 1, 'after U1': 1}
    none = transfer_fields({'det_lap_times_s': [100.], 'det_termination': 'off_track', 'det_end_s': 930.,
                            'sto_laps': []}, table, 86.54)
    assert none['det_fastest_s'] is None and none['det_n_flying'] == 0 and none['gap'] is None
    assert none['sto_fastest_s'] is None and none['sto_mean_clean_s'] is None
    done = transfer_fields({'det_lap_times_s': [95.] + [90.] * 5, 'det_termination': 'lap_complete',
                            'det_end_s': 10., 'sto_laps': []}, table, 86.54)
    assert done['det_n_flying'] == 5 and done['fail_sites']['det'] is None


def test_failure_site_is_the_probe_one():
    import importlib.util
    spec = importlib.util.spec_from_file_location('ttp', ROOT / 'scripts' / 'track_transfer_probe.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.failure_site is failure_site


# --- stop rules ----------------------------------------------------------------------------------------------------
def test_escalate_rules():
    cfg = EscalateConfig(enabled=True)
    nolap = [_rec(step=s, fastest=None, n_flying=0, sto_clean=k) for s, k in ((0, 0), (100_000, 2), (700_000, 1))]
    assert C.escalate_check('E1', nolap, cfg)[0]
    assert not C.escalate_check('E1', nolap + [_rec(step=750_000, fastest=None, n_flying=0, sto_clean=3)], cfg)[0]
    assert not C.escalate_check('E1', nolap + [_rec(step=750_000, fastest=95., n_flying=1, sto_clean=0)], cfg)[0]
    assert C.escalate_check('E2', nolap, cfg)[0]                                  # no flying lap at all
    assert C.escalate_check('E2', [_rec(fastest=94.01)], cfg)[0]
    assert not C.escalate_check('E2', [_rec(fastest=94.0), _rec(fastest=99.)], cfg)[0]


class _M:
    def __init__(self, n):
        self.num_timesteps = n


def test_escalate_stop_checks_once_and_rearms_on_a_new_step():
    cfg = EscalateConfig(enabled=True, e1_step=750_000, e2_step=2_000_000)
    ev = SimpleNamespace(records=[_rec(step=0, fastest=None, n_flying=0, sto_clean=0)])
    checked, events = [], []
    cb = C.EscalateStop(cfg, ev, on_checked=lambda k, r: checked.append((k, r['fired'])),
                        on_event=lambda kind, **d: events.append(d['rule']))
    cb.model = _M(749_996)
    assert cb._on_step() and not checked
    cb.model = _M(750_000)
    assert cb._on_step() is False and cb.triggered and cb.reason == 'escalate_E1'
    assert checked == [('E1', True)] and events == ['E1']
    # resume with the result in status.json: skipped; an escalate.e1_step override re-arms it
    done = {'E1': {'rule_step': 750_000, 'fired': True}}
    cb2 = C.EscalateStop(cfg, ev, done=done)
    cb2.model = _M(800_000)
    assert cb2._on_step() and not cb2.triggered
    cb3 = C.EscalateStop(dataclasses.replace(cfg, e1_step=1_000_000), ev, done=done)
    cb3.model = _M(1_000_000)
    assert cb3._on_step() is False
    off = C.EscalateStop(dataclasses.replace(cfg, e1_step=None), ev, done=done)
    off.model = _M(1_500_000)
    assert off._on_step()
    disabled = C.EscalateStop(dataclasses.replace(cfg, enabled=False), ev)
    disabled.model = _M(3_000_000)
    assert disabled._on_step()


# --- checkpoints off, start checks, second evaluation set ---------------------------------------------------------------
def test_checkpoint_interval_none_writes_no_step_files(tmp_path):
    c = TrainConfig()
    off = dataclasses.replace(c, checkpoint_interval=None)
    assert off.buffer_save_interval == 0
    assert dataclasses.replace(off, replay_buffer_save_every=100_000).buffer_save_interval == 100_000
    assert dataclasses.replace(c, checkpoint_interval=0).buffer_save_interval == 0
    saves = []
    m = _Saver()
    m.num_timesteps = 0
    for interval in (None, 0):
        cb = C.CheckpointCallback(interval, tmp_path, buffer_every=100, buffer_saver=lambda mm: saves.append(mm.num_timesteps))
        cb.model = m
        cb._on_training_start()
        for n in range(4, 404, 4):
            m.num_timesteps = n
            cb._on_step()
        m.num_timesteps = 0
    assert m.saved == [] and list(tmp_path.iterdir()) == [] and saves == [100, 200, 300, 400] * 2


def test_start_checks(tmp_path):
    model = make_model(fill=0)
    model.lr_scale = 1.
    model.replay_buffer.crash_factor = 3.
    env = model.get_env().envs[0].unwrapped
    env._retry_on = True
    seen = []
    cb = C.StartChecks(lambda n: {'lr_scale': 1., 'retry_on': True, 'crash_factor': 3.}, on_record=seen.append)
    cb.init_callback(model)
    cb._on_training_start()
    assert seen[0]['ok'] and seen[0]['lr_scale'] == 1. and seen[0]['critic_lr'] == 3e-4 and seen[0]['retry_on'] == [True]
    model.lr_scale = .01                     # e.g. R6b's pickled scale not overwritten
    with pytest.raises(RuntimeError, match='lr_scale'):
        cb._on_training_start()
    model.lr_scale = 1.
    env._retry_on = False
    with pytest.raises(RuntimeError, match='retry_on'):
        cb._on_training_start()
    env._retry_on = True
    model.replay_buffer.crash_factor = 1.
    with pytest.raises(RuntimeError, match='crash_factor'):
        cb._on_training_start()


def test_track_eval_callback_cadence_records_and_wall(tmp_path):
    steps = []
    model = make_model(fill=0)
    main = SimpleNamespace(t_mark=0., eval_wall=0.)

    def fn(m, n):
        steps.append(n)
        return {'det_fastest_s': 85., 'det_n_flying': 4, 'sto_clean': 3, 'sto_n': 3, 'sto_fastest_s': 87., 'gap': 1.06}
    best = C.BestTracker(BestRuleConfig(enabled=True, min_sto_clean=2), 'bcn', tmp_path / 'ck', None)
    (tmp_path / 'ck').mkdir()
    cb = C.TrackEvalCallback(fn, 250, tmp_path / 'evals_bcn.jsonl', 'bcn', best=best, main=main)
    cb.init_callback(model)
    model.num_timesteps = 0
    cb._on_training_start()
    for n in range(4, 604, 4):
        model.num_timesteps = n
        cb._on_step()
    model.num_timesteps = 602
    cb._on_training_end()
    assert steps == [0, 252, 500, 602]
    recs = runs.read_jsonl(tmp_path / 'evals_bcn.jsonl')
    assert [r['step'] for r in recs] == steps and recs[0]['eval_set'] == 'bcn'
    assert not recs[0]['best_eligible'] and recs[1]['new_best'] and (tmp_path / 'ck' / 'best_bcn.zip').exists()
    assert main.eval_wall > 0. and main.t_mark == main.eval_wall


def test_resume_is_refused_after_a_stop_rule(tmp_path):
    from rlsetup.driving.train import resume_pipeline, EXIT_OK
    cfg = dataclasses.replace(PRESETS['monza_f1_m1_smoke'](), runs_root=str(tmp_path))
    d = tmp_path / 'm1' / 'seed0'
    (d / 'checkpoints').mkdir(parents=True)
    (d / 'config.json').write_text(config_json(cfg))
    (d / 'checkpoints' / 'last.zip').write_bytes(b'x')
    runs.write_json(d / 'status.json', {'stop_reason': 'escalate_E1', 'state': 'escalate_E1'})
    runs.write_json(d / 'provenance.json', {})
    assert resume_pipeline(d, allow_code_change=True) == EXIT_OK
    st = runs.read_json(d / 'status.json')
    assert st['events'][-1]['kind'] == 'resume_refused' and 'escalate_E1' in st['events'][-1]['reasons'][0]
    with pytest.raises(ValueError, match='cannot override'):
        resume_pipeline(d, ['best.min_sto_clean=1'], allow_code_change=True)
