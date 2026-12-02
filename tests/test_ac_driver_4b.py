"""AC driver 4b presets (docs/specs/AC_DRIVER_4b.md §8.3-§8.5): bcn_ac_f4b / bcn_ac_f4b_smoke, their env diff against R6b's real config.json,
the 4b provenance blocks and the brake-torque status text. Fast and AC-free (the presets are built in the default venv too; only the provenance
block of the AC car needs the AC checkout)."""
import dataclasses
import json
from pathlib import Path

import pytest

from ac_helpers import needs_ac
from rlsetup.ac.data import CALIBRATION_STATUS, AcCarConfig
from rlsetup.ac.env import ac_env_config
from rlsetup.driving.agent import transfer_env_diffs
from rlsetup.driving.config import EnvConfig
from rlsetup.driving.train import ac_metadata
from rlsetup.driving.train_config import (PRESETS, BCN_AC_F4B_E2_MAX_FASTEST_S, BCN_AC_F4B_ENV_DIFFS, BestRuleConfig, EscalateConfig, LrDecayConfig,
                                          R6B_BEST_AIDED_SHA256, SecondEvalConfig, config_json, train_config_from_dict)

ROOT = Path(__file__).resolve().parents[1]
R6B = ROOT / 'runs/mac/D2/bcn_f1_r6b/seed0'
SIX = {'car', 'setup', 'max_brake_torque_Nm', 'demo.brake_cap', 'retry.start_step', 'eval_laps'}   # spec §3


def test_registered_and_round_trip():
    assert {'bcn_ac_f4b', 'bcn_ac_f4b_smoke'} <= set(PRESETS)
    for name in ('bcn_ac_f4b', 'bcn_ac_f4b_smoke'):
        c = PRESETS[name]()
        assert c.preset == name and train_config_from_dict(json.loads(config_json(c))) == c


def test_env_differs_from_r6_in_exactly_the_six_fields():
    c, r6 = PRESETS['bcn_ac_f4b'](), PRESETS['bcn_f1_r6']()
    assert set(BCN_AC_F4B_ENV_DIFFS) == SIX and set(c.warm.transfer_env_diffs) == SIX
    diffs, bad = transfer_env_diffs(r6.env.to_dict(), c.env.to_dict(), c.warm.transfer_env_diffs)
    assert not bad and {k for k, _, _ in diffs} == SIX
    ac = ac_env_config('Catalunya')
    assert (c.env.car, c.env.setup, c.env.eval_laps, c.env.retry.start_step) == ('ac_sf70h', 'bcn_f1_best_ac', 6, 0)
    assert c.env.max_brake_torque_Nm == ac.max_brake_torque_Nm == AcCarConfig().brake_torque_total_Nm == 7800.   # from ac_env_config, not typed
    assert c.env.demo.brake_cap == ac.demo.brake_cap == .603
    assert c.env.demo == dataclasses.replace(r6.env.demo, brake_cap=.603)            # traction 0.06 / 0.03 as R6b
    assert c.env.reward == r6.env.reward and c.env.reward.split_units == (1,) and c.env.reward.split_at_m == (930.,)   # reward per metre, split 930 m
    assert (c.env.track, c.env.reference, c.env.throttle_remap) == (r6.env.track, r6.env.reference, r6.env.throttle_remap)


@pytest.mark.skipif(not (R6B / 'config.json').is_file(), reason='needs the R6b run folder')
def test_env_against_the_real_r6b_config():
    src = json.loads((R6B / 'config.json').read_text())['env']
    c = PRESETS['bcn_ac_f4b']()
    diffs, bad = transfer_env_diffs(src, c.env.to_dict(), c.warm.transfer_env_diffs)
    assert not bad and {k for k, _, _ in diffs} == SIX
    by = {k: (a, b) for k, a, b in diffs}
    assert by['car'] == ('sf70h_f1', 'ac_sf70h') and by['setup'] == ('bcn_f1_best', 'bcn_f1_best_ac')
    assert by['max_brake_torque_Nm'] == (15000., 7800.) and by['demo.brake_cap'] == (.3, .603)
    assert by['retry.start_step'] == (500000, 0) and by['eval_laps'] == (2, 6)
    _, bad = transfer_env_diffs(src, c.env.to_dict(), ())                              # without the whitelist all six are refused
    assert {k for k, _, _ in bad} == SIX
    other = dataclasses.replace(c.env, reward=dataclasses.replace(c.env.reward, c=.2), track='Monza')
    _, bad = transfer_env_diffs(src, other.to_dict(), c.warm.transfer_env_diffs)
    assert {k for k, _, _ in bad} == {'reward.c', 'track'}                             # anything else still stops the warm start


def test_preset_settings():
    c = PRESETS['bcn_ac_f4b']()
    w = c.warm
    assert (c.agent.init_mode, w.transfer, w.init_sha256, w.init_buffer) == ('warm', True, R6B_BEST_AIDED_SHA256, None)
    assert R6B_BEST_AIDED_SHA256 == 'a57d0136aa1a7a7fcafeee7f7e9375fcc7797a8ce088088b0b9ad5152bb69654'
    assert c.init_from.endswith('runs/mac/D2/bcn_f1_r6b/seed0/checkpoints/best_aided.zip')
    assert (w.critic_warmup_steps, w.offline_critic_grad_steps, w.actor_lr, w.throttle_relabel) == (20_000, 0, 1e-4, False)
    assert w.load_critics and w.load_alpha and w.load_optimizers and not (w.relabel or w.speed_relabel)
    assert not c.lifetime_schedules and c.total_timesteps == 3_000_000 and c.max_wall_h is None
    assert c.lr_decay == LrDecayConfig(enabled=True, start_step=1_000_000, end_step=2_500_000, floor=.01)
    assert c.lr_decay.scale(0) == 1. and c.lr_decay.scale(1_000_000) == 1. and c.lr_decay.scale(3_000_000) == pytest.approx(.01)
    assert (c.agent.learning_rate, c.agent.ent_coef, c.agent.target_entropy) == (3e-4, 'auto_0.1', 'auto')
    assert (c.crash_emphasis.enabled, c.crash_emphasis.factor, c.crash_emphasis.start_step) == (True, 3., 0)
    r6 = PRESETS['bcn_f1_r6']()
    assert c.demos == r6.demos and c.demos.n_transitions == 200_000 and c.demos.fraction_range == (.5, .8)
    assert c.demos.noise_std == (.05, .1, .1) and c.demos.min_clean_fraction == .8
    assert (c.eval.interval, c.eval.stochastic_laps, c.eval.seed) == (100_000, 10, 0)
    assert c.checkpoint_interval is None and c.replay_buffer_save_every == 100_000 and c.save_replay_buffer
    assert c.best == BestRuleConfig(enabled=True, name='bcn_ac', min_det_flying=2, min_sto_clean=7, tie_s=.05)
    assert c.second_eval == SecondEvalConfig() and not c.second_eval.enabled           # off
    assert c.escalate == EscalateConfig(enabled=True, e1_step=500_000, e1_min_det_flying=1, e1_max_sto_clean=2, e2_step=1_500_000,
                                        e2_max_fastest_s=90.0)
    assert (c.guard.threshold, c.guard.window, c.guard.n_starts) == (.4, 200_000, 8)
    assert (c.n_envs, c.gradient_steps, c.torch_threads, c.agent.batch_size, c.agent.n_steps, c.agent.buffer_size) == (4, 2, 1, 512, 3, 1_000_000)
    assert c.env.reward.gamma == .992 and c.vec_start_method == 'spawn' and not c.stop.plateau and c.strict_provenance and c.utd == .5
    assert c.seed == 0 and c.agent.target_entropy == 'auto'


def test_e2_threshold_is_the_literal_90_and_the_spec_ratio():
    assert BCN_AC_F4B_E2_MAX_FASTEST_S == 90.0 and PRESETS['bcn_ac_f4b']().escalate.e2_max_fastest_s == 90.0
    assert round(1.086 * 82.861, 1) == pytest.approx(90.0, abs=.05)                     # 1.086 x the AC QSS on the IQP w3.0 line (spec §1)


def test_smoke_preset_only_compresses():
    c, s = PRESETS['bcn_ac_f4b'](), PRESETS['bcn_ac_f4b_smoke']()
    assert (s.total_timesteps, s.eval.interval, s.eval.stochastic_laps, s.best.min_sto_clean, s.replay_buffer_save_every, s.strict_provenance,
            s.max_wall_h) == (150_000, 25_000, 3, 2, 25_000, False, 1.)
    same = dataclasses.replace(s, preset=c.preset, total_timesteps=c.total_timesteps, max_wall_h=c.max_wall_h, strict_provenance=True, eval=c.eval,
                               best=c.best, replay_buffer_save_every=c.replay_buffer_save_every)
    assert same == c


def test_config_json_blocks():
    j = json.loads(config_json(PRESETS['bcn_ac_f4b']()))
    assert 'best' in j and 'escalate' in j and 'second_eval' not in j and 'transfer' in j['warm'] and j['checkpoint_interval'] is None
    assert j['warm']['transfer_env_diffs'] == list(BCN_AC_F4B_ENV_DIFFS) and j['env']['car'] == 'ac_sf70h'


# --- provenance and text -----------------------------------------------------------------------------------------------------
def test_provenance_blocks_are_ac_only():
    assert ac_metadata(EnvConfig()) is None and ac_metadata(dataclasses.replace(EnvConfig(), car='sf70h_f1')) is None


@needs_ac
def test_ac_provenance_records_the_setup_file_sha256():
    import hashlib
    meta = ac_metadata(PRESETS['bcn_ac_f4b']().env)
    json.dumps(meta)
    f = ROOT / 'data/ac/setups/bcn_f1_best_ac.ini'
    assert meta['ac_setup_file']['sha256'] == hashlib.sha256(f.read_bytes()).hexdigest() and meta['ac_setup_file']['path'] == 'data/ac/setups/bcn_f1_best_ac.ini'
    assert meta['ac_car']['ac_config_full']['brake_torque_total_Nm'] == 7800.
    assert 'ac_setup_file' not in ac_metadata(ac_env_config('Catalunya'))                # ac_default is not a file


def test_brake_torque_is_settled_in_the_status_text():
    value, source, status, how = CALIBRATION_STATUS['brake_torque_total_Nm']
    assert value == '7800 N m' and 'settled' in status and 'OPEN' not in status and how == 'nothing open' and '29 Nov 2026' in source
    assert AcCarConfig().brake_torque_total_Nm == 7800.
