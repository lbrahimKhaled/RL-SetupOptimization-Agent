"""A3 S1 (rlsetup/a3, the scored A2 job path, the D-1 re-score): K* rule on synthetic data, frozen manifests, resume,
job ids, source pinning, and the job / analysis plumbing with the simulator stubbed out. No OCD episode runs here.
The checks on the real R6b job folders skip when runs/a2_pilot/a2_finalize is absent; the native-setup list build needs
the sf70h_f1 car (PYTHONPATH=<ocd_first_lap-f1>:.).
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import pytest

from rlsetup.a2 import config as C, joblist, rescore
from rlsetup.a3 import kstar, s1

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import a2_pilot  # noqa: E402

SHA = '0' * 64


def base_config():
    drv = C.DriverSource(name='r6b_best_aided', config_path='/x/config.json', checkpoint_path='/x/best_aided.zip',
                         config_sha256=SHA, checkpoint_sha256='1' * 64)
    return C.A2Config(eval=C.EvalConfig(sto_until_clean=7, sto_max=30), driver=drv).to_dict()


def stub_spec(group, name, physical, seed, finetune, config, source, tag=''):
    x = [float(v) for v in physical]
    return {'job_id': joblist.job_id(x, seed, finetune, config, tag), 'group': group, 'name': name, 'seed': int(seed),
            'finetune': bool(finetune), 'physical': x, 'p': [v / 10 for v in x], 'critic': {'q1': 0., 'q2': 0.},
            'source': source, 'tag': tag, 'config': config}


# --- K* rule ---------------------------------------------------------------------------------------------------------
SETUPS = ('native', 'lookup02', 'pert4', 'residual_actor', 'a1_median_seed0')
GRID = tuple(range(5_000, 30_001, 5_000))
BASE = {'native': 87.0, 'lookup02': 86.6, 'pert4': 86.3, 'residual_actor': 86.4, 'a1_median_seed0': 86.8}


def rows_of(label=lambda s, k, seed: BASE[s] + .01 * seed, attempts=lambda s, k, seed: 7, reliable=lambda s, k, seed: True):
    out = []
    for s in SETUPS:
        for seed in (18, 19):
            for k in GRID:
                rel = reliable(s, k, seed)
                out.append({'setup': s, 'seed': seed, 'step': k, 'reliable': rel,
                            'mean7_s': label(s, k, seed) if rel else math.nan,
                            'n_clean': 7 if rel else 3, 'attempts': attempts(s, k, seed) if rel else 30})
    return out


FROZEN = {s: 1.0 for s in SETUPS}           # frozen D-1 clean rates (7 / 7), the reference of rule (ii)


def test_kstar_both_pass_takes_10k():
    d = kstar.decide(rows_of(), FROZEN)
    assert d['k_star'] == 10_000 and d['passing'] == [10_000, 20_000] and d['decision'] == 'K* = 10k'
    assert math.isclose(d['reference']['pert4'], BASE['pert4'] + .185)          # mean of 25k, 30k over seeds 18, 19


def test_kstar_plateau_equal_to_10k_passes_despite_noisy_argmin():
    # a1 has a lucky 0.12 s dip at 15k: the old argmin reference would fail 10k and 20k; the plateau passes both
    f = lambda s, k, seed: BASE[s] - (.12 if s == 'a1_median_seed0' and k == 15_000 else 0.)
    d = kstar.decide(rows_of(label=f), FROZEN)
    assert d['diagnostics']['a1_argmin_k'] == 15_000                            # printed only
    assert d['criteria'][10_000]['i_a1_within_tol'] and d['k_star'] == 10_000
    assert 'k_best' not in d


def test_kstar_far_setup_still_adapting_at_10k():
    # a1_median gains 0.10 s from 10k to 20k, then flat: (i) fails at 10k
    f = lambda s, k, seed: BASE[s] + (.10 if s == 'a1_median_seed0' and k <= 10_000 else 0.)
    d = kstar.decide(rows_of(label=f), FROZEN)
    assert not d['criteria'][10_000]['i_a1_within_tol'] and math.isclose(d['criteria'][10_000]['a1_minus_ref_s'], .10)
    assert d['k_star'] == 20_000
    assert {s: round(v, 9) for s, v in d['diagnostics']['a1_seed_minus_ref_s'][10_000].items()} == {18: .1, 19: .1}


def test_kstar_a1_still_improving_at_plateau_stops():
    # a1 keeps gaining 0.04 s per 5k up to 30k: both 10k (0.30 above) and 20k (0.10 above) fail (i)
    f = lambda s, k, seed: BASE[s] + (.04 * (30_000 - k) / 5_000 if s == 'a1_median_seed0' else 0.)
    d = kstar.decide(rows_of(label=f), FROZEN)
    assert not d['criteria'][10_000]['i_a1_within_tol'] and not d['criteria'][20_000]['i_a1_within_tol']
    assert d['k_star'] is None and d['decision'].startswith('STOP')


def test_kstar_within_tolerance_counts_as_done():
    f = lambda s, k, seed: BASE[s] + (.04 if s == 'a1_median_seed0' and k == 10_000 else 0.)
    assert kstar.decide(rows_of(label=f), FROZEN)['k_star'] == 10_000


def test_kstar_clean_rate_relative_to_frozen():
    att = lambda s, k, seed: 10 if (s == 'pert4' and k == 10_000) else 7          # 14 / 20 = 0.70
    d = kstar.decide(rows_of(attempts=att), FROZEN)                             # floor 1.0 - 0.10 = 0.90
    c = d['criteria'][10_000]
    assert not c['ii_clean_rate'] and math.isclose(c['clean_rate']['pert4'], .7) and math.isclose(c['clean_margin_min'], -.2)
    assert d['k_star'] == 20_000
    # option A: a setup that was already unreliable frozen (0.74) only must not lose more than 0.10
    d = kstar.decide(rows_of(attempts=att), {**FROZEN, 'pert4': .74})
    assert d['criteria'][10_000]['ii_clean_rate'] and d['k_star'] == 10_000
    assert d['criteria'][10_000]['clean_floor']['pert4'] == pytest.approx(.64)


def test_kstar_missing_frozen_rate_fails_ii():
    d = kstar.decide(rows_of(), {s: 1. for s in SETUPS if s != 'native'})
    assert not d['criteria'][10_000]['ii_clean_rate'] and d['k_star'] is None


def test_kstar_ranking_changes_with_k():
    # at <= 10k the ranking of the other setups is reversed; from 15k on they sit at BASE (the plateau)
    rev = {'native': 86.3, 'lookup02': 86.4, 'pert4': 86.9, 'residual_actor': 86.7}
    f = lambda s, k, seed: rev[s] if s in rev and k <= 10_000 else BASE[s]
    d = kstar.decide(rows_of(label=f), FROZEN)
    assert d['criteria'][10_000]['spearman_vs_ref'] < .8 and d['criteria'][20_000]['iii_spearman']
    assert d['k_star'] == 20_000


def test_kstar_neither_passes_stops():
    att = lambda s, k, seed: 12 if s == 'native' else 7
    d = kstar.decide(rows_of(attempts=att), FROZEN)
    assert d['k_star'] is None and d['decision'].startswith('STOP')


def test_kstar_unreliable_seed_excluded_from_label():
    rel = lambda s, k, seed: not (s == 'lookup02' and seed == 19 and k == 10_000)
    lab = kstar.labels(rows_of(reliable=rel))
    assert math.isclose(lab['lookup02'][10_000], BASE['lookup02'] + .18)
    cr = kstar.clean_rates(rows_of(reliable=rel))
    assert math.isclose(cr['lookup02'][10_000], 10 / 37)


def test_gate():
    rows = [{'setup': 'native', 'seed': s, 'step': 10_000, 'reliable': True, 'mean7_s': 87 + .1 * (s - 12),
             'n_clean': 7, 'attempts': 8} for s in range(12, 18)]
    g = kstar.gate(rows, 10_000)
    assert math.isclose(g['sigma_seed_s'], np.std([87 + .1 * i for i in range(6)], ddof=1))
    assert math.isclose(g['clean_rate'], 7 / 8) and g['passes'] and g['min_clean_rate'] == .85
    rows[0]['mean7_s'] = 88.5
    assert not kstar.gate(rows, 10_000)['passes']


def test_spearman_ties_and_small_n():
    from scipy.stats import spearmanr
    assert math.isnan(kstar.spearman([1, 2], [1, 2]))
    assert math.isclose(kstar.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.)
    assert math.isclose(kstar.spearman([1, 2, 3], [3, 2, 1]), -1.)
    for x, y in (([1, 1, 2, 3], [1, 2, 2, 3]), ([2, 2, 2, 1, 3], [5, 4, 4, 1, 1])):
        assert math.isclose(kstar.spearman(x, y), spearmanr(x, y).statistic, abs_tol=1e-12)


def test_kstar_rule_hashed_into_manifests():
    p = s1.protocol_of('d2', [], {'x': 1}, {'r6b_native_config': '/c', 'r6b_native_checkpoint': '/z',
                                            'r6b_native_config_sha256': SHA, 'r6b_native_checkpoint_sha256': SHA})
    assert p['kstar'] == kstar.frozen_doc() and p['kstar']['kstar_rule'] == kstar.RULE
    assert p['kstar']['thresholds'] == {'tol_a1_s': .05, 'max_clean_drop_vs_frozen': .10, 'min_spearman': .8}
    assert p['kstar']['ref_steps'] == [25_000, 30_000] and p['kstar']['gate']['min_native_clean_rate'] == .85
    specs = s1.d3_specs(base_config(), [0., 0., 0.], stub_spec)
    other = {**p, 'kstar': {**p['kstar'], 'thresholds': {**p['kstar']['thresholds'], 'tol_a1_s': .1}}}
    assert s1.manifest_sha256(specs, p) != s1.manifest_sha256(specs, other)
    rows = [{'setup': 'pert4', 'step': 0, 'clean_rate': .875}, {'setup': 'pert4', 'step': 10_000, 'clean_rate': .5}]
    assert s1.frozen_clean_rates(rows) == {'pert4': .875}


# --- configuration / job ids ---------------------------------------------------------------------------------------
def test_scoring_absent_keeps_a2_config_dict():
    assert 'scoring' not in C.A2Config().to_dict() and 'scoring' not in C.config_from_dict(base_config()).to_dict()


def test_scored_config_round_trip_and_d2_grid():
    cfg = s1.scored_config(base_config(), s1.D2_TOTAL_STEPS, s1.D2_CHECKPOINTS)
    a = C.config_from_dict(json.loads(json.dumps(cfg)))
    assert a.scoring == C.SnapshotScoring() and a.finetune.total_steps == 30_000
    assert a.finetune.checkpoints == (5000, 10000, 15000, 20000, 25000, 30000)
    assert json.dumps(a.to_dict(), sort_keys=True) == json.dumps(cfg, sort_keys=True)
    b = C.config_from_dict(s1.scored_config(base_config()))
    assert b.finetune == C.config_from_dict(base_config()).finetune and b.eval == C.config_from_dict(base_config()).eval


def fake_job(tmp, name='lookup02', seed=15, kept=10_000, job='abc123def456'):
    d = tmp / f'a2hold_{name}_s{seed}_{job}'
    d.mkdir(parents=True)
    for k in (10, 20):
        (d / f'policy_{k}k.pt').write_bytes(f'{name}{seed}{k}'.encode())
    rep = {'n_flying': 5, 'n_flying_expected': 5, 'mean_flying_s': 84.5, 'termination': 'lap_complete',
           'end_s_track': 100.}
    res = {'job': job, 'kept_step': kept, 'stochastic': [{'seed': 0, 'clean': True, 'lap_times_s': [86.5]}],
           'candidates': [{'step': 10_000, 'policy_sha256': 'p10', 'report': rep},
                          {'step': 20_000, 'policy_sha256': 'p20', 'report': dict(rep, n_flying=2, termination='off_track',
                                                                                  end_s_track=1061.)}]}
    (d / 'result.json').write_text(json.dumps(res))
    spec = stub_spec('a2hold', name, [float(len(name)), 2., float(seed)], seed, True, base_config(), {}, 'r6b-local-holdout')
    spec['job_id'] = job
    return {'spec': spec, 'job_dir': d, 'result': res, 'list': '/l.json', 'list_hash': 'h', 'list_sha256': 's'}


def test_rescore_source_pins_not_kept_snapshot(tmp_path):
    x = fake_job(tmp_path)
    src = rescore.rescore_source(x['job_dir'], x['result'])
    assert src['step'] == 20_000 and src['policy_sha256'] == 'p20' and src['kept_policy_sha256'] == 'p10'
    assert rescore.check_source(src)['job'] == x['result']['job']
    (x['job_dir'] / 'policy_20k.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='policy_20k.pt differs'):
        rescore.check_source(src)


def test_d1_d2_d3_specs(tmp_path):
    srcs = [fake_job(tmp_path, n, s, kept=k, job=f'{i:012d}')
            for i, (n, s, k) in enumerate([('lookup02', 15, 10_000), ('lookup02', 16, 20_000), ('pert4', 15, 20_000)])]
    srcs[1]['spec']['physical'] = srcs[0]['spec']['physical']        # one setup, two seeds
    srcs[1]['spec']['p'] = srcs[0]['spec']['p']
    nat = [0., 0., 0.]
    d1 = s1.d1_specs(srcs, base_config(), nat, stub_spec)
    rs = [s for s in d1 if s.get('kind') == 'rescore_snapshot']
    fr = [s for s in d1 if s['group'] == s1.GROUPS['d1f']]
    assert [s['source']['step'] for s in rs] == [20_000, 10_000, 10_000]
    assert sorted(s['name'] for s in fr) == ['lookup02', 'native', 'pert4'] and not any(s['finetune'] for s in fr)
    assert all(C.config_from_dict(s['config']).scoring == C.SnapshotScoring() for s in fr)
    assert all('scoring' not in s['config'] for s in rs)                  # re-score = the source job's own config
    for s in d1:
        a2_pilot.validate_job_id(s)                                    # the runner accepts every spec
    bad = json.loads(json.dumps(rs[0]))
    bad['source']['step'] = 10_000
    with pytest.raises(SystemExit):
        a2_pilot.validate_job_id(bad)
    assert [s['job_id'] for s in s1.d1_specs(srcs, base_config(), nat, stub_spec)] == [s['job_id'] for s in d1]
    srcs.append(fake_job(tmp_path, 'pert4', 16, job='9' * 12))
    srcs[-1]['spec']['physical'] = srcs[2]['spec']['physical']
    for n in ('residual_actor', 'a1_median_seed0'):
        srcs.append(fake_job(tmp_path, n, 17, job=n[:12].ljust(12, 'x')))
    d2 = s1.d2_specs(srcs, base_config(), nat, stub_spec)
    assert len(d2) == 10 and {s['seed'] for s in d2} == {18, 19} and {s['name'] for s in d2} == set(s1.D2_SETUPS)
    assert all(tuple(s['config']['finetune']['checkpoints']) == s1.D2_CHECKPOINTS for s in d2)
    d3 = s1.d3_specs(base_config(), nat, stub_spec)
    assert [s['seed'] for s in d3] == list(range(12, 18)) and all(s['name'] == 'native' and s['finetune'] for s in d3)
    assert tuple(d3[0]['config']['finetune']['checkpoints']) == (10_000, 20_000)


# --- manifest + resume ---------------------------------------------------------------------------------------------
def test_manifest_frozen(tmp_path):
    specs = s1.d3_specs(base_config(), [0., 0., 0.], stub_spec)
    p = tmp_path / 'lists/d3.json'
    m = s1.freeze_manifest(p, specs, {'diagnostic': 'd3'}, provenance_fn=lambda: {'git': 'x'}, now='t')
    assert m['manifest_sha256'] == s1.manifest_sha256(specs, {'diagnostic': 'd3'}) and m['provenance'] == {'git': 'x'}
    assert s1.freeze_manifest(p, specs, {'diagnostic': 'd3'})['created_utc'] == 't'       # unchanged: kept as is
    with pytest.raises(SystemExit, match='manifest_sha256'):
        s1.freeze_manifest(p, specs, {'diagnostic': 'd3', 'extra': 1})
    with pytest.raises(SystemExit, match='list_hash'):
        s1.freeze_manifest(p, specs[:-1], {'diagnostic': 'd3'})
    d = json.loads(p.read_text())
    d['jobs'][0]['source'] = 'edited'
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match='own hash'):
        s1.freeze_manifest(p, specs, {'diagnostic': 'd3'})


def test_resume_runs_nothing_when_results_match(tmp_path, monkeypatch, capsys):
    specs = s1.d3_specs(base_config(), [0., 0., 0.], stub_spec)
    p = tmp_path / 'lists/d3.json'
    s1.freeze_manifest(p, specs, {}, now='t')
    for s in specs[:-1]:
        (a2_pilot.job_dir(tmp_path, s)).mkdir(parents=True)
        (a2_pilot.job_dir(tmp_path, s) / 'result.json').write_text(json.dumps({'job': s['job_id']}))
    (a2_pilot.job_dir(tmp_path, specs[-1])).mkdir(parents=True)
    (a2_pilot.job_dir(tmp_path, specs[-1]) / 'result.json').write_text(json.dumps({'job': 'other'}))
    assert not a2_pilot.done(tmp_path, specs[-1]) and a2_pilot.done(tmp_path, specs[0])
    launched = []
    monkeypatch.setattr(a2_pilot.subprocess, 'Popen', lambda *a, **k: launched.append(a) or (_ for _ in ()).throw(
        RuntimeError('stop')))
    monkeypatch.setattr(a2_pilot, 'actor_a1_alive', lambda: False)
    with pytest.raises(RuntimeError, match='stop'):
        a2_pilot.cmd_run(argparse.Namespace(root=str(tmp_path), list=[p], only=None, procs=4, procs_max=8, smoke=False))
    assert '1 of 6 jobs pending' in capsys.readouterr().out and len(launched) == 1
    assert specs[-1]['job_id'] in launched[0][0]


# --- job plumbing with the simulator stubbed out -------------------------------------------------------------------
def test_window_stats_and_drift():
    from rlsetup.a2 import job as J
    s = np.r_[np.linspace(900, 1200, 31), np.linspace(900, 1100, 21)]
    tr = {'s': s, 'lap_index': np.r_[np.ones(31, int), 2 * np.ones(21, int)], 'e': np.r_[np.zeros(31), np.ones(21)],
          'speed': np.full(52, 50.), 'track_position': np.zeros(52), 'track_width': np.full(52, 12.)}
    w = J.window_stats(tr, (990., 1131.), 1.)
    assert [x['lap_index'] for x in w] == [1, 2] and w[0]['n'] == 15 and w[1]['n'] == 12
    assert w[1]['e_max_m'] == 1. and w[0]['edge_margin_min_m'] == 5.
    d = J.action_drift(np.ones((4, 3)), np.zeros((4, 3)))
    assert d['mean_abs_per_dim'] == [1., 1., 1.] and math.isclose(d['max_l2'], math.sqrt(3))


class _Policy:
    def __init__(self):
        self.sd = {'w': 0}

    def state_dict(self):
        import torch as th
        return {'w': th.tensor(float(self.sd['w']))}

    def load_state_dict(self, sd):
        self.sd = {'w': float(sd['w'])}


def test_run_scored_orchestration(tmp_path, monkeypatch):
    import torch as th
    from rlsetup.a2 import job as J
    a2 = C.config_from_dict(s1.scored_config(base_config(), 10_000, (5_000, 10_000)))
    model = argparse.Namespace(policy=_Policy())
    ctx = argparse.Namespace(a2=a2, eval_env=lambda *a: object(), eval_model=lambda: model, r5_setup=None, qss_r5=None,
                             table_r5=None, report_start={}, cfg=argparse.Namespace(eval=argparse.Namespace(car_half_width_m=1.)))
    n = 40
    trace = {k: np.zeros(n) for k in J.TRACE_SAVE}
    trace.update(s=np.linspace(950, 1150, n), lap_index=np.ones(n, int), actions=np.zeros((n, 3), np.float32))

    def episode(m, env, deterministic, seed, n_laps):
        w = m.policy.sd['w']
        rep = {'n_flying': 5 if w < 20_000 else 3, 'n_flying_expected': 5, 'mean_flying_s': 84. + w / 1e5,
               'termination': 'lap_complete', 'end_s_track': 10., 'flying_s': [84.]}
        return rep, argparse.Namespace(trace=trace, obs=np.zeros((25, 4), np.float32), decisions=25)

    def sto(m, env, e):
        w = m.policy.sd['w']
        return [{'seed': i, 'clean': i != 1, 'lap_times_s': [86. + w / 1e5 + i / 100], 'termination': 'off_track' if i == 1
                 else 'lap_complete', 'end_s_track': 1060. if i == 1 else 0.} for i in range(8)]

    monkeypatch.setattr(J, 'run_episode', episode)
    monkeypatch.setattr(J, 'stochastic_laps', sto)
    monkeypatch.setattr(J, 'policy_digest', lambda p: f"d{p.sd['w']}")
    monkeypatch.setattr(J, 'mean_actions', lambda p, obs: np.full((len(obs), 3), p.sd['w'] / 1e4))
    monkeypatch.setattr(J, 'finetune', lambda ctx, *a: ({k: {'w': th.tensor(float(k))} for k in (5_000, 10_000)},
                                                         {'training_failures': [{'step': 3000, 's_track_m': 1000.}]}))
    spec = {'finetune': True, 'seed': 18}
    res = {'job': 'j', 'name': 'pert4', 'seed': 18, 'p_applied': [0.] * 15,
           'tables': {'qss_lap_s': 83., 'line_qss_lap_s': 78.}}
    r = J.run_scored(spec, a2, tmp_path, ctx, None, None, None, res, 0., log=lambda m: None)
    assert [x['step'] for x in r['snapshots']] == [5_000, 10_000] and r['status'] == 'scored'
    assert (tmp_path / 'report_trace_5k.npz').exists() and (tmp_path / 'report_trace_10k.npz').exists()
    lab = r['snapshots'][1]['label']
    assert lab['reliable'] and lab['attempts'] == 8 and math.isclose(r['label_by_step']['10000'], lab['mean7_s'])
    assert math.isclose(r['snapshots'][1]['drift']['mean_abs_per_dim'][0], 1.)
    assert r['drift_states']['n'] == 3 and json.loads((tmp_path / 'result.json').read_text())['job'] == 'j'
    rows = s1.scored_rows([r], 'd2')
    assert [x['training_failures'] for x in rows] == [[{'step': 3000, 's_track_m': 1000.}]] * 2
    assert rows[0]['sto_failures'] == [{'termination': 'off_track', 's_m': 1060.}]
    fp = s1.failure_positions(rows, (990., 1131.))
    assert fp['5k']['sto_in_window'] == 1 and fp['5k']['sto_episodes'] == 8
    bad = C.config_from_dict({**s1.scored_config(base_config()), 'eval': {**base_config()['eval'], 'sto_max': 10}})
    with pytest.raises(ValueError, match='7-clean-in-30'):
        J.run_scored(spec, bad, tmp_path, argparse.Namespace(a2=bad), None, None, None, res, 0., log=print)


def test_d1_analysis_helpers():
    def row(setup, seed, step, m, kept=False, det_full=True, end=None):
        return {'setup': setup, 'seed': seed, 'step': step, 'job': f'{setup}{seed}', 'kept': kept, 'reliable': True,
                'mean7_s': m, 'n_clean': 7, 'attempts': 7, 'det_full': det_full, 'det_end_s_m': end, 'sto_failures': []}
    rows = []
    for i, (s, a) in enumerate([('a', 86.), ('b', 86.2), ('c', 86.5), ('d', 86.9)]):
        for seed in (12, 13):
            rows += [row(s, seed, 10_000, a + .01 * seed, kept=True), row(s, seed, 20_000, a + .1, det_full=False, end=1060.)]
    a = s1.paired_20k_10k(rows)
    assert a['n'] == 8 and math.isclose(a['mean_s'], .1 - .125)
    b = s1.spearman_table(rows)
    assert b['n_setups'] == 4 and all(math.isclose(v, 1.) for v in b['spearman'].values())
    frozen = {s: {'mean7_s': 87., 'p': [i * .1] + [0.] * 14} for i, s in enumerate('abcd')}
    c = s1.gain_vs_distance(rows, frozen, [0.] * 15)
    assert math.isclose(c['10k']['spearman_distance_gain'], 1.)
    d = s1.failure_positions(rows, (990., 1131.))
    assert d['20k']['det_failures'] == 8 and d['20k']['det_in_window'] == 8 and d['10k']['det_failures'] == 0
    g = s1.gap_by_step([dict(r, setup={'a': 'pert4', 'b': 'lookup02'}.get(r['setup'], r['setup'])) for r in rows])
    assert math.isclose(g[10_000]['paired_mean_s'], .2)


# --- the real R6b job folders (read only) ----------------------------------------------------------------------------
needs_finalize = pytest.mark.skipif(not (s1.FINALIZE / 'protocol.json').exists(), reason='a2_finalize runs missing')


@needs_finalize
def test_real_sources_and_old_job_ids():
    sources, base, protocol = s1.load_sources()
    assert len(sources) == 40 and base['driver'] == s1.pinned_driver(protocol)
    assert json.dumps(C.config_from_dict(base).to_dict(), sort_keys=True) == json.dumps(base, sort_keys=True)
    for x in sources:                                                          # old job ids are unchanged
        s = x['spec']
        assert joblist.job_id(s['physical'], s['seed'], s['finetune'], s['config'], s.get('tag', '')) == s['job_id']
    names = s1.setups_by_name(sources)
    assert len(names) == 15 and set(s1.D2_SETUPS) - {s1.NATIVE} <= set(names)


@needs_finalize
def test_real_d1_list_counts():
    sources, base, _ = s1.load_sources()
    d1 = s1.d1_specs(sources, base, [0.] * 15, stub_spec)
    assert sum(s.get('kind') == 'rescore_snapshot' for s in d1) == 40 and len(d1) == 56
    assert {s['source']['step'] for s in d1 if s.get('kind')} <= {10_000, 20_000}
    for s in d1:
        a2_pilot.validate_job_id(s)


def test_compare_dirs(tmp_path):
    import a3_s1
    for d in ('a', 'b'):
        (tmp_path / d).mkdir()
        (tmp_path / d / 'result.json').write_text(json.dumps({'J': 1.5, 'wall_s': len(d) * 3., 'rec': {'wall_s': 1}}))
        (tmp_path / d / 'policy_10k.pt').write_bytes(b'w')
        np.savez_compressed(tmp_path / d / 'report_trace.npz', s=np.arange(3.))
    (tmp_path / 'b' / 'result.json').write_text(json.dumps({'J': 1.5, 'wall_s': 9., 'rec': {'wall_s': 2}}))
    assert a3_s1.compare_dirs(tmp_path / 'a', tmp_path / 'b')[0]
    np.savez_compressed(tmp_path / 'b' / 'report_trace.npz', s=np.arange(3.) + 1e-12)
    same, diff, _, _ = a3_s1.compare_dirs(tmp_path / 'a', tmp_path / 'b')
    assert not same and diff == ['report_trace.npz']


def test_drift_state_lap_must_complete():
    from rlsetup.a2 import job as J
    from rlsetup.driving.evaluate import LapReport
    obs = np.arange(41 * 2, dtype=np.float32).reshape(41, 2)
    term = {'t': 'lap_complete'}

    def episode(m, env, deterministic, seed, n_laps):
        return ({'termination': term['t'], 'end_s_track': 3967.},
                LapReport(True, [], [], term['t'], None, 40, 0., {'s': np.arange(40.)}, obs=obs))   # the real type
    ctx = argparse.Namespace(eval_env=lambda *a: None, r5_setup=None, qss_r5=None, table_r5=None, report_start={},
                             a2=argparse.Namespace(eval=argparse.Namespace(det_seed=0)))
    mp = pytest.MonkeyPatch()
    mp.setattr(J, 'run_episode', episode)
    try:
        o, info = J.drift_state_set(ctx, None, 10)
        assert len(o) == info['n'] == 5 and info['termination'] == 'lap_complete'
        assert math.isnan(info['s_m'][0]) and info['s_m'][1:] == [9., 19., 29., 39.]   # obs i follows decision i
        term['t'] = 'off_track'
        with pytest.raises(ValueError, match='off_track at s = 3967'):
            J.drift_state_set(ctx, None, 10)
    finally:
        mp.undo()
    assert C.SnapshotScoring().drift_every == 10


# --- D-1 re-score job with the simulator stubbed out (QA m2) --------------------------------------------------------
def rescore_world(tmp_path, monkeypatch, *, first_lap=86.5):
    from rlsetup.a2 import job as J, setup_map, tables
    x = fake_job(tmp_path)
    res = dict(x['result'], starts={'report': {'start_s': 1., 'start_speed': 2.}}, physical_applied=[1., 2., 3.],
               tables={'cache_key': 'key0'}, finetune=True)
    res['stochastic'] = [{'seed': 0, 'clean': True, 'lap_times_s': [86.5], 'mean_flying_s': None, 'wall_s': 1.}]
    (x['job_dir'] / 'result.json').write_text(json.dumps(res))
    src = rescore.rescore_source(x['job_dir'], res)
    a2 = C.config_from_dict(base_config())
    cur = {}
    pol = argparse.Namespace(load_state_dict=lambda sd: cur.update(sd))
    ctx = argparse.Namespace(a2=a2, report_start={'start_s': 1., 'start_speed': 2.}, r5_setup=None, track=None,
                             ref=None, cfg=argparse.Namespace(env=None), table_r5=None, cache_dir=None,
                             eval_env=lambda *a: object(), eval_model=lambda: argparse.Namespace(policy=pol))
    key = {'k': 'key0'}
    monkeypatch.setattr(rescore, 'th', argparse.Namespace(load=lambda p: {'f': Path(p).name}))
    monkeypatch.setattr(setup_map, 'setup_from_physical', lambda *a: None)
    monkeypatch.setattr(tables, 'setup_tables', lambda *a: (None, None, {'cache_key': key['k']}))
    monkeypatch.setattr(J, 'policy_digest', lambda p: {'policy_10k.pt': 'p10', 'policy_20k.pt': 'p20'}[cur['f']])
    monkeypatch.setattr(J, 'run_episode', lambda m, env, deterministic, seed, n_laps: (
        {'clean': True, 'lap_times_s': [first_lap], 'mean_flying_s': math.nan, 'wall_s': 9.}, None))   # NaN live,
                                                                                     # null as stored (write_json)
    monkeypatch.setattr(J, 'stochastic_laps', lambda m, env, e: [
        {'seed': i, 'clean': i != 2, 'lap_times_s': [86. + i / 10], 'termination': 'off_track' if i == 2 else
         'lap_complete', 'end_s_track': 1060.} for i in range(8)] if cur['f'] == 'policy_20k.pt' else [])
    spec = {'job_id': 'rs0', 'group': 'a3d1r', 'name': 'a2hold_lookup02', 'seed': 15, 'source': src}
    return spec, ctx, key


def test_rescore_snapshot_success(tmp_path, monkeypatch):
    spec, ctx, _ = rescore_world(tmp_path, monkeypatch)
    out = tmp_path / 'out'
    out.mkdir()
    r = rescore.rescore_snapshot(spec, ctx, out, log=lambda m: None)
    saved = json.loads((out / 'result.json').read_text())
    assert saved['job'] == 'rs0' and saved['step'] == 20_000 and saved['repro_check']['identical']
    assert r['label']['reliable'] and r['label']['attempts'] == 8 and r['policy_sha256'] == 'p20'
    assert saved['report_stored']['termination'] == 'off_track' and saved['report_stored']['end_s_track'] == 1061.


def test_rescore_snapshot_refuses(tmp_path, monkeypatch):
    spec, ctx, key = rescore_world(tmp_path, monkeypatch, first_lap=86.6)
    with pytest.raises(ValueError, match='does not reproduce'):
        rescore.rescore_snapshot(spec, ctx, tmp_path, log=print)
    key['k'] = 'other'
    with pytest.raises(ValueError, match='setup tables differ'):
        rescore.rescore_snapshot(spec, ctx, tmp_path, log=print)
    ctx.report_start = {'start_s': 1., 'start_speed': 2.5}
    with pytest.raises(ValueError, match='reporting start differs'):
        rescore.rescore_snapshot(spec, ctx, tmp_path, log=print)
