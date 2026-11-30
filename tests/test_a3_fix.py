"""A3-fix (docs/specs/A3_single_track_final.md "A3-fix"; rlsetup/a3/rl.py variant_config, search.assemble_batch `forced`,
scripts/a3_search.py methods rlfix / rlfix_noactor): config defaults = S4b behaviour, the radius test against a denoised
reference and its floor, the minimum distance to driven setups, the incumbent re-drive schedule, per-knob ball scales, the
feasibility filter of actor outputs, the diverse-slot (noactor) variant, and full simulated runs (budget, bounds, determinism,
resume). Same stand-ins as test_a3_rl.py: no OCD job, no A1 or C3 file."""
import json
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from rlsetup.a3 import ensemble, rl, search

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import a3_search  # noqa: E402
from test_a3_search import simulate, StubEnv, batch1_stub, qss_fn, DIM  # noqa: E402
from test_a3_rl import runtime, qss_rows, game_q1, drv_rows, RLFAST, FAST, QREF  # noqa: E402

SIGMA = 0.15                                  # sigma_seed of test_a3_search.simulate
VARIANTS = ('rlfix', 'rlfix_noactor')


def fix_cfg(name='rlfix'):
    return rl.variant_config(name, RLFAST)


@pytest.fixture
def prep(monkeypatch):
    monkeypatch.setattr(a3_search, 'RUNTIME', runtime())
    monkeypatch.setattr(a3_search, 'RL_PREP', {'qss_rows': qss_rows(), 'config': RLFAST, 'ens_cfg': FAST})


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    """One full simulated run (repeat 1) of each variant, shared by the tests below."""
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(a3_search, 'RUNTIME', runtime())
        mp.setattr(a3_search, 'RL_PREP', {'qss_rows': qss_rows(), 'config': RLFAST, 'ens_cfg': FAST})
        for m in VARIANTS:
            out[m] = simulate(tmp_path_factory.mktemp(m), m, 1)
    return out


def method_log(run, b=5):
    import pickle
    return pickle.loads((run.dir / f'method_b{b}_told.pkl').read_bytes()).log


# --- config ------------------------------------------------------------------------------------------------------------
def test_defaults_are_the_s4b_behaviour():
    c = rl.RLConfig()
    assert (c.radius_ref, c.redrive_after, c.min_dist_driven, c.knob_scale, c.actor_feasible_filter, c.slot_fill) == (
        'h_label', (), 0., None, False, 'actor')
    assert (c.r0, c.r_bounds, c.r_up, c.r_down, c.actor_dedupe) == (0.35, (0.1, 0.7), 1.5, 0.5, 0.1)
    assert rl.variant_config('rl', RLFAST) is RLFAST and rl.RL_METHODS[0] == 'rl'
    rng = np.random.default_rng(3)
    p, c0 = rng.uniform(-1, 1, DIM), np.zeros(DIM)
    q, moved = rl.ball_project(p, c0, 0.35)                            # the S4b formula
    assert moved and np.allclose(q, np.clip(p * 0.35 / np.linalg.norm(p), -1, 1))
    assert np.array_equal(rl.ball_sample(np.random.default_rng(1), c0, 0.35, 5),
                          rl.ball_sample(np.random.default_rng(1), c0, 0.35, 5, None))


def test_variant_configs():
    from rlsetup.a2 import critic_link
    a, b = fix_cfg('rlfix'), fix_cfg('rlfix_noactor')
    for c in (a, b):
        assert (c.r0, c.r_bounds, c.radius_ref, c.redrive_after, c.min_dist_driven, c.actor_feasible_filter) == (
            0.5, (0.25, 1.0), 'critic_mean', (2, 4), 0.15, True)
        assert c.r_bounds[0] > c.actor_dedupe                        # the floor is no longer the dedupe threshold
        assert (c.actor_steps, c.n_perturb, c.arm) == (RLFAST.actor_steps, RLFAST.n_perturb, RLFAST.arm)
    assert (a.slot_fill, b.slot_fill) == ('actor', 'diverse')
    assert replace(a, slot_fill='diverse') == b                      # the two variants differ only in the slot filling
    order = critic_link.knob_order()
    assert set(rl.KNOB_TIERS) == set(order) and len(order) == rl.N_KNOBS
    s = np.array(a.knob_scale)
    assert s.shape == (DIM,) and np.sqrt(np.mean(s ** 2)) == pytest.approx(1.) and np.all(s > 0)
    tier = lambda k: s[order.index(k)]                               # noqa: E731
    assert tier('aero_level') > tier('camber_rear_deg') > tier('lsd_lock_coast') == tier('camber_front_deg')
    assert tier('lsd_lock_coast') / tier('aero_level') == pytest.approx(rl.TIER_WEAK / rl.TIER_STRONG)
    with pytest.raises(ValueError):
        rl.variant_config('nope', RLFAST)
    for bad in (dict(slot_fill='x'), dict(radius_ref='x'), dict(r0=2.), dict(knob_scale=(1.,) * 3),
                dict(redrive_after=(5,)), dict(redrive_after=(0,))):
        with pytest.raises(ValueError):
            replace(RLFAST, **bad)


def test_next_radius_floor_and_reach():
    c = fix_cfg()
    assert rl.next_radius(0.5, False, c) == 0.25 and rl.next_radius(0.25, False, c) == 0.25
    assert rl.next_radius(0.5, True, c) == pytest.approx(0.75) and rl.next_radius(0.75, True, c) == 1.0
    assert rl.next_radius(1.0, True, c) == 1.0
    r = c.r0
    for _ in range(10):                                              # misses never go below the floor
        r = rl.next_radius(r, False, c)
    assert r == 0.25


# --- scaled ball -------------------------------------------------------------------------------------------------------
def test_scaled_ball():
    s = np.array(fix_cfg().knob_scale)
    c = np.linspace(-0.5, 0.5, DIM)
    S = rl.ball_sample(np.random.default_rng(0), c, 0.5, 400, s)
    assert np.all(np.abs(S) <= 1) and np.all(np.linalg.norm((S - c) / s, axis=1) <= 0.5 + 1e-12)
    assert np.all(np.abs(S - c).max(0) <= 0.5 * s + 1e-12)           # semi-axes r * scale
    far = np.full(DIM, 1.0)
    q, moved = rl.ball_project(far, c, 0.5, s)
    assert moved and np.linalg.norm((q - c) / s) == pytest.approx(0.5, rel=1e-9) and np.all(np.abs(q) <= 1)
    near = c + 0.01 * s
    q2, moved2 = rl.ball_project(near, c, 0.5, s)
    assert not moved2 and np.array_equal(q2, near)


# --- denoised reference and the radius test -----------------------------------------------------------------------------
def agent_for_observe(cfg, h_label, h_ref, labels_before=(86.2,)):
    a = rl.RLAgent(0, SIGMA, [], cfg)
    a.h_label, a.h_ref_s, a.h_labels = h_label, h_ref, list(labels_before)
    a.queue = [{'kind': 'perturbation', 'p': [0.] * DIM} for _ in range(8)]
    a.log = [{}]
    return a


def accepted(n=8, redrive=False):
    acc = [{'token': i, 'repaired': False} for i in range(n)]
    if redrive:
        acc[0] = {'token': rl.REDRIVE_TOKEN, 'repaired': False, 'redrive': True}
    return acc


def test_radius_test_uses_the_denoised_reference():
    labs = [86.5, 86.4, 86.6, 86.4, 86.5, 86.6, 86.5, 86.5]                   # best 86.4
    old = agent_for_observe(replace(RLFAST, r_bounds=(0.1, 0.7)), h_label=86.5, h_ref=86.5)   # S4b: best < 86.5 - 0.15? no
    old.observe(2, accepted(), labs)
    assert not old.log[0]['improved'] and old.r == pytest.approx(0.35 * 0.5)
    new = agent_for_observe(fix_cfg(), h_label=86.5, h_ref=86.7)                # critic mean 86.7: 86.4 < 86.7 - 0.15
    new.observe(2, accepted(), labs)
    assert new.log[0]['improved'] and new.log[0]['improved_vs_h_label'] is False and new.r == pytest.approx(0.75)
    low = agent_for_observe(fix_cfg(), h_label=86.9, h_ref=86.5)                # label above, reference below: 86.4 !< 86.35
    low.observe(2, accepted(), labs)
    assert not low.log[0]['improved'] and low.log[0]['improved_vs_h_label'] is True and low.r == 0.25
    # 'h_label' reference with the fix config = the label, whatever h_ref_s says
    same = agent_for_observe(replace(fix_cfg(), radius_ref='h_label'), h_label=86.9, h_ref=86.9)
    same.observe(2, accepted(), labs)
    assert same.log[0]['improved']


def test_redrive_label_is_not_a_new_point():
    a = agent_for_observe(fix_cfg(), h_label=86.5, h_ref=86.5, labels_before=(86.5,))
    labs = [80.0] + [86.6] * 7                                                  # a lucky re-drive label, no new best
    a.observe(3, accepted(redrive=True), labs)
    lg = a.log[0]
    assert not lg['improved'] and lg['best_label_s'] == 86.6 and lg['redrive_label_s'] == 80.0
    assert lg['h_mean_after_s'] == pytest.approx(83.25) and lg['picked'][0]['kind'] == 'redrive'
    b = agent_for_observe(fix_cfg(), h_label=86.5, h_ref=86.5, labels_before=(86.5,))
    b.observe(3, accepted(redrive=True), [None] + [86.6] * 7)                     # unreliable re-drive: no new mean
    assert b.log[0]['h_mean_after_s'] is None and b.log[0]['redrive_label_s'] is None


def test_critic_ref_s_units():
    Q, D = qss_rows(), drv_rows()
    c, _ = ensemble.fit_ensemble(Q, D, FAST, ensemble.member_seeds(0), game_q1=game_q1)
    p = np.array(D[0]['p'])
    ref, sd = rl.critic_ref_s(c, p, 86.0)
    yd, _ = c.y_np(p[None])
    assert ref == pytest.approx(86.0 * (1 + yd.mean() / 100.)) and sd == pytest.approx(yd.std() * 0.86)
    assert abs(ref - 86.0) < 3. and sd >= 0.


# --- diverse points and the assembly rules -------------------------------------------------------------------------------
def test_diverse_points_max_min():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, DIM)
    P = np.vstack([base + 0.01 * rng.standard_normal((5, DIM)),             # 5 near-identical best points
                   rng.uniform(-1, 1, (20, DIM))])
    score = np.concatenate([np.linspace(0, 0.1, 5), np.linspace(1, 2, 20)])
    sel = rl.diverse_points(P, score, 4, 64)
    assert sel[0] == 0 and len(set(sel)) == 4 and sel == rl.diverse_points(P, score, 4, 64)
    top4 = [0, 1, 2, 3]

    def mind(ix):
        return min(np.linalg.norm(P[i] - P[j]) for k, i in enumerate(ix) for j in ix[k + 1:])
    assert mind(sel) > 10 * mind(top4)                                        # spread, where the top-4 are one cluster
    assert rl.diverse_points(P, score, 4, 2) == [0, 1]                         # the pool limits the choice
    assert rl.diverse_points(P, score, 40, 64)[:4] == sel and len(rl.diverse_points(P, score, 40, 64)) == 25


def test_assemble_batch_forced_and_min_distance():
    ev = [np.zeros(DIM), np.full(DIM, 0.5)]
    near, far = np.zeros(DIM), np.zeros(DIM)
    near[0], far[0] = 0.1, 0.3                                              # 0.1 and 0.3 from the evaluated origin
    pts = [near, far, np.full(DIM, -0.5)]

    def propose(k):
        propose.i = getattr(propose, 'i', 0)
        out = [(propose.i + j, pts[(propose.i + j) % 3]) for j in range(k)]
        propose.i += k
        return out
    forced = [{'token': -1, 'p': ev[0].tolist(), 'physical': [1., 2.]}]
    acc, log = search.assemble_batch(propose, ev, ev[0], lambda p: True, n=3, forced=forced, dup_tol=0.15)
    assert acc[0]['redrive'] and acc[0]['token'] == -1 and acc[0]['physical'] == [1., 2.] and acc[0]['p'] == ev[0].tolist()
    assert log['forced'] == 1 and log['duplicates'] >= 1                     # `near` is within 0.15 of the origin
    assert all(np.linalg.norm(np.array(a['p']) - e) >= 0.15 for a in acc[1:] for e in ev)
    propose.i = 0
    acc2, log2 = search.assemble_batch(propose, ev, ev[0], lambda p: True, n=3)              # S4b default: 0.1 is accepted
    assert [a['token'] for a in acc2] == [0, 1, 2] and 'forced' not in log2 and not any('redrive' in a for a in acc2)


# --- agent behaviour on a fitted critic ----------------------------------------------------------------------------------
def b1_evals(tmp_path):
    return simulate(tmp_path, 'local', 0, budget=search.BATCH).st.evals


def test_actor_outputs_are_feasibility_filtered(tmp_path):
    ev = b1_evals(tmp_path)
    rt = runtime()
    centre = np.asarray(search.hand_over(ev, 8)['p'], float)
    rt.feasible_fn = lambda p: bool(np.linalg.norm(np.asarray(p) - centre) < 0.05)       # only H's immediate neighbourhood
    kept = rl.RLAgent(0, SIGMA, qss_rows(), fix_cfg(), FAST).bind(rt)
    kept.begin_batch(2, ev, centre)
    lg = kept.log[0]
    assert lg['actor_outputs'] == [] and lg['actor_dropped']['infeasible'] == lg['n_anchor'] > 0
    assert kept.queue == [] and lg['n_perturb_feasible'] == 0
    s4b = rl.RLAgent(0, SIGMA, qss_rows(), RLFAST, FAST).bind(rt)                      # S4b: repaired by the runner later
    s4b.begin_batch(2, ev, centre)
    assert len(s4b.log[0]['actor_outputs']) > 0 and s4b.log[0]['actor_dropped']['infeasible'] == 0


def test_min_distance_filters_candidates(tmp_path):
    ev = b1_evals(tmp_path)
    rt = runtime()
    a = rl.RLAgent(0, SIGMA, qss_rows(), fix_cfg(), FAST).bind(rt)
    centre = np.asarray(search.hand_over(ev, 8)['p'], float)
    a.begin_batch(2, ev, centre)
    M = np.array([e['p'] for e in ev])
    assert a.queue and all(c['d_nearest'] >= 0.15 - 1e-9 for c in a.queue)
    assert all(np.linalg.norm(M - np.asarray(c['p']), axis=1).min() >= 0.15 - 1e-9 for c in a.queue)
    assert a.log[0]['n_perturb_far'] <= a.log[0]['n_perturb_feasible']
    assert all(np.linalg.norm((np.asarray(c['p']) - centre) / np.array(fix_cfg().knob_scale)) <= a.r + 1e-9
               for c in a.queue)                                               # inside the scaled ball
    # a ball smaller than the distance: every candidate lies within 0.15 of the driven H and is dropped (S4b keeps them)
    tight = rl.RLAgent(0, SIGMA, qss_rows(), fix_cfg(), FAST).bind(rt)
    tight.r = 0.1
    tight.begin_batch(2, ev, centre)
    lg = tight.log[0]
    assert tight.queue == [] and lg['n_perturb_far'] == 0 and lg['n_perturb_feasible'] > 0
    assert lg['actor_dropped']['near_driven'] > 0 and lg['actor_outputs'] == []
    loose = rl.RLAgent(0, SIGMA, qss_rows(), replace(fix_cfg(), min_dist_driven=0.), FAST).bind(rt)
    loose.r = 0.1
    loose.begin_batch(2, ev, centre)
    assert len(loose.queue) > 0 and loose.log[0]['n_perturb_far'] == loose.log[0]['n_perturb_feasible']


def test_noactor_selects_diverse_slots(tmp_path):
    ev = b1_evals(tmp_path)
    a = rl.RLAgent(0, SIGMA, qss_rows(), fix_cfg('rlfix_noactor'), FAST).bind(runtime())
    a.begin_batch(2, ev, search.hand_over(ev, 8)['p'])
    lg = a.log[0]
    assert lg['actor'] is None and lg['n_anchor'] == 0 and lg['actor_outputs'] == [] and lg['actor_at_h'] is None
    kinds = [c['kind'] for c in a.queue]
    assert kinds[:4] == ['diverse'] * 4 and set(kinds[4:]) == {'perturbation'}
    div = [c for c in a.queue if c['kind'] == 'diverse']
    assert [c['diverse_rank'] for c in div] == [0, 1, 2, 3] and len(lg['diverse']) == 4
    pert = [c for c in a.queue if c['kind'] == 'perturbation']
    best = min(c['score'] for c in a.queue)
    assert div[0]['score'] == best                                              # first slot = the best-scored sample
    assert [c['score'] for c in pert] == sorted(c['score'] for c in pert)       # then perturbations by score
    P = np.array([c['p'] for c in div])
    D = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(4) * 9
    assert D.min() > 0.02
    top4 = np.array([c['p'] for c in sorted(a.queue, key=lambda c: c['score'])[:4]])
    D4 = np.linalg.norm(top4[:, None] - top4[None], axis=2) + np.eye(4) * 9
    assert D.min() >= D4.min() - 1e-12                                           # spread at least as large as the best-4's
    a.finish(ev, ev[0]['key'])
    assert a.production is None


# --- full simulated runs -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize('m', VARIANTS)
def test_full_run_budget_bounds_and_distance(runs, m):
    run = runs[m]
    ev = run.st.evals
    search.check_budget(ev, 1, search.B, [j for v in run.st.batches.values() for j in v['unused']])
    assert all(np.all(np.abs(e['p']) <= 1 + 1e-12) for e in ev)               # every driven setup inside the knob bounds
    first = {b: min(e['j'] for e in ev if e['batch'] == b) for b in range(1, 7)}
    for e in ev:
        if 2 <= e['batch'] <= 5 and e['source'] != 'redrive':
            prior = np.array([x['p'] for x in ev if x['j'] < first[e['batch']]])
            assert np.linalg.norm(prior - np.asarray(e['p']), axis=1).min() >= 0.15 - 1e-9, e['j']
    assert run.st.method == m and run.st.info['final_pick']['key'] in {e['key'] for e in ev if e['batch'] == 6}


@pytest.mark.parametrize('m', VARIANTS)
def test_redrive_schedule(runs, m):
    run = runs[m]
    ev = run.st.evals
    logs = {lg['batch']: lg for lg in method_log(run)}
    for b in (2, 3, 4, 5):
        red = [e for e in ev if e['batch'] == b and e['source'] == 'redrive']
        assert logs[b]['redrive'] == (b in (3, 5)) and len(red) == (1 if b in (3, 5) else 0)
        if not red:
            continue
        e = red[0]
        assert e['j'] == (b - 1) * 8 and e['key'] == logs[b]['h_key']              # first slot, the incumbent H(8 (b - 1))
        h = search.setup_stats(ev, (b - 1) * 8)[logs[b]['h_key']]
        assert e['physical'] == h['physical'] and e['p'] == h['p']                 # the same setup, same physical vector
        assert e['seed'] == search.eval_seed(1, e['j']) and e['seed'] not in [
            x['seed'] for x in ev if x['key'] == e['key'] and x is not e]           # a fresh seed
        picked = logs[b]['picked']
        assert picked[0]['kind'] == 'redrive' and len(picked) == 8 and logs[b]['h_n_labels'] >= 1
        assert len(search.setup_stats(ev)[e['key']]['labels']) >= 2                 # its value is the mean of >= 2 labels
        assert sum(x['kind'] != 'redrive' for x in picked) == 7
    assert sum(e['source'] == 'redrive' for e in ev) == 2                            # 2 of the 32 method slots


@pytest.mark.parametrize('m', VARIANTS)
def test_radius_log_and_reference(runs, m):
    lgs = method_log(runs[m])
    r = rl.RLConfig().r0
    cfg = fix_cfg(m)
    assert lgs[0]['r'] == 0.5
    for lg in lgs:
        assert cfg.r_bounds[0] <= lg['r'] <= cfg.r_bounds[1] and lg['radius_ref'] == 'critic_mean'
        assert lg['h_ref_s'] != lg['h_label_s'] and abs(lg['h_ref_s'] - 86.) < 3 and lg['h_ref_sd_s'] >= 0
        best = min(p['label_s'] for p in lg['picked'] if p['kind'] != 'redrive' and p['label_s'] is not None)
        assert lg['improved'] == (best < lg['h_ref_s'] - SIGMA) and lg['best_label_s'] == best
        assert lg['r_after'] == pytest.approx(rl.next_radius(lg['r'], lg['improved'], cfg))
        assert lg['n_perturb_far'] <= lg['n_perturb_feasible']


def test_variant_slots(runs):
    lgs_a, lgs_n = method_log(runs['rlfix']), method_log(runs['rlfix_noactor'])
    for lg in lgs_a:
        kinds = [p['kind'] for p in lg['picked'] if p['kind'] != 'redrive']
        assert 'diverse' not in kinds and kinds.count('actor') <= 4 and lg['slot_fill'] == 'actor'
        assert set(lg['actor_dropped']) == {'infeasible', 'near_driven', 'dedupe'} and lg['actor'] is not None
    assert any(p['kind'] == 'actor' for lg in lgs_a for p in lg['picked'])
    for lg in lgs_n:
        kinds = [p['kind'] for p in lg['picked'] if p['kind'] != 'redrive']
        assert 'actor' not in kinds and lg['actor'] is None and lg['slot_fill'] == 'diverse'
        assert kinds[:4] == ['diverse'] * 4 and set(kinds[4:]) <= {'perturbation', 'perturbation_extra'}
    assert runs['rlfix'].st.info['production'] is not None and runs['rlfix_noactor'].st.info['production'] is None


def test_variants_resume_and_determinism(tmp_path, prep, runs):
    a = runs['rlfix']
    b = simulate(tmp_path / 'b', 'rlfix', 1)
    assert json.dumps(a.st.evals, sort_keys=True) == json.dumps(b.st.evals, sort_keys=True)
    for stop in ((3, 'plan'), (5, 'plan')):                                         # a crash right after the re-drive batch is planned
        simulate(tmp_path / f'c{stop[0]}', 'rlfix_noactor', 1, stop_after=stop)
        c = simulate(tmp_path / f'c{stop[0]}', 'rlfix_noactor', 1)
        assert json.dumps(c.st.evals, sort_keys=True) == json.dumps(runs['rlfix_noactor'].st.evals, sort_keys=True)


# --- runner ------------------------------------------------------------------------------------------------------------
def test_runner_registers_the_variants(prep, tmp_path, monkeypatch):
    assert set(rl.RL_METHODS) <= set(a3_search.ALL_METHODS) and 'rl' in a3_search.ALL_METHODS
    for m, slot in (('rl', 'actor'), ('rlfix', 'actor'), ('rlfix_noactor', 'diverse')):
        agent = a3_search.new_method(m, 2, None, SIGMA)
        assert agent.cfg.slot_fill == slot and agent.cfg.radius_ref == ('h_label' if m == 'rl' else 'critic_mean')
        assert agent.forced() == [] and agent.dup_tol == (search.DUP_TOL if m == 'rl' else 0.15)
    pdir = tmp_path / 'prep'
    pdir.mkdir()
    (pdir / 'prep.json').write_text(json.dumps({'s4a': {'arm': 'lcb_1'}}))
    monkeypatch.setattr(a3_search, 'PREP', pdir)
    import argparse
    s = a3_search.s4_protocol(argparse.Namespace(methods=['rlfix', 'rlfix_noactor', 'cmaes']))
    assert set(s['rl_variants']) == {'rlfix', 'rlfix_noactor'} and s['rl_variants']['rlfix']['r_bounds'] == (0.25, 1.0)
    assert s['rl_variants']['rlfix_noactor']['slot_fill'] == 'diverse' and s['rl_config']['r_bounds'] == (0.1, 0.7)
    assert 'rl_variants' not in a3_search.s4_protocol(argparse.Namespace(methods=['rl']))      # an S4b protocol is unchanged


def test_clone_jobs(tmp_path):
    from rlsetup.runs import write_json
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    specs = [{'group': 'g', 'name': f'x{i}', 'seed': 1000 + i, 'job_id': f'id{i}'} for i in range(3)]
    for i, s in enumerate(specs):
        if i < 2:                                                                    # 0 and 1 finished in src
            d = a3_search.a2_pilot.job_dir(src, s)
            d.mkdir(parents=True)
            write_json(d / 'result.json', {'job': s['job_id']})
            (d / 'policy.pt').write_text('weights')
    own = a3_search.a2_pilot.job_dir(dst, specs[1])                                  # 1 is already finished in dst
    own.mkdir(parents=True)
    write_json(own / 'result.json', {'job': 'id1'})
    assert a3_search.clone_jobs(dst, None, specs) == 0
    assert a3_search.clone_jobs(dst, src, specs) == 1                                 # only job 0 is copied
    assert (a3_search.a2_pilot.job_dir(dst, specs[0]) / 'policy.pt').read_text() == 'weights'
    assert a3_search.a2_pilot.done(dst, specs[0]) and not a3_search.a2_pilot.done(dst, specs[2])
    assert not (own / 'policy.pt').exists()
