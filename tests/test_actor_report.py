"""A1 report: the pre-registered selection on synthetic job outputs (gates, tie -> smaller alpha, fallback, REP)."""
import json
import sys
import zlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import actor_a1 as A                                                                  # noqa: E402

N = 400


def _job(out, run, arm, crit, gain, rand=0., uni=None, feas=1., dist=.5):
    rng = np.random.default_rng(zlib.crc32(f'{run}|{arm}|{crit}'.encode()))
    person = np.arange(N) % 100 + 1000 * run
    g = gain + .01 * rng.normal(size=N)
    z = {'ctx': np.arange(N), 'person': person, 'hard_rule_mean_abs_grad': np.ones(15)}
    for pre, v in (('own', g), ('uni', g if uni is None else uni + .01 * rng.normal(size=N)),
                   ('rand', rand + .01 * rng.normal(size=N))):
        for nm in ('gbt', 'knn', 'ens'):
            z[f'{pre}_gain_{nm}'] = v
    for pre in ('own', 'uni'):
        z[f'{pre}_infeasible_before'] = rng.random(N) > feas
        z[f'{pre}_dist_over_dstar'] = np.full(N, dist)
    z.update(own_kb_neg=np.zeros(N, bool), own_lift=np.zeros(N, bool), own_feasible_after=np.ones(N, bool),
             own_edge=np.zeros(N), own_claimed=np.full(N, .3), own_disp=np.full(N, .4),
             cos_placebo_at_out=np.zeros(N), cos_placebo_at_p0=np.zeros(N))
    jid = f'run{run}_{arm}_{crit}'
    np.savez(out / 'jobs' / f'{jid}.npz', **z)
    info = {'arm': arm, 'critic': crit, 'run': run, 'lam': .1, 'G': .9, 'dstar_ref': .6, 'critic_unchanged': True,
            'train_log': {'curve': [{'disp_over_dstar_ref': .5, 'box_edge_share': 0.}]}}
    (out / 'jobs' / f'{jid}.json').write_text(json.dumps({'hash': 'x', 'info': info}))


def _setup(tmp_path):
    c3, out = tmp_path / 'c3', tmp_path / 'off'
    (c3 / 'referees').mkdir(parents=True)
    (out / 'jobs').mkdir(parents=True)
    for r in (0, 1):
        v = {nm: {'qualifies': True} for nm in ('gbt', 'knn')}
        (c3 / 'referees' / f'referees_run{r}.json').write_text(json.dumps({'info': {'validation': v}}))
    (out / 'config.json').write_text(json.dumps({'c3_td3_run': str(c3), 'fit': 'T0_E'}))
    return out


def test_selection_tie_goes_to_smaller_alpha_and_rep_confirms(tmp_path):
    out = _setup(tmp_path)
    for r in (0, 1):
        for arm, g in (('top_a1_q1', .05), ('top_a0.5_q1', .049), ('own_a2_q1', .2), ('bconly_top', .01)):
            _job(out, r, arm, 'c1', g)
            _job(out, r, arm, 'c3', g)
            _job(out, r, arm, 'pl', 0.)
        # own_a2_q1 has the best primary but fails gate (iii) feasibility
        _job(out, r, 'own_a2_q1', 'c1', .2, feas=.5)
    sel = A.report(out, n_boot=200)['selection']
    assert 'own_a2_q1' not in sel['eligible'] and {'top_a1_q1', 'top_a0.5_q1'} <= set(sel['eligible'])
    assert sel['winner'] == 'top_a0.5_q1' and sel['confirmed_on_REP'] is True and sel['fallback'] is None


def test_selection_fallback_when_nothing_eligible(tmp_path):
    out = _setup(tmp_path)
    for r in (0, 1):
        for arm in ('top_a1_q1', 'bconly_top'):
            for c in ('c1', 'c3', 'pl'):
                _job(out, r, arm, c, .02, rand=.02)        # never beats its random control / placebo
    sel = A.report(out, n_boot=200)['selection']
    assert sel['winner'] is None and sel['delivered_arm'] == 'bconly_top' and sel['confirmed_on_REP'] is None
