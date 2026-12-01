"""scripts/a3_s5_compare.py: the a3_s5 / a3_s5fix comparison table (pre-registered pace g vs lookup02 and the post hoc
fastest-lap metric). Synthetic roots; one regression check against the stored a3_s5 numbers of spec §0b (7)."""
import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import a3_s5_compare as cmp                      # noqa: E402

SEEDS = list(range(900, 910))


def make_root(root, setups, alias, label_of):
    """setups: names with a job per seed; label_of(name, seed) -> (label or None, [7 laps], [flying laps])."""
    jobs = [{'job_id': f'{n}{s}', 'group': 'a3s5f', 'name': n, 'seed': s} for n in setups for s in SEEDS]
    (root / 'lists').mkdir(parents=True)
    (root / 'lists' / 's5_final.json').write_text(json.dumps({'jobs': jobs}))
    (root / 'manifest.json').write_text(json.dumps({'protocol': {'alias': alias, 'final_seeds': SEEDS,
                                                                 'rules': {'bar_s': .4}}}))
    for j in jobs:
        lab, laps, fly = label_of(j['name'], j['seed'])
        d = root / 'jobs' / f"a3s5f_{j['name']}_s{j['seed']}_{j['job_id']}"
        d.mkdir(parents=True)
        snap = {'step': 10000, 'label': {'reliable': lab is not None, 'mean7_s': lab, 'laps_s': laps, 'n_clean': 7, 'attempts': 7},
                'report': {'flying_s': fly, 'n_flying': len(fly), 'n_flying_expected': 5}}
        (d / 'result.json').write_text(json.dumps({'job': j['job_id'], 'status': 'scored', 'snapshots': [snap]}))


def lab_fn(means, fast):
    """label = means[name] + .01 seed offset; fastest laps: stoch = fast[name][0] - .1 on seed 903, det fast[name][1]."""
    def f(n, s):
        m = means[n] + .01 * (s - 900)
        laps = [m + .2 * i / 7 for i in range(7)]
        fly = [fast[n][1] + .3 * i for i in range(5)]
        if s == 903:
            laps[0] = fast[n][0]
            fly[1] = fast[n][1] - .2
        return m, laps, fly
    return f


def test_compare_gap_fastest_laps_and_welch(tmp_path):
    ref_names = ('lookup02', 'native', 'lookup01', 'pert4', 'residual_actor')
    alias = {n: n for n in ref_names} | {f'pick_{m}_r{r}': f'pick_{m}_r{r}' for m in cmp.METHODS_S5 for r in range(5)
                                         if not (m == 'qsscma' and r == 4)}
    names = sorted(set(alias.values()))
    means = {n: 87.0 for n in names} | {f'pick_rl_r{r}': 86.5 - .1 * r for r in range(5)}
    fast = {n: (86.0, 84.0) for n in names} | {f'pick_rl_r{r}': (85.5 - .1 * r, 83.5 - .1 * r) for r in range(5)}
    make_root(tmp_path / 's5', names, alias, lab_fn(means, fast))
    fix_alias = {f'pick_{m}_r{r}': f'pick_{m}_r{r}' for m in cmp.METHODS_FIX for r in range(5)}
    fnames = sorted(fix_alias.values())
    fmeans = {n: 86.0 for n in fnames}
    ffast = {n: (85.0, 83.0) for n in fnames}
    make_root(tmp_path / 'fix', fnames, fix_alias, lab_fn(fmeans, ffast))
    res = cmp.compare(tmp_path / 's5', tmp_path / 'fix')
    rl, fx = res['methods']['rl'], res['methods']['rlfix']
    assert res['complete'] and res['seeds'] == SEEDS
    assert rl['g_s'] == pytest.approx([.5 + .1 * r for r in range(5)]) and rl['n_at_bar'] == 5
    assert fx['g_mean_s'] == pytest.approx(1.0) and fx['unreliable'] == [False] * 5
    assert rl['fast_sto_best_s'] == pytest.approx(85.1) and rl['fast_det_best_s'] == pytest.approx(82.9)
    assert rl['fast_det_mean_s'] == pytest.approx(sum(83.3 - .1 * r for r in range(5)) / 5)
    assert fx['fast_det_s'] == [pytest.approx(82.8)] * 5 and fx['fast_sto_s'] == [pytest.approx(85.0)] * 5
    d, ci, df = fx['vs_rl']['g_s']
    assert d == pytest.approx(1.0 - .7) and ci[0] < d < ci[1] and df > 0
    assert res['methods']['qsscma']['n_picks'] == 4 and res['methods']['qsscma']['g_s'][4] is None
    assert res['lookup02']['fast_det_s'] == pytest.approx(83.8) and res['references']['native']['g']['mean_s'] == pytest.approx(0)
    t = cmp.text(res)
    assert 'rlfix_noactor' in t and 'FASTEST LAP' in t and 'INCOMPLETE' not in t


def test_partial_or_missing_fix_root_is_marked_not_an_error(tmp_path):
    ref_names = ('lookup02', 'native', 'lookup01', 'pert4', 'residual_actor')
    alias = {n: n for n in ref_names} | {f'pick_{m}_r{r}': 'lookup02' for m in cmp.METHODS_S5 for r in range(5)}
    make_root(tmp_path / 's5', ref_names, alias, lab_fn({n: 87.0 for n in ref_names}, {n: (86., 84.) for n in ref_names}))
    res = cmp.compare(tmp_path / 's5', None)
    assert not res['complete'] and 'rlfix' not in res['methods'] and 'INCOMPLETE' in cmp.text(res)
    assert res['methods']['rl']['g_mean_s'] == pytest.approx(0)
    # a fix root whose jobs have not run yet: rows exist, nothing labelled, every pick unreliable
    fa = {f'pick_{m}_r{r}': f'pick_{m}_r{r}' for m in cmp.METHODS_FIX for r in range(5)}
    (tmp_path / 'fix' / 'lists').mkdir(parents=True)
    jobs = [{'job_id': f'{n}{s}', 'group': 'a3s5f', 'name': n, 'seed': s} for n in fa for s in SEEDS]
    (tmp_path / 'fix' / 'lists' / 's5_final.json').write_text(json.dumps({'jobs': jobs}))
    (tmp_path / 'fix' / 'manifest.json').write_text(json.dumps({'protocol': {'alias': fa, 'final_seeds': SEEDS,
                                                                             'rules': {'bar_s': .4}}}))
    res = cmp.compare(tmp_path / 's5', tmp_path / 'fix')
    fx = res['methods']['rlfix']
    assert not res['complete'] and fx['g_mean_s'] is None and fx['unreliable'] == [True] * 5 and fx['fast_det_best_s'] is None
    cmp.text(res)


REAL = Path(__file__).resolve().parents[1] / 'runs/a2_pilot/a3_s5'


@pytest.mark.skipif(not (REAL / 'manifest.json').exists(), reason='needs the stored a3_s5 root')
def test_reproduces_the_closed_a3_numbers_of_the_spec():
    """Spec §0b (7): RL 83.40 det / 85.80 stoch best of 5, per-repeat mean 83.86 / 86.00; TuRBO 83.92 / 85.99; CMA-ES
    84.16 / 86.17; lookup02 84.23 / 86.35; pre-registered RL +0.23 s vs lookup02."""
    res = cmp.compare(REAL, None)
    m = res['methods']
    assert (round(m['rl']['fast_det_best_s'], 2), round(m['rl']['fast_sto_best_s'], 2)) == (83.40, 85.80)
    assert [round(m[k][f'fast_{x}_mean_s'], 2) for k in ('rl', 'turbo', 'cmaes') for x in ('det', 'sto')] == \
        [83.86, 86.00, 83.92, 85.99, 84.16, 86.17]
    assert (round(res['lookup02']['fast_det_s'], 2), round(res['lookup02']['fast_sto_s'], 2)) == (84.23, 86.35)
    assert round(m['rl']['g_mean_s'], 2) == 0.23
