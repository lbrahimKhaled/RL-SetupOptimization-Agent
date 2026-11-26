"""A3 S5: the pre-registered final evaluation (docs/specs/A3_single_track_final.md §7.1-§7.5). Pure numpy/scipy:
list building from the S4 run states, de-duplication, seed pairing, the reach rule / N_bar per run and the final
gates. The OCD side (specs, scheduler, job results) is in scripts/a3_s5.py.

Units / conventions: a label is the 7-clean-in-30 stochastic mean lap time [s] at K* (lower = faster), None when
unreliable (< 7 clean in 30, a crashed job after its one retry, or an infeasible setup). p = the 15 critic knobs
normalised to [-1, 1]; distances are Euclidean in p. Gaps g = label(reference) - label(H) [s], > 0 = H faster;
g% = 100 g / mean label of the reference on the same seeds. Contrasts d = label(X) - label(RL) [s], > 0 = RL faster.

S5-final (§7.1): every S5-final entry, in the order REFERENCES, ZERO, driven picks (method x repeat), QSS-CMA picks,
RL production outputs. An entry within DUP_TOL of an earlier setup is that setup (one job set, its name is an
alias). Seeds 900-909.
S5-curve (§7.2): every H(m, r, n), n < the last budget, by curves.retest_setups (mapped onto an S5-final setup within
DUP_TOL, else one curve setup per DUP_TOL cluster). Seeds 900-903. Curve and final jobs share (setup, seed) through
that mapping: a curve point on an S5-final setup reads its 10 final seeds.
Reach rule, N_bar, bars: curves.reach / curves.n_bar with the bar, delta and claim count frozen in the S4 manifest.
"""
import math
import numpy as np
from . import search, curves

DRIVEN = ('rl', 'cmaes', 'turbo')            # driven search methods in S5 (a3_s4b); local random search was dropped
QSSCMA = 'qsscma'                            # from the old S4 root (a3_s4), complete by its design (B = 16)
METHODS = DRIVEN + (QSSCMA,)
REFERENCES = ('native', 'lookup01', 'lookup02', 'pert4', 'residual_actor')
ZERO = ('z_rl', 'z_qss', 'a1_median')
BAR_REF, NATIVE = 'lookup02', 'native'
CONTRASTS = ('cmaes', 'turbo', 'qsscma', 'native', 'pert4')   # §7.5 'reported, not gated' (+ the cmaes gate)
ZERO_TABLE = ('lookup01', 'a1_median', 'z_qss', 'z_rl')
B_MIN_REPEATS = 3                            # §7.5 (b): g_r >= bar in at least 3 of 5 repeats (spec text)
FINAL_GROUP, FINAL_TAG = 'a3s5f', 'a3-s5-final'
GRID = {m: curves.G_DRIVEN for m in DRIVEN} | {QSSCMA: curves.G_QSSCMA}


def last_n(method):
    return GRID[method][-1]


def pick_name(method, r):
    return f'pick_{method}_r{r}'


def prod_name(r):
    return f'prod_rl_r{r}'


# --- S5-final list ---------------------------------------------------------------------------------------------------
def final_entries(refs, zero, picks, production):
    """Ordered S5-final entries [{'name', 'role', 'p', 'physical'}]. refs / zero: {name: {'p', 'physical'}} with the
    names of REFERENCES / ZERO; picks: {(method, repeat): {'p', 'physical'} or None (no pick)}; production:
    {repeat: {'p', 'physical'} or None}."""
    out = []
    for role, names, src in (('reference', REFERENCES, refs), ('zero', ZERO, zero)):
        for n in names:
            out.append({'name': n, 'role': role, 'p': list(src[n]['p']), 'physical': list(src[n]['physical'])})
    for m in METHODS:
        for (mm, r), x in sorted(picks.items()):
            if mm == m and x is not None:
                out.append({'name': pick_name(m, r), 'role': 'pick', 'method': m, 'repeat': r, 'p': list(x['p']),
                            'physical': list(x['physical'])})
    for r, x in sorted(production.items()):
        if x is not None:
            out.append({'name': prod_name(r), 'role': 'production', 'method': 'rl', 'repeat': r, 'p': list(x['p']),
                        'physical': list(x['physical'])})
    return out


def dedupe(entries, tol=search.DUP_TOL):
    """(setups, alias). An entry within tol of an earlier setup (nearest) is that setup; setups keep the first
    entry's name, p and physical. setups = [{'name', 'p', 'physical', 'entries': [names]}]; alias {entry: setup}."""
    setups, alias = [], {}
    for e in entries:
        p = np.asarray(e['p'], float)
        d = [np.linalg.norm(p - np.asarray(s['p'], float)) for s in setups]
        if d and min(d) < tol:
            s = setups[int(np.argmin(d))]
            s['entries'].append(e['name'])
        else:
            s = {'name': e['name'], 'p': e['p'], 'physical': e['physical'], 'entries': [e['name']]}
            setups.append(s)
        alias[e['name']] = s['name']
    return setups, alias


def plan(refs, zero, states, tol=search.DUP_TOL, missing_pick=None):
    """Both S5 lists from the S4 states. states: {(method, repeat): search.RunState}; missing_pick: {(method, r):
    {'key', 'p', 'physical'}} replacing a run whose final pick is None (default: none, the §5 rule). Returns
    {'entries', 'final_setups', 'alias', 'curve_setups', 'curve_map', 'handover'}. curve_map {(m, r, n): ('final',
    setup name) or ('curve', index)} covers every n of G_m that has a setup (n = last -> the pick)."""
    missing_pick = missing_pick or {}
    picks, production, cv = {}, {}, {}
    for (m, r), st in sorted(states.items()):
        fp = st.info.get('final_pick') or missing_pick.get((m, r))
        picks[(m, r)] = fp and {'p': fp['p'], 'physical': fp['physical']}
        if m == 'rl':
            pr = st.info.get('production')
            production[r] = pr and {'p': pr['p'], 'physical': pr['physical']}
        cv[(m, r)] = curves.handover_curve(st.evals, fp and fp['key'], m)
        if fp is not None and cv[(m, r)][-1]['p'] is None:          # a substituted pick not among the evals' stats
            cv[(m, r)][-1].update(p=fp['p'], physical=fp['physical'], key=fp['key'])
    entries = final_entries(refs, zero, picks, production)
    final_setups, alias = dedupe(entries, tol)
    csetups, cmap = curves.retest_setups(cv, [s['p'] for s in final_setups], tol)
    curve_map = {k: ('final', final_setups[i]['name']) if kind == 'final' else ('curve', i)
                 for k, (kind, i) in cmap.items()}
    for (m, r), x in picks.items():
        if x is not None:
            curve_map[(m, r, last_n(m))] = ('final', alias[pick_name(m, r)])
    return {'entries': entries, 'final_setups': final_setups, 'alias': alias, 'curve_setups': csetups,
            'curve_map': curve_map, 'handover': cv}


def map_key(k):
    return '|'.join(map(str, k))


def unmap_key(s):
    m, r, n = s.split('|')
    return m, int(r), int(n)


# --- paired statistics -----------------------------------------------------------------------------------------------
def t_interval(x, level=.95, sided=2):
    """(mean, sd, n, [lo, hi]) of a one-sample t interval (sided=1: [lower bound, inf])."""
    from scipy.stats import t as student_t
    x = [float(v) for v in x if v is not None and math.isfinite(v)]
    n = len(x)
    m = float(np.mean(x)) if n else math.nan
    sd = float(np.std(x, ddof=1)) if n > 1 else math.nan
    if n < 2:
        return m, sd, n, [math.nan, math.nan]
    q = student_t.ppf(level if sided == 1 else .5 + level / 2, n - 1) * sd / math.sqrt(n)
    return m, sd, n, ([m - q, math.inf] if sided == 1 else [m - q, m + q])


def paired(ref, h, seeds):
    """g = ref - h per seed (both labelled) over `seeds`: {'mean_s', 'pct', 'sd_s', 'n_pairs', 'ci95_s'}."""
    d = [ref[s] - h[s] for s in seeds if ref.get(s) is not None and h.get(s) is not None]
    rm = [ref[s] for s in seeds if ref.get(s) is not None and h.get(s) is not None]
    m, sd, n, ci = t_interval(d)
    return {'mean_s': m, 'pct': 100. * m / float(np.mean(rm)) if n else math.nan, 'sd_s': sd, 'n_pairs': n,
            'ci95_s': ci}


def fresh(labels, seeds):
    """{seed: label or None} of one setup on `seeds` (missing = None)."""
    return {s: labels.get(s) for s in seeds}


# --- curves and N_bar (§7.3, §7.4) -----------------------------------------------------------------------------------
def point_labels(kind_ref, labels, final_seeds, curve_seeds):
    """Fresh labels of one curve point: an S5-final setup reads its final seeds, a curve setup its curve seeds.
    kind_ref = ('final', name) or ('curve', name); labels {setup name: {seed: label}}."""
    kind, name = kind_ref
    return fresh(labels.get(name, {}), final_seeds if kind == 'final' else curve_seeds)


def run_points(m, r, curve_map, curve_names, labels, handover, final_seeds, curve_seeds, bar_s):
    """Per n in G_m: {'n', 'setup', 'kind', 'reach' (vs lookup02), 'g_ref', 'g_native', 'fresh_mean_s',
    'in_search_mean_s', 'winners_curse_s'}; a budget without a setup has setup None and is not reached."""
    ref, nat = labels.get(BAR_REF, {}), labels.get(NATIVE, {})
    ins = {x['n']: x['in_search_mean_s'] for x in handover}
    out = []
    for n in GRID[m]:
        k = curve_map.get((m, r, n))
        if k is None:
            out.append({'n': n, 'setup': None, 'kind': None, 'reach': {'reached': False, 'reliable': False},
                        'g_ref': None, 'g_native': None, 'fresh_mean_s': None, 'in_search_mean_s': ins.get(n),
                        'winners_curse_s': None})
            continue
        kind, i = k
        name = i if kind == 'final' else curve_names[i]
        fh = point_labels((kind, name), labels, final_seeds, curve_seeds)
        seeds = sorted(fh)
        lab = [v for v in fh.values() if v is not None]
        fm = float(np.mean(lab)) if lab else None
        out.append({'n': n, 'setup': name, 'kind': kind, 'n_seeds': len(seeds),
                    'reach': curves.reach(fh, fresh(ref, seeds), bar_s),
                    'g_ref': paired(ref, fh, seeds), 'g_native': paired(nat, fh, seeds), 'fresh_mean_s': fm,
                    'in_search_mean_s': ins.get(n),
                    'winners_curse_s': (ins[n] - fm) if (ins.get(n) is not None and fm is not None) else None})
    return out


def method_summary(m, nbars, n_runs):
    """§7.4 per method: values, share reached by each n, median ('> last' if fewer than half reach), ERT."""
    G, last = GRID[m], last_n(m)
    vals = [nbars.get(r) for r in range(n_runs)]
    reached = [v for v in vals if v is not None]
    share = {n: sum(v is not None and v <= n for v in vals) / n_runs for n in G}
    srt = sorted(v if v is not None else math.inf for v in vals)
    med = srt[n_runs // 2] if n_runs % 2 else .5 * (srt[n_runs // 2 - 1] + srt[n_runs // 2])
    used = sum(v if v is not None else last for v in vals)
    return {'n_bar': vals, 'share_reached_by_n': share, 'n_reached': len(reached),
            'median': (f'> {last}' if not math.isfinite(med) else med),
            'ert': (used / len(reached)) if reached else None, 'ert_censor': last}


def compare_n(a, b, censor_a, censor_b):
    """Paired comparison of 'driven setups needed' (None = not reached, i.e. > its censor). Returns 'lower' (a
    needs fewer), 'higher', 'tie' or 'undetermined' (a censored value cannot be ordered against the other)."""
    if a is not None and b is not None:
        return 'lower' if a < b else ('higher' if a > b else 'tie')
    if a is None and b is None:
        return 'tie' if censor_a == censor_b else 'undetermined'
    if b is None:
        return 'lower' if a <= censor_b else 'undetermined'
    return 'higher' if b <= censor_a else 'undetermined'


def sign_test_p(wins, losses):
    """One-sided sign-test p = P(Bin(wins + losses, 1/2) >= wins); ties and undetermined pairs dropped."""
    from scipy.stats import binom
    n = wins + losses
    return float(binom.sf(wins - 1, n, .5)) if n else math.nan


def claim(n_rl, n_x, x, claim_min):
    """'RL needs fewer driven setups than X' (§0b (2)): N*_RL(r) < N_bar(X, r) in >= claim_min repeats."""
    cmp = [compare_n(a, b, last_n('rl'), last_n(x)) for a, b in zip(n_rl, n_x)]
    w, l = cmp.count('lower'), cmp.count('higher')
    return {'per_repeat': cmp, 'rl_lower': w, 'rl_higher': l, 'ties': cmp.count('tie'),
            'undetermined': cmp.count('undetermined'), 'claim': w >= claim_min, 'sign_test_p': sign_test_p(w, l)}


# --- final-budget gates (§7.5) ---------------------------------------------------------------------------------------
def setup_row(labels, results_meta, seeds, pending=()):
    """Per S5-final setup: mean over labelled seeds, clean rate (pooled n_clean / attempts), unlabelled count
    (pending seeds included), unreliable (>= 2 unlabelled of 10), det full-lap count and mean flying lap [s].
    results_meta {seed: {'n_clean', 'attempts', 'det_full', 'det_mean_s'}}; pending: seeds not yet run."""
    lab = [labels.get(s) for s in seeds]
    ok = [x for x in lab if x is not None]
    mt = [results_meta[s] for s in seeds if s in results_meta]
    att = sum(x['attempts'] for x in mt)
    det = [x['det_mean_s'] for x in mt if x['det_full'] and x['det_mean_s'] is not None]
    n_un = sum(x is None for x in lab)
    return {'mean_s': float(np.mean(ok)) if ok else None, 'n_labelled': len(ok), 'n_unlabelled': n_un,
            'unreliable': n_un >= 2, 'clean_rate': (sum(x['n_clean'] for x in mt) / att) if att else None,
            'n_pending': sum(s in pending for s in seeds), 'n_results': len(mt), 'det_full': sum(bool(x['det_full']) for x in mt),
            'det_mean_s': float(np.mean(det)) if det else None}


def contrast(x_name_of, rl_name_of, labels, seeds, unreliable, n_repeats, sided_bound=.95):
    """d_r = mean over paired seeds of label(X_r) - label(RL_r) per repeat, then a one-sample t over repeats.
    x_name_of / rl_name_of: repeat -> S5-final setup name or None. Returns per-repeat paired stats (df 9) and
    the repeat-level mean, two-sided 95 % CI and one-sided 95 % lower bound (df = repeats - 1)."""
    per = []
    for r in range(n_repeats):
        xn, rn = x_name_of(r), rl_name_of(r)
        if xn is None or rn is None:
            per.append({'repeat': r, 'x': xn, 'rl': rn, 'd': None, 'reliable': False})
            continue
        st = paired(labels.get(xn, {}), labels.get(rn, {}), seeds)
        per.append({'repeat': r, 'x': xn, 'rl': rn, 'd': st,
                    'reliable': not (unreliable.get(xn, True) or unreliable.get(rn, True))})
    d = [p['d']['mean_s'] for p in per if p['d'] is not None]
    m, sd, n, ci = t_interval(d)
    lb = t_interval(d, sided_bound, sided=1)[3][0]
    return {'per_repeat': per, 'mean_s': m, 'sd_s': sd, 'n_repeats': n, 'ci95_s': ci, 'lower95_one_sided_s': lb,
            'all_reliable': all(p['reliable'] for p in per)}


def bar_gate(rl_name_of, labels, seeds, unreliable, n_repeats, bar_s, min_repeats=B_MIN_REPEATS):
    """§7.5 (b): g_r = label(lookup02) - label(RL pick r) per repeat; pooled mean >= bar with the two-sided 95 % t
    lower end > 0 (df = repeats - 1), and g_r >= bar in >= min_repeats repeats (an unreliable or missing RL pick
    fails its repeat)."""
    per = []
    for r in range(n_repeats):
        rn = rl_name_of(r)
        g = paired(labels.get(BAR_REF, {}), labels.get(rn, {}), seeds) if rn else None
        rel = rn is not None and not unreliable.get(rn, True)
        per.append({'repeat': r, 'rl': rn, 'g': g, 'reliable': rel,
                    'passes_repeat': bool(rel and g is not None and g['n_pairs'] and g['mean_s'] >= bar_s)})
    gs = [p['g']['mean_s'] for p in per if p['g'] is not None]
    m, sd, n, ci = t_interval(gs)
    k = sum(p['passes_repeat'] for p in per)
    ok = bool(n == n_repeats and m >= bar_s and ci[0] > 0 and k >= min_repeats)
    return {'per_repeat': per, 'mean_g_s': m, 'sd_s': sd, 'n_repeats': n, 'ci95_s': ci, 'n_repeats_at_bar': k,
            'passes': ok}


# --- the whole analysis ------------------------------------------------------------------------------------------
def analyse(P, labels, meta, nrep=search.N_REPEATS, pending=None):
    """Everything of §7.3-§7.5. P = the S5 manifest protocol; labels {setup: {seed: label or None}} (a seed absent =
    no result yet); meta {setup: {seed: setup_row meta}}; pending {setup: set of seeds not yet run}."""
    rules, fs, cs = P['rules'], tuple(P['final_seeds']), tuple(P['curve_seeds'])
    bar, delta = rules['bar_s'], rules['delta_s']
    alias = P['alias']
    cmap = {unmap_key(k): tuple(v) for k, v in P['curve_map'].items()}
    cnames = [c['name'] for c in P['curve_setups']]
    pending = pending or {}
    finals = {s['name']: setup_row(labels.get(s['name'], {}), meta.get(s['name'], {}), fs,
                                   pending.get(s['name'], ()))
              for s in P['final_setups']}
    unrel = {n: r['unreliable'] for n, r in finals.items()}
    runs, nbars = {}, {m: {} for m in METHODS}
    for m in METHODS:
        for r in range(nrep):
            ho = P['handover'][f'{m}|{r}']
            pts = run_points(m, r, cmap, cnames, labels, ho, fs, cs, bar)
            nb = curves.n_bar({p['n']: p['reach']['reached'] for p in pts}, GRID[m])
            runs[f'{m}|{r}'] = {'points': pts, 'n_bar': nb}
            nbars[m][r] = nb
    zero = {}
    for z in ZERO_TABLE:
        n = alias[z]
        h = fresh(labels.get(n, {}), fs)
        zero[z] = {'setup': n, 'reach': curves.reach(h, fresh(labels.get(BAR_REF, {}), fs), bar),
                   'g_ref': paired(labels.get(BAR_REF, {}), h, fs),
                   'g_native': paired(labels.get(NATIVE, {}), h, fs), 'row': finals[n]}
    z_pass = zero['z_rl']['reach']['reached']
    n_star = [0 if z_pass else nbars['rl'][r] for r in range(nrep)]
    summary = {m: method_summary(m, nbars[m], nrep) for m in METHODS}
    summary['rl_star'] = method_summary('rl', dict(enumerate(n_star)), nrep)
    claims = {x: claim(n_star, [nbars[x][r] for r in range(nrep)], x, rules['claim_min_repeats'])
              for x in ('cmaes', 'turbo', 'qsscma')}
    pick = {m: (lambda r, m=m: alias.get(pick_name(m, r))) for m in METHODS}
    xs = {'cmaes': pick['cmaes'], 'turbo': pick['turbo'], 'qsscma': pick['qsscma'],
          'native': lambda r: alias[NATIVE], 'pert4': lambda r: alias['pert4'],
          'rl_production': lambda r: alias.get(prod_name(r))}
    con = {x: contrast(f, pick['rl'], labels, fs, unrel, nrep) for x, f in xs.items()}
    a = con['cmaes']
    gate_a = {'delta_s': delta, 'lower95_one_sided_s': a['lower95_one_sided_s'],
              'matches': bool(a['n_repeats'] == nrep and a['lower95_one_sided_s'] > -delta),
              'beats': bool(a['n_repeats'] == nrep and a['lower95_one_sided_s'] > 0),
              'all_picks_reliable': a['all_reliable']}
    gate_b = bar_gate(pick['rl'], labels, fs, unrel, nrep, bar)
    curves_by_method = {}
    for m in METHODS:
        by_n = {}
        for n in GRID[m]:
            pts = [runs[f'{m}|{r}']['points'][GRID[m].index(n)] for r in range(nrep)]
            by_n[n] = {}
            for k in ('g_ref', 'g_native'):
                v = [p[k]['mean_s'] if p[k] and p[k]['n_pairs'] else None for p in pts]
                ok = [x for x in v if x is not None]
                by_n[n].update({f'{k}_s': v, f'{k}_median_s': float(np.median(ok)) if ok else None,
                                f'{k}_mean_s': float(np.mean(ok)) if ok else None})
            w = [p['winners_curse_s'] for p in pts]
            wk = [x for x in w if x is not None]
            by_n[n].update({'in_search_s': [p['in_search_mean_s'] for p in pts], 'winners_curse_s': w,
                            'winners_curse_mean_s': float(np.mean(wk)) if wk else None})
        curves_by_method[m] = by_n
    return {'rules': rules, 'final_seeds': list(fs), 'curve_seeds': list(cs), 'final_setups': finals,
            'runs': runs, 'curves': curves_by_method, 'zero_driven': zero, 'n_star_rl': n_star,
            'n_bar_summary': summary, 'claims': claims, 'contrasts': con,
            'gates': {'a_vs_cmaes': gate_a, 'b_bar': gate_b, 'success': bool(gate_a['matches'] and gate_b['passes'])}}
