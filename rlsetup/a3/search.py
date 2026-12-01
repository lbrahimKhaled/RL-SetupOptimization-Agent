"""A3 S3: budget accounting, common seeds, hand-over rule, batch assembly and per-batch run state shared by every
driven search method (docs/specs/A3_single_track_final.md §5). Pure numpy; the optimisers are in `baselines`, the
jobs run through the A2 scheduler (scripts/a3_search.py).

Units / conventions: p = the 15 critic knobs normalised to [-1, 1] (critic KNOB_ORDER); a label is the
7-clean-in-30 stochastic mean lap time [s] at K* (lower = faster), None when unreliable (< 7 clean in 30; A2
decision 0.1). Distances are Euclidean in p.

Budget: B = 48 driven evaluations = 6 batches of 8; evaluation index j = 0..47, batch b = j // 8 + 1. Batch 1 = the
shared top-8 game setups, batches 2-5 the method's, batch 6 the confirmation (top-4 reliable setups by mean label,
2 more seeds each). QSS-CMA uses 16 (batch 1 + its 8 confirmation jobs, j = 8..15).
Seeds: fine-tune seed of (repeat r, index j) = 1000 + 100 r + j for every method (common random numbers by index);
optimiser RNG seed = r + 1; 900-909 are reserved for S5 and never used here.
H(n): after n evaluations, the setup whose labels so far are all reliable with the lowest mean label (ties: the one
driven first). H(48) is the final pick: the best mean label among the batch-6 setups.
Feasibility: an infeasible proposal is bisected toward the incumbent H(n) (the largest feasible fraction of the
step); the repaired point is driven. Repairs and duplicates (< 0.02 from an evaluated point or from a point already
in the batch) cost no budget; a duplicate is dropped and the method proposes again.
"""
from dataclasses import dataclass, field, asdict
import json
import math
import os
from pathlib import Path
import numpy as np
from ..runs import replace_file

B = 48
BATCH = 8
N_BATCHES = B // BATCH              # 6
METHOD_BATCHES = (2, 3, 4, 5)
CONFIRM_BATCH = 6
N_CONFIRM, CONFIRM_SEEDS = 4, 2     # batch 6 = 4 setups x 2 seeds
QSSCMA_B = 16
N_REPEATS = 5
SEED0, SEED_STRIDE = 1000, 100
S5_SEEDS = tuple(range(900, 910))
# A3-confirm (spec "A3-confirm"): new repeats, the methods run on them and the fresh S5 re-test seeds. 920-929, not
# 910-919: the fine-tune seeds its ENV_SPAN envs seed + 0..ENV_SPAN-1, so 910-912 would share env seeds with seed 909.
CONFIRM_REPEATS = tuple(range(N_REPEATS, 2 * N_REPEATS))
CONFIRM_METHODS = ('rlfix', 'rlfix_noactor', 'turbo')
CONFIRM_S5_SEEDS = tuple(range(920, 930))
ENV_SPAN = 4                        # A2 FineTune.n_envs: job seed s seeds its envs s .. s + 3 at the first reset
DUP_TOL = 0.02                      # p units: closer than this to an evaluated point = the same setup
STEP_SIGMA = 0.09                   # per-knob step of CMA sigma0 and local random search (norm ~ 0.09 sqrt(15) = 0.35)
N_BISECT = 10                       # bisection steps of a repair (step fraction resolved to 2^-10)
MAX_PROPOSALS = 500                 # per batch; more means the method only proposes duplicates (raise)


def eval_seed(r, j):
    """Fine-tune seed of evaluation j in repeat r (spec §5)."""
    if not (0 <= int(j) < SEED_STRIDE and int(r) >= 0):
        raise ValueError(f'bad (repeat, index) ({r}, {j})')
    s = SEED0 + SEED_STRIDE * int(r) + int(j)
    if s in S5_SEEDS or s in CONFIRM_S5_SEEDS:
        raise ValueError(f'seed {s} is reserved for S5')
    return s


def used_job_seeds(out_root, skip_prefixes=()):
    """{seed: [root names]} of every job directory `<root>/jobs/<group>_<name>_s<seed>_<id>` (also one level deeper, as
    in a2_finalize/r5/jobs) under `out_root` (runs/a2_pilot), without the roots whose top directory name starts with one
    of `skip_prefixes` (the launch's own)."""
    import re
    out = {}
    for jobs in sorted(Path(out_root).glob('*/jobs')) + sorted(Path(out_root).glob('*/*/jobs')):
        rel = jobs.relative_to(out_root)
        if rel.parts[0].startswith(tuple(skip_prefixes)):
            continue
        for d in jobs.iterdir():
            m = re.search(r'_s(\d+)_[0-9a-f]{12}$', d.name)
            if m:
                out.setdefault(int(m.group(1)), set()).add(rel.parts[0])
    return {s: sorted(v) for s, v in out.items()}


def seed_clashes(new_seeds, used_seeds, span=ENV_SPAN):
    """Sorted [(new seed, used seed)] pairs closer than `span` (env seeds seed + 0..span-1 would overlap); the empty
    list = disjoint. Equal seeds clash."""
    used = sorted(set(int(u) for u in used_seeds))
    return [(int(n), u) for n in sorted(set(new_seeds)) for u in used if abs(int(n) - u) < span]


def optimiser_seed(r):
    """RNG seed of every optimiser in repeat r (pycma treats 0 as 'use the clock')."""
    return int(r) + 1


def batch_of(j):
    return int(j) // BATCH + 1


def batch_indices(b):
    return list(range((b - 1) * BATCH, b * BATCH))


# --- setups and the hand-over rule -----------------------------------------------------------------------------------
def setup_stats(evals, n=None):
    """{key: {'key', 'p', 'physical', 'labels', 'n', 'all_reliable', 'mean_s', 'first_j'}} over evals with j < n
    (all if n is None), in order of first evaluation."""
    out = {}
    for e in sorted(evals, key=lambda e: e['j']):
        if n is not None and e['j'] >= n:
            continue
        s = out.setdefault(e['key'], {'key': e['key'], 'p': e['p'], 'physical': e['physical'], 'labels': [],
                                      'js': [], 'first_j': e['j']})
        s['labels'].append(e['label_s'])
        s['js'].append(e['j'])
    for s in out.values():
        s['n'] = len(s['labels'])
        s['all_reliable'] = all(x is not None for x in s['labels'])
        s['mean_s'] = float(np.mean(s['labels'])) if s['all_reliable'] else None
    return out


def ranked_reliable(evals, n=None, keys=None):
    """Setups with all labels reliable, best mean first (ties: earlier first evaluation)."""
    st = [s for s in setup_stats(evals, n).values() if s['all_reliable'] and (keys is None or s['key'] in keys)]
    return sorted(st, key=lambda s: (s['mean_s'], s['first_j']))


def hand_over(evals, n):
    """H(n) (setup stats dict) or None if no reliable setup was driven in the first n evaluations."""
    r = ranked_reliable(evals, n)
    return r[0] if r else None


def is_duplicate(p, others, tol=DUP_TOL):
    if len(others) == 0:
        return False
    d = np.linalg.norm(np.asarray(others, float) - np.asarray(p, float)[None], axis=1)
    return bool(np.min(d) < tol)


def repair(p, incumbent, feasible_fn, n_bisect=N_BISECT):
    """(driven p, info). Feasible p is returned unchanged; otherwise the largest t (bisection, t in [0, 1]) with
    incumbent + t (p - incumbent) feasible. The incumbent must be feasible."""
    p, x0 = np.asarray(p, float), np.asarray(incumbent, float)
    if feasible_fn(p):
        return p, {'repaired': False, 't': 1.}
    lo, hi = 0., 1.
    for _ in range(n_bisect):
        t = .5 * (lo + hi)
        if feasible_fn(x0 + t * (p - x0)):
            lo = t
        else:
            hi = t
    return x0 + lo * (p - x0), {'repaired': True, 't': lo}


def assemble_batch(propose, evaluated_p, incumbent, feasible_fn, n=BATCH, max_proposals=MAX_PROPOSALS, forced=(),
                   dup_tol=DUP_TOL):
    """Ask `propose(k)` -> [(token, p)] until n driveable points: each is repaired toward `incumbent`, a point within
    `dup_tol` of an evaluated point or DUP_TOL of one already accepted is dropped (costs nothing) and replaced by a new
    proposal. `forced` [{'token', 'p', 'physical'}] are accepted first, as they are, with no repair and no duplicate
    check (the A3-fix re-drive of the incumbent on a new seed); they count toward n.
    Returns (accepted [{'token', 'proposal_p', 'p', 'repaired', 't'} (+ 'redrive', 'physical' for forced)], log
    {'proposed', 'repaired', 'duplicates'} (+ 'forced' when any))."""
    acc, log = [], {'proposed': 0, 'repaired': 0, 'duplicates': 0}
    for f in forced:
        acc.append({'token': f['token'], 'proposal_p': list(map(float, f['p'])), 'p': list(map(float, f['p'])),
                    'repaired': False, 't': 1., 'redrive': True, 'physical': list(map(float, f['physical']))})
    if forced:
        log['forced'] = len(acc)
    ev = [np.asarray(x, float) for x in evaluated_p]
    while len(acc) < n:
        if log['proposed'] >= max_proposals:
            raise RuntimeError(f'{max_proposals} proposals gave only {len(acc)} distinct driveable points')
        for tok, p in propose(n - len(acc)):
            log['proposed'] += 1
            q, info = repair(p, incumbent, feasible_fn)
            log['repaired'] += int(info['repaired'])
            if is_duplicate(q, ev, dup_tol) or is_duplicate(q, [np.asarray(a['p']) for a in acc]):
                log['duplicates'] += 1
                continue
            acc.append({'token': tok, 'proposal_p': np.asarray(p, float).tolist(), 'p': q.tolist(), **info})
            if len(acc) == n:
                break
    return acc, log


# --- confirmation (batch 6) and the final pick -----------------------------------------------------------------------
def confirmation_setups(evals, n=B - BATCH, extra_p=None, n_setups=N_CONFIRM):
    """Batch-6 setups: the top n_setups reliable by mean label after n evaluations; with `extra_p` (CMA-ES
    xfavorite) the top n_setups - 1 plus extra_p, and if extra_p is within DUP_TOL of an evaluated point the
    n_setups-th best takes its place. Returns [{'p', 'key' (None for extra_p), 'source'}]."""
    top = ranked_reliable(evals, n)
    out = [{'p': s['p'], 'key': s['key'], 'physical': s['physical'], 'source': f'rank {i + 1}'}
           for i, s in enumerate(top[:n_setups - (extra_p is not None)])]
    if extra_p is not None:
        if is_duplicate(extra_p, [e['p'] for e in evals]):
            if len(top) >= n_setups:
                s = top[n_setups - 1]
                out.append({'p': s['p'], 'key': s['key'], 'physical': s['physical'], 'source': f'rank {n_setups} '
                            '(xfavorite duplicate)'})
        else:
            out.append({'p': list(map(float, extra_p)), 'key': None, 'physical': None, 'source': 'xfavorite'})
    return out


def final_pick(evals, confirm_keys):
    """H(48): the batch-6 setup (key in confirm_keys) with the best mean over all its labels, all reliable."""
    r = ranked_reliable(evals, None, set(confirm_keys))
    return r[0] if r else None


def check_budget(evals, r, b_total=B, unused=()):
    """Raise unless the evaluations use exactly indices 0..b_total-1 (minus `unused`: confirmation slots left empty
    because fewer than 4 reliable setups exist), each once, with its common seed and batch."""
    js = sorted(e['j'] for e in evals)
    if js != [j for j in range(b_total) if j not in set(unused)]:
        raise ValueError(f'evaluation indices {js[:5]}... are not 0..{b_total - 1}')
    for e in evals:
        if e['seed'] != eval_seed(r, e['j']) or e['batch'] != batch_of(e['j']):
            raise ValueError(f"evaluation {e['j']}: seed {e['seed']} / batch {e['batch']} do not follow the rule")


def cma_values(labels, worst_seen=None, margin_s=1.0):
    """Values told to CMA-ES: the label, or for an unreliable one a finite placeholder worse than every label of the
    generation and every label seen so far (rank-based: it only fixes the order; never reported)."""
    fin = [x for x in labels if x is not None] + ([worst_seen] if worst_seen is not None else [])
    ph = (max(fin) + margin_s) if fin else 1e4
    return [float(x) if x is not None else float(ph) for x in labels], float(ph)


# --- run state (resumable per batch) ---------------------------------------------------------------------------------
@dataclass
class RunState:
    """One (method, repeat). batches[b] = {'proposals': [...], 'log', 'done': bool, 'extra'}; evals as in
    `setup_stats`. Saved after the proposals of a batch are made and after its labels are told."""
    method: str
    repeat: int
    budget: int = B
    evals: list = field(default_factory=list)
    batches: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def next_batch(self):
        for b in range(1, self.budget // BATCH + 1):
            if not self.batches.get(str(b), {}).get('done'):
                return b
        return None

    def evaluated_p(self):
        return [e['p'] for e in self.evals]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(asdict(self), indent=1, sort_keys=True, allow_nan=False))
        replace_file(tmp, path)       # os.replace on POSIX; on Windows retried while a status reader has `path` open

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def label_of(result, k_star):
    """(label [s] or None, clean string) of a scored job result at snapshot k_star. A missing result, an
    infeasible or crashed job, or < 7 clean in 30 = unreliable."""
    if result is None or result.get('status') == 'infeasible':
        return None, 'no result'
    for x in result.get('snapshots', []):
        if int(x['step']) == int(k_star):
            lab = x['label']
            m = lab['mean7_s']
            ok = bool(lab['reliable']) and m is not None and math.isfinite(m)
            return (float(m) if ok else None), f"{lab['n_clean']}/{lab['attempts']}"
    return None, 'no snapshot'
