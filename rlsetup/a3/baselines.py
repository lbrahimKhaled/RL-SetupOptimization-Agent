"""A3 S3 baselines (docs/specs/A3_single_track_final.md §5 and §0; CMA-ES settings from
docs/research/A3_cmaes_small_budget.md): CMA-ES (driven), TuRBO-1 (driven), local random search (driven) and QSS-CMA
(QSS search, then 8 driven confirmation jobs).

Driven-method interface (scripts/a3_search.py drives it through `search.assemble_batch`):
  begin_batch(b, evals, incumbent_p)   before the proposals of method batch b (2-5); evals so far, H(n) as p
  propose(k) -> [(token, p)]           k more proposals (tokens are ints, unique within the batch)
  observe(b, accepted, labels)         the 8 driven points (search.assemble_batch records) and their labels [s or None]
  confirmation_extra() -> p or None    an extra batch-6 candidate (CMA-ES: es.result.xfavorite)
A method object is pickled after every phase (proposals made / labels told), so a run resumes mid-batch.
Units: p in [-1, 1]^15 (critic KNOB_ORDER), labels [s], lower = faster.

CMA-ES / QSS-CMA need pycma (`cma`) at CMA_VERSION; the module can be passed in (tests use a stand-in).
Repairs under CMA-ES: the asked solution is told with the label of the driven (repaired) point. pycma's `tell` gets
only its own ask() solutions (research note §1.6: outside solutions via tell may fail with CMA_active). A point that
had to be replaced as a duplicate is never told; its replacement comes from `es.ask(1)` in the same generation.
"""
import numpy as np
from . import search
from .gp import MaternGP

CMA_VERSION = '4.6.0'
CMA_POPSIZE, CMA_GENERATIONS = 8, len(search.METHOD_BATCHES)      # 4 ask/tell cycles = batches 2-5
CMA_TOLFLATFITNESS = 10 ** 6         # placeholder ties of unreliable labels must never stop it (stop is ignored anyway)
QSSCMA_POPSIZE, QSSCMA_GENERATIONS = 16, 150
QSSCMA_TOP, QSSCMA_DEDUPE = 4, 0.1   # top-4 distinct QSS points (p distance >= 0.1) get 2 driven seeds each
TURBO = dict(L0=0.32, L_max=2.0, L_min=0.04, succ_tol=3, fail_tol=2, n_cand=4096, gp_restarts=5)


def load_cma(module=None):
    if module is not None:
        return module
    import cma
    if cma.__version__.split()[0] != CMA_VERSION:
        raise RuntimeError(f'pycma {cma.__version__} installed, A3 pins {CMA_VERSION}')
    return cma


def cma_options(seed, popsize, maxfevals, dim=15):
    """pycma options of the A3 rows: default BoundTransform on [-1, 1], no noise handler, no elitism, CMA_active
    default, default CMA_stds; seed = repeat + 1; quiet and no output files."""
    return {'popsize': int(popsize), 'seed': int(seed), 'bounds': [[-1.] * dim, [1.] * dim],
            'BoundaryHandler': 'BoundTransform', 'CMA_elitist': False, 'maxfevals': int(maxfevals),
            'tolflatfitness': CMA_TOLFLATFITNESS, 'verbose': -9, 'verb_disp': 0, 'verb_log': 0}


class CMAES:
    name = 'cmaes'

    def __init__(self, x0, seed, sigma0=search.STEP_SIGMA, popsize=CMA_POPSIZE, n_gen=CMA_GENERATIONS,
                 cma_module=None):
        cma = load_cma(cma_module)
        self.options = cma_options(seed, popsize, popsize * n_gen, len(x0))
        self.es = cma.CMAEvolutionStrategy(list(map(float, x0)), float(sigma0), dict(self.options))
        self.x0, self.sigma0, self.popsize, self.n_gen = list(map(float, x0)), float(sigma0), popsize, n_gen
        self.gen, self.worst_seen, self.log = 0, None, []
        self._asked, self._first = {}, True

    def begin_batch(self, b, evals, incumbent_p):
        if self.gen >= self.n_gen:
            raise RuntimeError(f'CMA-ES already ran its {self.n_gen} generations')
        self._asked, self._first = {}, True

    def propose(self, k):
        if self._first:
            X, self._first = self.es.ask(), False          # one full generation of popsize
        else:
            X = [self.es.ask(1)[0] for _ in range(k)]       # replacements for dropped duplicates
        out = []
        for x in X:
            t = len(self._asked)
            self._asked[t] = np.asarray(x, float)
            out.append((t, self._asked[t]))
        return out

    def observe(self, b, accepted, labels):
        vals, ph = search.cma_values(labels, self.worst_seen)
        self.es.tell([self._asked[a['token']] for a in accepted], vals)
        fin = [x for x in labels if x is not None]
        if fin:
            self.worst_seen = max(fin + ([self.worst_seen] if self.worst_seen is not None else []))
        self.gen += 1
        self.log.append({'batch': b, 'values': vals, 'placeholder': ph, 'n_unreliable': labels.count(None),
                         'sigma': float(self.es.sigma), 'n_asked': len(self._asked),
                         'mean': list(map(float, self.es.mean))})

    def confirmation_extra(self):
        return np.asarray(self.es.result.xfavorite, float)


class LocalRandom:
    """8 Gaussian perturbations (sigma 0.09 per knob) of H(n), clipped to [-1, 1] as the A2 'pert' arm."""
    name = 'local'

    def __init__(self, seed, sigma=search.STEP_SIGMA, dim=15):
        self.rng, self.sigma, self.dim = np.random.default_rng(int(seed)), float(sigma), dim
        self.centre, self._n = None, 0

    def begin_batch(self, b, evals, incumbent_p):
        self.centre, self._n = np.asarray(incumbent_p, float), 0

    def propose(self, k):
        out = []
        for _ in range(k):
            out.append((self._n, np.clip(self.centre + self.sigma * self.rng.standard_normal(self.dim), -1., 1.)))
            self._n += 1
        return out

    def observe(self, b, accepted, labels):
        pass

    def confirmation_extra(self):
        return None


class TuRBO1:
    """TuRBO-1 after Eriksson et al. 2019 with the A3 changes (spec §5): GP noise fixed at sigma_seed^2, initial design
    = the shared batch 1, L0 0.32 / L_max 2 / L_min 0.04 in [-1, 1] units, success = batch best reliable label beats
    the centre's posterior mean by more than sigma_seed; L x2 after 3 successes, x0.5 after 2 failures in a row;
    Thompson sampling of the batch on n_cand Sobol points in the region. A restart below L_min is flagged only."""
    name = 'turbo'

    def __init__(self, seed, sigma_seed_s, dim=15, **kw):
        self.cfg = {**TURBO, **kw}
        self.rng = np.random.default_rng(int(seed))
        self.seed, self.sigma_seed, self.dim = int(seed), float(sigma_seed_s), dim
        self.L, self.n_succ, self.n_fail, self.restart_flag = self.cfg['L0'], 0, 0, False
        self.log = []

    def begin_batch(self, b, evals, incumbent_p):
        rel = [e for e in evals if e['label_s'] is not None]
        if not rel:
            raise RuntimeError('TuRBO-1: no reliable label to fit the GP')
        X = np.array([e['p'] for e in rel], float)
        y = np.array([e['label_s'] for e in rel], float)
        self.gp = MaternGP(self.cfg['gp_restarts'], seed=int(self.rng.integers(2 ** 31))).fit(X, y, self.sigma_seed ** 2)
        Xu, first = np.unique(X, axis=0, return_index=True)
        Xu = X[np.sort(first)]                                   # distinct reliable points, first-driven order
        mu, _ = self.gp.predict(Xu)
        i = int(np.argmin(mu))
        self.centre, self.centre_mu = Xu[i], float(mu[i])
        ls = self.gp.lengthscales
        w = ls / np.prod(ls) ** (1. / self.dim)
        self.lb = np.clip(self.centre - w * self.L / 2., -1., 1.)
        self.ub = np.clip(self.centre + w * self.L / 2., -1., 1.)
        from scipy.stats import qmc
        sob = qmc.Sobol(self.dim, scramble=True, seed=int(self.rng.integers(2 ** 31)))
        self.cand = self.lb + (self.ub - self.lb) * sob.random(self.cfg['n_cand'])
        self.draws = self.gp.sample(self.cand, 4 * search.BATCH, self.rng)
        self._used, self._d, self._n = set(), 0, 0
        self.log.append({'batch': b, 'L': self.L, 'centre': self.centre.tolist(), 'centre_mu_s': self.centre_mu,
                         'lengthscales': ls.tolist(), 'signal_var': self.gp.signal_var, 'nll': self.gp.nll,
                         'lb': self.lb.tolist(), 'ub': self.ub.tolist(), 'n_fit': len(rel)})

    def propose(self, k):
        out = []
        for _ in range(k):
            if self._d >= len(self.draws):
                self.draws = np.vstack([self.draws, self.gp.sample(self.cand, 4 * search.BATCH, self.rng)])
            f = self.draws[self._d].copy()
            self._d += 1
            if self._used:
                f[list(self._used)] = np.inf
            i = int(np.argmin(f))
            self._used.add(i)
            out.append((self._n, self.cand[i].copy()))
            self._n += 1
        return out

    def observe(self, b, accepted, labels):
        fin = [x for x in labels if x is not None]
        success = bool(fin) and min(fin) < self.centre_mu - self.sigma_seed
        if success:
            self.n_succ, self.n_fail = self.n_succ + 1, 0
        else:
            self.n_succ, self.n_fail = 0, self.n_fail + 1
        L_old = self.L
        if self.n_succ == self.cfg['succ_tol']:
            self.L, self.n_succ = min(2. * self.L, self.cfg['L_max']), 0
        elif self.n_fail == self.cfg['fail_tol']:
            self.L, self.n_fail = self.L / 2., 0
        self.restart_flag = self.restart_flag or self.L < self.cfg['L_min']
        self.log[-1].update(success=success, best_label_s=min(fin) if fin else None, L_before=L_old, L_after=self.L,
                            restart_needed=self.L < self.cfg['L_min'])

    def confirmation_extra(self):
        return None


class QSSCMA:
    """QSS-CMA-ES (popsize 16, sigma0 0.09, 150 generations, seed r + 1) from H(8); free (QSS laps only).
    qss_fn(list of p) -> list of QSS lap [s] or None (infeasible: never driven, told as a placeholder)."""
    name = 'qsscma'

    def __init__(self, x0, seed, sigma0=search.STEP_SIGMA, popsize=QSSCMA_POPSIZE, n_gen=QSSCMA_GENERATIONS,
                 cma_module=None):
        cma = load_cma(cma_module)
        self.options = cma_options(seed, popsize, popsize * n_gen, len(x0))
        self.es = cma.CMAEvolutionStrategy(list(map(float, x0)), float(sigma0), dict(self.options))
        self.n_gen, self.gen, self.archive, self.worst_seen = n_gen, 0, [], None

    def run(self, qss_fn, checkpoint=None, every=10):
        """Run the remaining generations (resumes from self.gen); checkpoint(self) every `every` generations."""
        while self.gen < self.n_gen:
            X = [np.asarray(x, float) for x in self.es.ask()]
            q = list(qss_fn(X))
            vals, _ = search.cma_values(q, self.worst_seen)
            self.es.tell(X, vals)
            fin = [x for x in q if x is not None]
            if fin:
                self.worst_seen = max(fin + ([self.worst_seen] if self.worst_seen is not None else []))
            self.archive += [{'gen': self.gen, 'p': x.tolist(), 'qss_s': v} for x, v in zip(X, q)]
            self.gen += 1
            if checkpoint is not None and (self.gen % every == 0 or self.gen == self.n_gen):
                checkpoint(self)
        return self.archive

    def top_distinct(self, evaluated_p=(), n=QSSCMA_TOP, tol=QSSCMA_DEDUPE):
        """The n best feasible QSS points, each >= tol from the ones taken and not a duplicate of a driven point."""
        pts = sorted((a for a in self.archive if a['qss_s'] is not None), key=lambda a: (a['qss_s'], a['gen']))
        out = []
        for a in pts:
            if search.is_duplicate(a['p'], [o['p'] for o in out], tol) or search.is_duplicate(a['p'], list(evaluated_p)):
                continue
            out.append(a)
            if len(out) == n:
                break
        return out

    def confirmation_extra(self):
        return None


def qsscma_indices(i):
    """Evaluation indices of the i-th QSS-CMA point (0-based): 8 + 2 i and 9 + 2 i."""
    return [search.BATCH + 2 * i, search.BATCH + 2 * i + 1]


def qsscma_pick(evals, keys):
    """QSS-CMA final pick: best mean of the 2 labels (both reliable) among its 4 points."""
    return search.final_pick(evals, keys)


def make_method(name, repeat, x0, sigma_seed_s, cma_module=None, **kw):
    seed = search.optimiser_seed(repeat)
    if name == 'cmaes':
        return CMAES(x0, seed, cma_module=cma_module, **kw)
    if name == 'turbo':
        return TuRBO1(seed, sigma_seed_s, **kw)
    if name == 'local':
        return LocalRandom(seed, **kw)
    if name == 'qsscma':
        return QSSCMA(x0, seed, cma_module=cma_module, **kw)
    raise ValueError(f'unknown method {name}')


DRIVEN = ('cmaes', 'turbo', 'local')          # + 'rl' in S4 (spec §6)
METHODS = DRIVEN + ('qsscma',)
