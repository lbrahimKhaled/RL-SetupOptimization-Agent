"""Read-only access to the C3 critic and the critic's knob helpers on branch actor-a1 (worktree
config.ACTOR_WORKTREE). Nothing is copied: the worktree's `rlsetup/` directory is appended to this package's
`rlsetup.__path__`, so `rlsetup.critic.*` resolves there while every module that exists here (driving, provenance)
keeps resolving to this worktree. `provenance()` records the commit used.
"""
from functools import lru_cache
import numpy as np
from .config import ACTOR_WORKTREE, CRITIC_BUNDLE, C3_DATA_DIR

BARCELONA_LAYOUTS = ('spain', 'spain_pre2023')     # C3 build track keys of Barcelona (spain_pre2023 = the target)


def attach():
    import rlsetup
    d = str(ACTOR_WORKTREE / 'rlsetup')
    if d not in rlsetup.__path__:
        rlsetup.__path__.append(d)


def knobs():
    """rlsetup.critic.knobs of the actor worktree (normalise, denormalise, knob_feasibility, knob_bounds)."""
    attach()
    from rlsetup.critic import knobs as k
    if not k.__file__.startswith(str(ACTOR_WORKTREE)):
        raise ImportError(f'rlsetup.critic resolved to {k.__file__}, not the actor worktree')
    return k


def knob_order():
    attach()
    from rlsetup.critic.config import KNOB_ORDER
    return tuple(KNOB_ORDER)


@lru_cache(maxsize=1)
def bundle():
    attach()
    from rlsetup.critic.c3_bundle import C3Bundle
    return C3Bundle.load(CRITIC_BUNDLE, require_td3_q=True)


def barcelona_target():
    attach()
    from rlsetup.critic.c3_config import BARCELONA_TARGET
    return BARCELONA_TARGET


def query(P):
    """(q1, q2) of critic 1 at the Barcelona target state, median style (s~ = 0), uniform game flag, Barcelona head
    (spec §3 'All jobs log ...'); P (n, 15) normalised in KNOB_ORDER. q = -J in % gap (higher = better)."""
    import torch
    b = bundle()
    tgt = barcelona_target()
    crit = b.critic(tgt, None)
    st = b.state(tgt, None, None)
    P = torch.as_tensor(np.atleast_2d(np.asarray(P, float)), dtype=torch.float32)
    with torch.no_grad():
        q1, q2 = crit(st.expand(len(P), st.shape[-1]), P)
    return q1.numpy().reshape(-1).astype(float), q2.numpy().reshape(-1).astype(float)


def grad_q1(p):
    """dQ1/dp (15,) at one normalised setup p, same state as `query`."""
    import torch
    b = bundle()
    tgt = barcelona_target()
    crit = b.critic(tgt, None)
    st = b.state(tgt, None, None)[None]
    x = torch.as_tensor(np.asarray(p, float)[None], dtype=torch.float32).requires_grad_(True)
    crit.Q1(st, x).sum().backward()
    return x.grad.numpy()[0].astype(float)


def c3_data():
    attach()
    from rlsetup.critic.c3data import load_c3data
    d = load_c3data(C3_DATA_DIR)
    meta_prov = bundle().meta.get('provenance', {})
    if meta_prov.get('build_sha256') not in (None, d.build_sha256):
        raise ValueError('the critic bundle was built from another C3 data build')
    return d


def provenance():
    from ..provenance import git_state, sha256_file
    return {'actor_worktree': git_state(ACTOR_WORKTREE), 'critic_bundle': CRITIC_BUNDLE.name,
            'critic_bundle_sha256': sha256_file(CRITIC_BUNDLE), 'c3_data_dir': C3_DATA_DIR.name,
            'bundle_kind': bundle().kind, 'bundle_role': bundle().role,
            'bundle_cand': bundle().meta.get('provenance', {}).get('cand')}
