"""A1 checks on the delivered C3 artefacts (read in place; skipped when they are absent): the one scoring path equals
`C3Bundle.critic` on the delivered T0|E critic-1 bundle (A4), and the lift penalty agrees with `lift_warnings` on all
32,768 corners of its support box and on every data row (A7b)."""
import itertools
import numpy as np
import pytest
import torch
from ocd_lap import aero_map
from rlsetup.actor.model import lift_cl, lift_warn
from rlsetup.actor.score import TwinScore
from rlsetup.critic.c3_config import BARCELONA_TARGET
from rlsetup.critic.config import REPO_ROOT

BUNDLE = REPO_ROOT / 'runs/critic_c3/bundles_20261122_final/T0_E_critic1.pt'
need = pytest.mark.skipif(not BUNDLE.exists(), reason='delivered C3 bundle not present')


@pytest.fixture(scope='module')
def bundle():
    from rlsetup.critic.c3_bundle import C3Bundle
    return C3Bundle.load(BUNDLE, require_td3_q=True)


@need
@pytest.mark.parametrize('mode', ['q1', 'qmin'])
def test_scoring_path_equals_delivered_critic(bundle, mode):
    ts = TwinScore.from_bundle(bundle)
    lo, hi = bundle.support_box()
    P = torch.as_tensor(np.random.default_rng(0).uniform(lo, hi, (64, 15)), dtype=torch.float32)
    style = np.random.default_rng(1).normal(size=(4, 12))
    tracks = [BARCELONA_TARGET] + [t for t in bundle.track_z_raw if t != BARCELONA_TARGET][:2]
    S, bm, ref = [], [], []
    for tr in tracks:
        for src in (None, bundle.sources[0]):
            for sty in (None, style[0]):
                st = bundle.state(tr, sty, src).expand(64, -1)
                cr = bundle.critic(tr, src)
                ref.append(cr.Q1(st, P) if mode == 'q1' else cr.q_min(st, P))
                S.append(st)
                bm.append(np.full(64, tr == BARCELONA_TARGET))
    got = ts.score(P.repeat(len(S), 1), torch.cat(S), np.concatenate(bm), mode)
    assert torch.allclose(got, torch.cat(ref), atol=1e-6, rtol=0)


@need
def test_lift_cl_agrees_with_lift_warnings_on_support_corners(bundle):
    lo, hi = bundle.support_box()
    C = lo + np.array(list(itertools.product((0, 1), repeat=15)), float) * (hi - lo)
    assert len(C) == 32768
    assert np.array_equal((lift_cl(C) > aero_map.CL_MAX).any(1), lift_warn(C))


def test_lift_cl_agrees_with_lift_warnings_on_data_rows():
    try:
        from rlsetup.critic.c3data import latest_c3_dir, load_c3data
        d = load_c3data(latest_c3_dir())
    except Exception as e:                             # noqa: BLE001
        pytest.skip(f'C3 data build not present ({type(e).__name__})')
    P = np.unique(np.round(d.p.astype(float), 8), axis=0)
    assert np.array_equal((lift_cl(P) > aero_map.CL_MAX).any(1), lift_warn(P))
