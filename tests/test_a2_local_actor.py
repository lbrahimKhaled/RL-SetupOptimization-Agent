import numpy as np
import torch
from torch import nn

from scripts.a2_local_actor import RADIUS, ResidualActor, head_digest, screen_models, train_head


def test_local_ridge_screen_holds_out_each_setup():
    x = np.linspace(-1., 1., 11)[:, None] * np.eye(15)[0]
    y = 86. + x[:, 0]
    results = screen_models(x, y, np.eye(15)[0])
    assert results['constant']['spearman'] is None
    assert results['linear']['spearman'] > .9
    assert results['linear']['rmse_s'] < results['constant']['rmse_s']
    np.testing.assert_allclose(results['constant']['predicted_s'], (y.sum() - y) / 10)


def test_local_train_updates_only_head_and_keeps_support():
    anchor = np.zeros(15)
    anchor[1] = -1.
    encoder = nn.Linear(3, 4)
    model = ResidualActor(encoder, anchor, 4)
    state = torch.ones((1, 3))
    initial = head_digest(model)
    base_weights = {key: value.clone() for key, value in encoder.state_dict().items()}
    np.testing.assert_array_equal(model(state).detach().numpy()[0], anchor)
    observed = np.linspace(-1., .80, 8)[:, None] * np.eye(15)[0]
    p, metrics = train_head(model, state, observed, 86.0 + observed[:, 0], 'linear')
    assert metrics['selected_training_step'] is not None
    assert metrics['proposal_predicted_s'] < metrics['anchor_predicted_s']
    assert p.shape == (15,) and np.all((-1 <= p) & (p <= 1))
    assert np.linalg.norm(p - anchor) <= RADIUS + 1e-8
    assert head_digest(model) != initial
    for key, value in encoder.state_dict().items():
        torch.testing.assert_close(value, base_weights[key], rtol=0, atol=0)
    restored = ResidualActor(encoder, anchor, 4)
    restored.head.load_state_dict(model.head.state_dict())
    torch.testing.assert_close(restored(state), model(state), rtol=0, atol=0)
