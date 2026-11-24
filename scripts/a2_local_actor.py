"""Train and reload a local setup actor from one matched OCD screen."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlsetup.a2 import critic_link, setup_map  # noqa: E402
from rlsetup.a2.config import DriverSource  # noqa: E402
from rlsetup.a2.labels import label7  # noqa: E402
from rlsetup.provenance import sha256_file  # noqa: E402
from rlsetup.runs import read_json, write_json  # noqa: E402

RADIUS = .15
PENALTY_S = .20
RIDGE = .10
SUPPORT_MIN = .01
SUPPORT_MAX = .10
MODEL_NAMES = ('linear', 'rbf', 'direction', 'nearest', 'constant')


def kernel(x, z, kind, direction):
    if kind == 'linear':
        return x @ z.T
    if kind == 'direction':
        return np.outer(x @ direction, z @ direction)
    squared = ((x[:, None] - z[None]) ** 2).sum(axis=2)
    return np.exp(-.5 * squared)


def fit_predict(x, y, test, kind, direction):
    mean = y.mean()
    if kind == 'constant':
        return np.full(len(test), mean)
    if kind == 'nearest':
        dist = ((test[:, None] - x[None]) ** 2).sum(axis=2)
        return y[dist.argmin(axis=1)]
    design = kernel(x, x, kind, direction)
    weights = np.linalg.solve(design + RIDGE * np.eye(len(y)), y - mean)
    return mean + kernel(test, x, kind, direction) @ weights


def screen_models(x, y, direction):
    result = {}
    for name in MODEL_NAMES:
        predicted = np.empty_like(y)
        for i in range(len(y)):
            train = np.arange(len(y)) != i
            predicted[i] = fit_predict(x[train], y[train], x[i:i+1], name, direction)[0]
        rho = None
        if name != 'constant' and np.ptp(predicted) > 0 and np.ptp(y) > 0:
            rho = float(spearmanr(y, predicted).statistic)
        result[name] = {'rmse_s': float(np.sqrt(np.mean((y-predicted)**2))), 'spearman': rho,
                        'predicted_s': predicted.tolist()}
    return result


class ResidualActor(nn.Module):
    """Trainable 15-knob head on the frozen A1 encoder for the saved local condition."""

    def __init__(self, encoder, anchor, width):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.head = nn.Linear(width, len(anchor), dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer('anchor', torch.as_tensor(anchor, dtype=torch.float64))

    def forward(self, state):
        with torch.no_grad():
            features = self.encoder(state).double()
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1.)
        delta = RADIUS * torch.tanh(self.head(features))
        scale = (RADIUS / delta.norm(dim=-1, keepdim=True).clamp_min(1e-10)).clamp(max=1.)
        return (self.anchor + delta * scale).clamp(-1., 1.)


def load_a1(spec):
    critic_link.attach()
    from rlsetup.actor.bundle import ActorBundle
    from rlsetup.critic.c3_bundle import C3Bundle
    for key in ('path', 'critic_path'):
        expected = spec['sha256'] if key == 'path' else spec['critic_sha256']
        if sha256_file(spec[key]) != expected:
            raise ValueError(f'A1 source digest mismatch for {key}')
    bundle = ActorBundle.load(spec['path'])
    bundle.check_critic(spec['critic_path'])
    critic = C3Bundle.load(spec['critic_path'], require_td3_q=True)
    state = critic.state(track=critic_link.barcelona_target(), style=None, source=None).reshape(1, -1)
    return bundle.actor, state


def head_digest(model):
    raw = b''.join(p.detach().numpy().tobytes() for p in model.head.parameters())
    return hashlib.sha256(raw).hexdigest()


def train_head(model, state, observed, targets, kind):
    x = torch.as_tensor(observed, dtype=torch.float64)
    y = torch.as_tensor(targets, dtype=torch.float64)
    d = kernel(observed, observed, kind, None)
    weights = torch.as_tensor(np.linalg.solve(d + RIDGE * np.eye(len(y)), targets - targets.mean()))

    def loss_at(p):
        delta = (p - model.anchor) / RADIUS
        if kind == 'linear':
            scores = delta @ x.T
        else:
            scores = torch.exp(-.5 * (delta[:, None] - x).square().sum(dim=-1))
        predicted = y.mean() + scores @ weights
        loss = predicted + PENALTY_S * delta.square().sum(dim=-1)
        return predicted.mean(), loss.mean()

    def support_distance(p):
        return torch.linalg.vector_norm((p - model.anchor) / RADIUS - x, dim=1).min() * RADIUS

    with torch.no_grad():
        initial = float(loss_at(model(state))[0])
    optimizer = torch.optim.Adam(model.head.parameters(), lr=.025)
    best = None
    for step in range(1, 251):
        p = model(state)
        _, objective = loss_at(p)
        excess = (support_distance(p) - .95 * SUPPORT_MAX).relu() / RADIUS
        optimizer.zero_grad(set_to_none=True)
        (objective + 2. * excess.square()).backward()
        optimizer.step()
        with torch.no_grad():
            p = model(state)
            distance = float(support_distance(p))
            _, score = loss_at(p)
            if SUPPORT_MIN <= distance <= SUPPORT_MAX and (best is None or score.item() < best[0]):
                best = (score.item(), step, {k: v.clone() for k, v in model.head.state_dict().items()})
    if best is not None:
        model.head.load_state_dict(best[2])
    with torch.no_grad():
        proposal = model(state)
        predicted, loss = loss_at(proposal)
    return proposal[0].numpy(), {'anchor_predicted_s': initial, 'proposal_predicted_s': float(predicted),
                                 'regularized_objective_s': float(loss),
                                 'selected_training_step': best[1] if best is not None else None}


def read_trials(document):
    driver = DriverSource(**document['driver'])
    saved_env, _ = driver.load_inputs()
    rows = []
    for trial in document['jobs']:
        path = trial['result_path']
        if sha256_file(path) != trial['result_sha256']:
            raise ValueError(f'Result digest mismatch for {path}')
        row = read_json(path)
        if (row['name'] != trial['name'] or row['seed'] != document['fine_tune_seed']
                or row['driver'] != document['driver'] or not row['finetune']):
            raise ValueError(f'Result from a different name, seed, driver or protocol at {path}')
        label = label7(row['stochastic'])
        rows.append({'name': row['name'], 'p': row['p_applied'], 'label': label, 'job': row['job']})
    return rows, saved_env['env']


def build(source, output):
    document = read_json(source)
    rows, env = read_trials(document)
    good = [r for r in rows if r['label']['reliable']]
    ids = [r['name'] for r in good]
    if len(set(ids)) != len(ids) or len(good) < 5 or not {'lookup02', 'pert4'} <= set(ids):
        raise ValueError('Need at least five unique reliable setups, including lookup02 and pert4')
    points = np.asarray([r['p'] for r in good], dtype=float)
    if points.shape != (len(good), 15) or not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(good):
        raise ValueError('Expected unique finite normalized 15-knob rows')
    anchor = points[ids.index('pert4')]
    x = (points - anchor) / RADIUS
    direction = anchor - points[ids.index('lookup02')]
    if np.linalg.norm(direction) == 0:
        raise ValueError('The two setup references must be distinct')
    direction /= np.linalg.norm(direction)
    targets = np.asarray([r['label']['mean7_s'] for r in good])
    cv = screen_models(x, targets, direction)
    report = {'input_sha256': sha256_file(source), 'source_sha256': sha256_file(__file__),
              'one_context': 'Catalunya median context', 'driver': document['driver'],
              'training_seed': document['fine_tune_seed'], 'actor': document['actor'],
              'cv': cv, 'training_rows': rows, 'anchor_p': anchor.tolist(),
              'radius': RADIUS, 'radius_penalty_s': PENALTY_S, 'ridge': RIDGE}
    eligible = [n for n in ('linear', 'rbf') if (cv[n]['spearman'] or 0) > 0
                and cv[n]['rmse_s'] < cv['constant']['rmse_s']]
    if not eligible:
        report['status'] = 'no_surrogate_passed_screen'
        write_json(output / 'report.json', report)
        return report
    kind = min(eligible, key=lambda n: cv[n]['rmse_s'])
    report['model'] = kind
    report['direction_rmse_lower'] = cv['direction']['rmse_s'] < cv[kind]['rmse_s']
    a1, state = load_a1(document['actor'])
    model = ResidualActor(a1.net[:-1], anchor, a1.net[-1].in_features)
    initial = head_digest(model)
    p, objective = train_head(model, state, x, targets, kind)

    from rlsetup.driving import setups
    setup = setup_map.setup_from_p(p, setups.get(env['setup']))
    applied = setup_map.p_of(setup)
    feasibility = setup_map.feasibility(applied, setup, car=env['car'],
                                         max_brake_torque_Nm=env['max_brake_torque_Nm'])
    nearest = float(np.linalg.norm(points - applied, axis=1).min())
    movement = float(np.linalg.norm(applied - anchor))
    report.update(objective, initial_head_sha256=initial, final_head_sha256=head_digest(model),
                  candidate_distance=movement, nearest_measured_distance=nearest,
                  proposed_p=p.tolist(), applied_p=applied.tolist(),
                  physical=setup_map.physical_of(setup).tolist(), feasibility=feasibility)
    if feasibility['feasible'] and SUPPORT_MIN <= nearest <= SUPPORT_MAX and movement <= RADIUS + 1e-8:
        report['status'] = 'frozen_candidate'
        output.mkdir(parents=True, exist_ok=True)
        checkpoint = output / 'local_actor.pt'
        torch.save({'state_dict': model.head.state_dict(), 'a1': document['actor'],
                    'anchor': torch.as_tensor(anchor), 'head_sha256': head_digest(model)}, checkpoint)
        report['local_actor_sha256'] = sha256_file(checkpoint)
    else:
        report['status'] = 'candidate_failed_feasibility_or_support'
    write_json(output / 'report.json', report)
    return report


def infer(path):
    record = torch.load(path, map_location='cpu', weights_only=True)
    a1, state = load_a1(record['a1'])
    model = ResidualActor(a1.net[:-1], record['anchor'], a1.net[-1].in_features)
    model.head.load_state_dict(record['state_dict'])
    if head_digest(model) != record['head_sha256']:
        raise ValueError('Saved head digest mismatch')
    with torch.no_grad():
        return model(state)[0].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--infer', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.infer:
        print(infer(args.infer).tolist())
    elif args.input and args.out_dir:
        if (args.out_dir / 'report.json').exists():
            parser.error('Output already contains a frozen report. Use a new directory.')
        report = build(args.input, args.out_dir)
        print(report['status'], report.get('model'), report.get('proposal_predicted_s'))
    else:
        parser.error('Provide --input and --out-dir, or --infer')


if __name__ == '__main__':
    main()
