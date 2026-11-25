"""A1 actor bundle (spec 4): state dict + meta (critic bundle sha256, KNOB_ORDER, support box, the state convention,
arm, seed, lam / G / D*_ref / K_ref, code digest, run provenance).

    a = ActorBundle.load(path)
    p = a.propose(critic_bundle, track='spain_pre2023', style=raw12 or None, source=None)   # (15,) normalised, KNOB_ORDER
The state is `C3Bundle.state(track, style, source)` of the critic the actor was trained against (A4: no extra
scaling); source None = uniform g^ (the deployment query game, C3 spec 0d.1). The output is before the D8 projection;
`rlsetup.actor.anchors.project` with the critic's top set is the inference-time feasibility step.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from rlsetup.critic.config import KNOB_ORDER
from .model import Actor

FORMAT = 'a1-actor-bundle-1'


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_actor(path, actor: Actor, meta: dict):
    path = Path(path)
    m = dict(meta, format=FORMAT, knob_order=list(KNOB_ORDER), n_in=actor.n_in,
             support_box=[actor.low.tolist(), actor.high.tolist()],
             hidden=[l.out_features for l in actor.net if isinstance(l, torch.nn.Linear)][:-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'meta_json': json.dumps(m, default=float),
                'state_dict': {k: v.detach().clone() for k, v in actor.state_dict().items()}}, path)
    path.with_suffix('.json').write_text(json.dumps(m, indent=1, default=float) + '\n')
    return path


class ActorBundle:
    def __init__(self, meta: dict, state_dict: dict):
        if meta.get('format') != FORMAT:
            raise ValueError('not an A1 actor bundle')
        if list(meta['knob_order']) != list(KNOB_ORDER):
            raise ValueError('knob order differs from KNOB_ORDER (hard rule)')
        self.meta = meta
        lo, hi = meta['support_box']
        self.actor = Actor(meta['n_in'], lo, hi, tuple(meta['hidden']))
        self.actor.load_state_dict(state_dict)
        self.actor.eval()

    @classmethod
    def load(cls, path) -> 'ActorBundle':
        blob = torch.load(Path(path), map_location='cpu', weights_only=True)
        return cls(json.loads(blob['meta_json']), blob['state_dict'])

    def check_critic(self, critic_path):
        """Raise unless `critic_path` is the critic bundle this actor was trained against."""
        if sha256_file(critic_path) != self.meta.get('critic_bundle_sha256'):
            raise ValueError('critic bundle sha256 differs from the one the actor was trained against')

    @torch.no_grad()
    def act(self, state) -> np.ndarray:
        return self.actor(torch.as_tensor(np.asarray(state), dtype=torch.float32)).numpy().astype(float)

    def propose(self, critic_bundle, track=None, style=None, source=None) -> np.ndarray:
        return self.act(critic_bundle.state(track=track, style=style, source=source).numpy()[None])[0]


__all__ = ['ActorBundle', 'FORMAT', 'save_actor', 'sha256_file']
