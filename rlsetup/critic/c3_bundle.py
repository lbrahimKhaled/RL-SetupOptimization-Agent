"""C3 bundle: any delivered C3 critic behind the TD3 critic interface (spec 0c.1, C3-T2, C3-R15).

    b = C3Bundle.load(path)                              # kind: critic1 | critic3 | t3_style_on | t3_style_off
    state = b.state(track='spain_pre2023', style=raw12, source='F1 25')     # [s~ (9), z^ (5), g^ (n_g)] (STATE_ORDER)
    critic = b.critic(track='spain_pre2023', source='F1 25')                # c3_models.TwinCritic
    q1, q2 = critic(state, p); critic.Q1(state, p); critic.q_min(state, p)  # q = -J (% gap), p (..., 15) in KNOB_ORDER
    b.support_box(game=None) -> (low, high); b.off_support(p, game=None); b.knob_feasibility(p) -> min K_b [N m/rad]

The state carries s~, z^ and g^; what depends on the track beyond z^ is bound when the critic is built for a track:
the Barcelona head (added iff the track is the Barcelona target, B11) and, for T3, the segment context of the
(game group, layout) (C3-R8.5: a key without accepted geometry gets the position-only context). style None -> s~ = 0
(the training median, e = 0); source None -> uniform g (R8; the delivered query game, spec 0d.1). Q1 = twin 0
(C3-T2). Roles (C2 spec 12.21): 'td3_q' only for kind 'critic1'; critic 3 = 'style_free_reference'; T3 =
'critic2_candidate' (TD3's Q only by Ibrahim's call, R10.4). The per-game support box is exported (C3-R15).
"""
from pathlib import Path
import json
import numpy as np
import torch
from .c3_config import BARCELONA_TARGET, GATE_GROUPS, QUERY_GAME
from .c3_models import STATE_ORDER, TwinCritic, build_member
from .config import CarConfig, KNOB_ORDER, TrackFeatureConfig
from .knobs import knob_feasibility as _knob_feasibility
from .model import BarcelonaHead, N_S
from .style_transform import TrackStyleTransform
from .track_features import TrackScaler, track_features

FORMAT = 'c3-critic-bundle-1'
ROLES = {'critic1': 'td3_q', 'critic3': 'style_free_reference', 't3_style_on': 'critic2_candidate',
         't3_style_off': 'critic2_candidate'}


def save_c3_bundle(path, kind: str, twins: list, *, member_spec: dict, sources, track_z_raw: dict, z_provisional: dict,
                   p_train=None, game_train=None, provenance: dict = None, car: CarConfig = CarConfig(), role: str = None):
    """Write `<path>` (.pt) and `.json`. `twins`: train.Fitted (critic 1 / critic 3 of T0-T2/REF) or c3_segment.SegFitted
    (T3); `member_spec`: the trial's critic-3 spec (c3_models.build_member) or {'t3': SegmentCritic cfg};
    p_train / game_train: the training rows' p and game index (per-game support box)."""
    role = ROLES[kind] if role is None else role
    if role == 'td3_q' and kind != 'critic1':
        raise ValueError(f"TD3's Q is always critic 1 (spec 12.21); a {kind} bundle cannot have role 'td3_q'")
    if len(twins) != 2:
        raise ValueError('a C3 bundle holds TD3 twins (2 members)')
    path = Path(path)
    f0 = twins[0]
    t3 = kind.startswith('t3')
    m0 = f0.model
    members = {'t3': dict(m0.cfg, n_e=m0.n_e, n_s=m0.n_s)} if t3 else \
        {'spec': member_spec, 'groups': [list(g) for g in getattr(m0, 'groups', None) or []] or None,
         'n_e': int(getattr(m0, 'n_e', 0)), 'n_g': len(sources)}
    low, high = (np.asarray(x, float) for x in f0.support)
    per_game = {}
    if p_train is not None:
        P, G = np.asarray(p_train, float), np.asarray(game_train)
        for gi, g in enumerate(sources):
            if (G == gi).any():
                per_game[g] = [P[G == gi].min(0).tolist(), P[G == gi].max(0).tolist()]
    meta = {'format': FORMAT, 'kind': kind, 'role': role, 'members': members, 'knob_order': list(KNOB_ORDER),
            'state_order': list(STATE_ORDER), 'sources': list(sources),
            'track_z_raw': {t: [float(x) for x in v] for t, v in track_z_raw.items()},
            'z_provisional': {t: bool(v) for t, v in z_provisional.items()},
            'track_scaler': {'mean': f0.scaler.mean.tolist(), 'std': f0.scaler.std.tolist(), 'z_clip': f0.scaler.z_clip},
            'style_transform': f0.style_tf.state() if f0.style_tf is not None else None,
            'support_box': [low.tolist(), high.tolist()], 'support_box_per_game': per_game,
            'car': {k: float(v) for k, v in vars(car).items()}, 'barcelona': BARCELONA_TARGET,
            'gate_groups': dict(GATE_GROUPS), 'twin_info': [f.info for f in twins], 'provenance': provenance or {}}
    if t3:
        seg = f0.seg
        meta['segment_context'] = {'keys': list(seg.keys), 'has_ctx': [bool(x) for x in seg.has_ctx],
                                   'ctx': np.asarray(seg.ctx, float).tolist()}
    blob = {'meta_json': json.dumps(meta, default=float),
            'twins': [{'model': {k: v.detach().clone() for k, v in f.model.state_dict().items()},
                       'bcn': ({k: v.detach().clone() for k, v in f.bcn.state_dict().items()}
                               if getattr(f, 'bcn', None) is not None else {})} for f in twins]}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)
    path.with_suffix('.json').write_text(json.dumps(meta, indent=1, default=float) + '\n')
    return path


class _HeadTerm:
    def __init__(self, head):
        self.head = head

    def __call__(self, p, state):
        return self.head(p)


class C3Bundle:
    def __init__(self, meta: dict, twins: list):
        self.meta, self.kind, self.role = meta, meta['kind'], meta['role']
        self.sources = tuple(meta['sources'])
        self.t3 = self.kind.startswith('t3')
        mb = meta['members']
        self.models, self.heads = [], []
        for t in twins:
            if self.t3:
                from .c3_segment import SegmentCritic
                m = SegmentCritic(**mb['t3'])
            else:
                m = build_member(mb['spec'], mb['groups'], mb['n_g'], n_e=mb['n_e'])
            m.load_state_dict(t['model'])
            m.eval()
            for q in m.parameters():
                q.requires_grad_(False)
            self.models.append(m)
            h = None
            if t['bcn']:
                h = BarcelonaHead(t['bcn']['l1.weight'].shape[0])
                h.load_state_dict(t['bcn'])
                for q in h.parameters():
                    q.requires_grad_(False)
            self.heads.append(h)
        ts = meta['track_scaler']
        self.track_scaler = TrackScaler(ts['z_clip'])
        self.track_scaler.mean, self.track_scaler.std = np.array(ts['mean']), np.array(ts['std'])
        st = meta['style_transform']
        self.style_scaler = TrackStyleTransform.from_state(st) if st is not None else None
        self.track_z_raw = {t: np.array(v, float) for t, v in meta['track_z_raw'].items()}
        self._low, self._high = (np.array(v, float) for v in meta['support_box'])
        self._per_game = {g: (np.array(v[0]), np.array(v[1])) for g, v in meta['support_box_per_game'].items()}
        self.car = CarConfig(**meta['car'])

    @classmethod
    def load(cls, path, require_td3_q: bool = False) -> 'C3Bundle':
        blob = torch.load(Path(path), map_location='cpu', weights_only=True)
        meta = json.loads(blob['meta_json'])
        if meta.get('format') != FORMAT:
            raise ValueError(f'{path}: not a {FORMAT} file')
        if require_td3_q and (meta.get('role') != 'td3_q' or meta['kind'] != 'critic1'):
            raise ValueError(f"{path}: role {meta.get('role')!r} ({meta['kind']}) is not TD3's Q (critic 1, spec 12.21)")
        return cls(meta, blob['twins'])

    # ---- state ----------------------------------------------------------------------------------------
    def z(self, track=None, geometry=None):
        if track is not None and track in self.track_z_raw:
            raw = self.track_z_raw[track]
        elif geometry is not None:
            raw = track_features(np.asarray(geometry, float), TrackFeatureConfig())
        else:
            raise ValueError(f'unknown track {track!r}: pass its centre line as `geometry`')
        z = np.clip((raw - self.track_scaler.mean) / self.track_scaler.std, -self.track_scaler.z_clip, self.track_scaler.z_clip)
        return np.where(np.isfinite(z), z, 0.)

    def g(self, source=None):
        """One-hot of a known source; None -> QUERY_GAME ('uniform' or a game name); unknown -> uniform."""
        if source is None and QUERY_GAME != 'uniform':
            source = QUERY_GAME
        if source in self.sources:
            return np.eye(len(self.sources))[self.sources.index(source)]
        return np.full(len(self.sources), 1. / len(self.sources))

    def state(self, track=None, style=None, source=None, geometry=None) -> torch.Tensor:
        s = np.zeros(N_S)
        if style is not None and self.style_scaler is not None:
            s = self.style_scaler.transform(np.asarray(style, float).reshape(1, -1), [track])[0][0]
        return torch.as_tensor(np.concatenate([s, self.z(track, geometry), self.g(source)]), dtype=torch.float32)

    # ---- the TD3 critic -----------------------------------------------------------------------------
    def critic(self, track=None, source=None) -> TwinCritic:
        """TwinCritic for one track (Barcelona head / T3 segment context bound); members are the loaded models (frozen,
        not shared between the twins)."""
        if self.t3:
            from .c3_segment import BoundSegment, _pos
            sc = self.meta['segment_context']
            key = f'{GATE_GROUPS.get(source, source)}|{track}' if source is not None else None
            ctx = np.asarray(sc['ctx'], float)
            if key in sc['keys'] and sc['has_ctx'][sc['keys'].index(key)]:
                c = ctx[sc['keys'].index(key)]
            else:
                c = np.zeros(ctx.shape[1:])
                c[:, :2] = _pos(c.shape[0])[0]
            return TwinCritic([BoundSegment(m, c) for m in self.models])
        extra = [(_HeadTerm(h) if (h is not None and track == self.meta['barcelona']) else None) for h in self.heads]
        return TwinCritic(self.models, extra=extra)

    # ---- feasibility and support --------------------------------------------------------------------
    def knob_feasibility(self, p):
        return _knob_feasibility(p, self.car)

    def support_box(self, game=None):
        if game is not None:
            lo, hi = self._per_game[game]
            return lo.copy(), hi.copy()
        return self._low.copy(), self._high.copy()

    def off_support(self, p, game=None):
        lo, hi = self.support_box(game)
        if torch.is_tensor(p):
            return ((p < p.new_tensor(lo)) | (p > p.new_tensor(hi))).any(-1)
        p = np.asarray(p)
        return ((p < lo) | (p > hi)).any(-1)


def hard_rule(critic: TwinCritic, state, P, tol: float = 1e-6) -> np.ndarray:
    """C3-R15: mean |dq/dp_k| per knob over the rows (state (n, d) or (d,), P (n, 15)); raises if p is not 15 wide or
    any knob's mean gradient is <= tol. Returns the per-knob means."""
    P = torch.as_tensor(np.asarray(P), dtype=torch.float32)
    if P.shape[-1] != len(KNOB_ORDER):
        raise ValueError(f'p must be (..., {len(KNOB_ORDER)}) in KNOB_ORDER')
    st = torch.as_tensor(state, dtype=torch.float32)
    st = st.expand(len(P), st.shape[-1]) if st.dim() == 1 else st
    p = P.clone().requires_grad_(True)
    critic.Q1(st, p).sum().backward()
    g = p.grad.abs().mean(0).numpy()
    if not (np.isfinite(g).all() and (g > tol).all()):
        bad = [KNOB_ORDER[i] for i in np.flatnonzero(~(g > tol))]
        raise AssertionError(f'hard rule (C3-R15): knobs without gradient: {bad}')
    return g


__all__ = ['C3Bundle', 'FORMAT', 'ROLES', 'hard_rule', 'save_c3_bundle']
