"""A3 S1: the R6b measurement protocol (docs/specs/A3_single_track_final.md §3). Job lists (frozen, hashed manifests)
for the three diagnostics and the rows / tables the analysis reads. Jobs run through the A2 scheduler
(scripts/a2_pilot.py run) with the A2 job code: `job.run_scored` (config.SnapshotScoring) and
`rescore.rescore_snapshot`.

  D-1  re-score, no new fine-tune: for each of the 40 stored R6b fine-tune jobs (a2_finalize r6b benchmark 12,
       r6b_local screen 10, r6b_holdout 18) the snapshot it did not keep gets the 7-clean-in-30 label; plus a frozen
       (no fine-tune) scored job per distinct setup and for the R6b native setup (L_0).
  D-2  trend: 30k fine-tune, snapshot every 5k, each scored; setups native, lookup02, pert4, residual_actor,
       a1_median_seed0; seeds 18, 19 (10 jobs).
  D-3  control: R6b native setup, the R6b protocol (20k, snapshots 10k / 20k, both scored); seeds 12-17 (6 jobs).
Every job uses the R6b driver pinned by sha256 in a2_finalize/protocol.json (best_aided.zip + its saved config, which
carries the throttle remap) and the one A2 configuration shared by all 40 R6b jobs; only `scoring` (and for D-2 the
fine-tune length / snapshot grid) is added. Times [s], distances [m on Track.path s].
"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from ..a2 import config as C
from ..a2.labels import label7, LABEL_RULE, setup_key

FINALIZE = C.OUT_ROOT.resolve() / 'a2_finalize'     # resolved: runs/ is a symlink in a worktree, and the manifests
ROOT = C.OUT_ROOT.resolve() / 'a3_s1'               # must not depend on which checkout built them
PROTOCOL_JSON = FINALIZE / 'protocol.json'
D1_SOURCES = (('r6b', 'r6b/lists/benchmark.json'), ('r6b', 'r6b_local/lists/screen1.json'),
              ('r6b_holdout', 'r6b_holdout/lists/references.json'), ('r6b_holdout', 'r6b_holdout/lists/direct.json'),
              ('r6b_holdout', 'r6b_holdout/lists/actor.json'))     # (jobs root, list), relative to FINALIZE
N_D1_SOURCES = 40
NATIVE = 'native'
D2_SETUPS = (NATIVE, 'lookup02', 'pert4', 'residual_actor', 'a1_median_seed0')
D2_SEEDS = (18, 19)
D2_TOTAL_STEPS = 30_000
D2_CHECKPOINTS = tuple(range(5_000, D2_TOTAL_STEPS + 1, 5_000))
D3_SEEDS = tuple(range(12, 18))
FROZEN_SEED = 0                  # a frozen job has no fine-tune; its seed only enters the job id
GROUPS = {'d1r': 'a3d1r', 'd1f': 'a3d1f', 'd2': 'a3d2', 'd3': 'a3d3'}
TAGS = {'d1r': 'a3-s1-d1-rescore', 'd1f': 'a3-s1-d1-frozen', 'd2': 'a3-s1-d2', 'd3': 'a3-s1-d3'}
DIAGNOSTICS = ('d1', 'd2', 'd3')


def sha256_json(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


# --- sources ---------------------------------------------------------------------------------------------------------
def pinned_driver(protocol):
    """The R6b driver pins of a2_finalize/protocol.json as a config.DriverSource dict."""
    return {'name': 'r6b_best_aided', 'config_path': protocol['r6b_native_config'],
            'checkpoint_path': protocol['r6b_native_checkpoint'], 'config_sha256': protocol['r6b_native_config_sha256'],
            'checkpoint_sha256': protocol['r6b_native_checkpoint_sha256']}


def load_sources(finalize=FINALIZE, n_expected=N_D1_SOURCES):
    """The stored R6b fine-tune jobs: [{'spec', 'job_dir', 'result', 'list', 'list_hash'}], after checking each list's
    hash, the driver pins against protocol.json, one shared configuration, and a matching result.json per job."""
    from ..a2.joblist import list_hash
    from ..provenance import sha256_file
    finalize = Path(finalize)
    protocol = json.loads((finalize / 'protocol.json').read_text())
    drv = pinned_driver(protocol)
    out, configs = [], set()
    for root, rel in D1_SOURCES:
        m = json.loads((finalize / rel).read_text())
        if m['list_hash'] != list_hash(m['jobs']):
            raise ValueError(f'{rel}: list hash does not match its jobs')
        for s in m['jobs']:
            if s['config'].get('driver') != drv:
                raise ValueError(f"{rel} {s['job_id']}: driver differs from protocol.json")
            d = finalize / root / 'jobs' / f"{s['group']}_{s['name']}_s{s['seed']}_{s['job_id']}"
            r = json.loads((d / 'result.json').read_text())
            if r['job'] != s['job_id'] or not s['finetune']:
                raise ValueError(f'{d.name}: result.json does not match its spec')
            configs.add(json.dumps(s['config'], sort_keys=True))
            out.append({'spec': s, 'job_dir': d, 'result': r, 'list': str(finalize / rel), 'list_hash': m['list_hash'],
                        'list_sha256': sha256_file(finalize / rel)})
    if len(configs) != 1:
        raise ValueError(f'the R6b source jobs use {len(configs)} configurations, expected 1')
    if len(out) != n_expected:
        raise ValueError(f'{len(out)} R6b source jobs, expected {n_expected}')
    return out, json.loads(configs.pop()), protocol


def scored_config(base, total_steps=None, checkpoints=None):
    """`base` (A2Config dict) with SnapshotScoring on and, if given, another fine-tune length / snapshot grid."""
    a = C.config_from_dict(base)
    ft = a.finetune if total_steps is None else replace(a.finetune, total_steps=int(total_steps),
                                                         checkpoints=tuple(int(c) for c in checkpoints))
    return replace(a, finetune=ft, scoring=C.SnapshotScoring()).to_dict()


def setups_by_name(sources):
    """{name: physical (list)} of the source setups; a name must map to one physical vector."""
    out = {}
    for x in sources:
        s = x['spec']
        if out.setdefault(s['name'], s['physical']) != s['physical']:
            raise ValueError(f"setup {s['name']} has two physical vectors in the sources")
    return out


# --- job lists -------------------------------------------------------------------------------------------------------
def d1_specs(sources, base, native_physical, spec_fn):
    """D-1: one re-score per source job (its not-kept snapshot) + one frozen scored job per distinct setup (+ native).
    spec_fn = joblist.make_spec (critic annotation); a stub in tests."""
    from ..a2.rescore import RESCORE_KIND, rescore_id, rescore_source
    specs = []
    for x in sources:
        s = x['spec']
        src = {**rescore_source(x['job_dir'], x['result']), 'list': x['list'], 'list_hash': x['list_hash'],
               'group': s['group'], 'name': s['name']}
        jid = rescore_id(src, s['config'], TAGS['d1r'])
        specs.append({'kind': RESCORE_KIND, 'job_id': jid, 'group': GROUPS['d1r'], 'name': f"{s['group']}_{s['name']}",
                      'seed': s['seed'], 'finetune': True, 'physical': s['physical'], 'p': s['p'], 'critic': s['critic'],
                      'source': src, 'tag': TAGS['d1r'], 'config': s['config']})
    cfg = scored_config(base)
    seen = {}
    for name, x in [(NATIVE, list(native_physical))] + list(setups_by_name(sources).items()):
        k = setup_key(x)
        if k in seen:
            raise ValueError(f'setup {name} duplicates {seen[k]}')
        seen[k] = name
        specs.append(spec_fn(GROUPS['d1f'], name, x, FROZEN_SEED, False, cfg,
                             {'rule': 'A3 S1 D-1: frozen R6b, every snapshot scoring (step 0)'}, TAGS['d1f']))
    return specs


def d2_specs(sources, base, native_physical, spec_fn):
    cfg = scored_config(base, D2_TOTAL_STEPS, D2_CHECKPOINTS)
    named = {**setups_by_name(sources), NATIVE: list(native_physical)}
    return [spec_fn(GROUPS['d2'], n, named[n], seed, True, cfg,
                    {'rule': 'A3 S1 D-2: 30k fine-tune, snapshot every 5k, each scored'}, TAGS['d2'])
            for n in D2_SETUPS for seed in D2_SEEDS]


def d3_specs(base, native_physical, spec_fn):
    cfg = scored_config(base)
    return [spec_fn(GROUPS['d3'], NATIVE, list(native_physical), seed, True, cfg,
                    {'rule': 'A3 S1 D-3: R6b native control, R6b protocol (20k; 10k / 20k scored)'}, TAGS['d3'])
            for seed in D3_SEEDS]


def protocol_of(diag, sources, base, protocol):
    """What the manifest freezes besides the job specs (hashed with them)."""
    lists = sorted({(x['list'], x['list_hash'], x['list_sha256']) for x in sources})
    return {'stage': 'A3 S1', 'diagnostic': diag, 'spec': 'docs/specs/A3_single_track_final.md §3',
            'driver': pinned_driver(protocol), 'a2_finalize_protocol': str(PROTOCOL_JSON),
            'label_rule': LABEL_RULE, 'base_config_sha256': sha256_json(base),
            'source_lists': [{'path': p, 'list_hash': h, 'sha256': f} for p, h, f in lists],
            'd2': {'setups': D2_SETUPS, 'seeds': D2_SEEDS, 'checkpoints': D2_CHECKPOINTS},
            'd3': {'seeds': D3_SEEDS}, 'window_m': list(C.SnapshotScoring().window_m),
            'kstar': kstar_doc()}


def kstar_doc():
    """The K* rule and its thresholds (kstar.frozen_doc), frozen with every S1 manifest (architect check §5.2)."""
    from .kstar import frozen_doc
    return frozen_doc()


def frozen_clean_rates(frozen_rows):
    """{setup: clean rate of its frozen (step 0) D-1 label}, the reference of K* rule (ii)."""
    return {r['setup']: r['clean_rate'] for r in frozen_rows if int(r['step']) == 0}


def manifest_sha256(specs, protocol):
    return sha256_json({'jobs': specs, 'protocol': protocol})


CRITIC_TOL = 1e-3     # [% gap] q1 / q2 annotation of a job spec: a float32 forward pass differs by ~1e-5 between machines


def _diff(a, b, where, out):
    """Append to `out` the places (dotted names) where JSON values a and b differ (at most 8 are kept)."""
    if len(out) >= 8:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f'{where}.{k}')
            else:
                _diff(a[k], b[k], f'{where}.{k}', out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f'{where}[{i}]', out)
    elif a != b:
        out.append(where)


def manifest_diff(old, new):
    """Places where two manifests (dicts with 'jobs' and 'protocol') differ other than by where their checkout sits or
    by the critic's q1 / q2 annotation of a job (rlsetup.a2.paths.normalize; CRITIC_TOL): absolute path strings are
    compared as '<REPO>/<rest>', the annotation within CRITIC_TOL. [] = the same manifest on another machine. Every
    other field, job id, seed and physical value is compared exactly."""
    from ..a2.paths import normalize
    out = []
    oj, nj = old['jobs'], new['jobs']
    if len(oj) != len(nj):
        return ['jobs (count)']
    for i, (a, b) in enumerate(zip(oj, nj)):
        ca, cb = a.get('critic'), b.get('critic')
        if (ca is None) != (cb is None) or (ca is not None and (set(ca) != set(cb) or any(
                abs(ca[k] - cb[k]) > CRITIC_TOL for k in ca))):
            out.append(f'jobs[{i}].critic')
        _diff(normalize({k: v for k, v in a.items() if k != 'critic'}), normalize({k: v for k, v in b.items() if k != 'critic'}),
              f'jobs[{i}]', out)
    _diff(normalize(old['protocol']), normalize(new['protocol']), 'protocol', out)
    return out


def same_manifest(old, new):
    """True if manifest dicts `old` and `new` (list_hash, manifest_sha256, protocol, jobs) are the same manifest: the same
    hash, or the same list hash and no `manifest_diff` (another machine's checkout paths / critic digits only)."""
    return old.get('list_hash') == new.get('list_hash') and (
        old.get('manifest_sha256') == new.get('manifest_sha256') or not manifest_diff(old, new))


def check_manifest(path, specs, protocol):
    """Read-only twin of `freeze_manifest`: ('absent' | 'identical' | 'equivalent' | 'differs', [places]) for the
    manifest the arguments would freeze against the one stored at `path`; nothing is written."""
    from ..a2.joblist import list_hash
    path = Path(path)
    if not path.exists():
        return 'absent', []
    d = {'list_hash': list_hash(specs), 'manifest_sha256': manifest_sha256(specs, protocol), 'jobs': specs,
         'protocol': protocol}
    old = json.loads(path.read_text())
    if old.get('list_hash') != d['list_hash']:
        return 'differs', ['list_hash']
    if old.get('manifest_sha256') == d['manifest_sha256']:
        return 'identical', []
    diff = manifest_diff(old, d)
    return ('differs', diff) if diff else ('equivalent', [])


def freeze_manifest(path, specs, protocol, provenance_fn=dict, now=None):
    """Write the manifest once; afterwards only verify it. A manifest with another list hash or manifest sha256 is
    never overwritten (SystemExit). Returns the stored manifest. The stored manifest of another machine still
    verifies (the new one is built from the same files and code, so it has the same list hash and differs, if at
    all, by absolute checkout paths and the last digits of the critic annotation; `manifest_diff`): the stored one is
    returned and its hash stays the identity. Any other difference is refused as before."""
    from ..a2.joblist import list_hash
    from ..runs import write_json
    path = Path(path)
    ids = [s['job_id'] for s in specs]
    if len(set(ids)) != len(ids):
        raise SystemExit(f'{path.name}: duplicate job ids')
    d = {'list_hash': list_hash(specs), 'manifest_sha256': manifest_sha256(specs, protocol), 'n_jobs': len(specs),
         'protocol': protocol, 'jobs': specs}
    if path.exists():
        old = json.loads(path.read_text())
        for k in ('list_hash', 'manifest_sha256'):
            if old.get(k) != d[k] and not (k == 'manifest_sha256' and old.get('list_hash') == d['list_hash']
                                           and not manifest_diff(old, d)):
                raise SystemExit(f'{path} exists with another {k} ({str(old.get(k))[:12]} != {d[k][:12]}); '
                                 'not overwritten')
        if manifest_sha256(old['jobs'], old['protocol']) != old['manifest_sha256']:
            raise SystemExit(f'{path}: stored manifest does not match its own hash')
        return old
    d.update(created_utc=now, provenance=provenance_fn())
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, d)
    return d


# --- rows for the analysis -------------------------------------------------------------------------------------------
def _fail_positions(sto):
    return [{'termination': x['termination'], 's_m': x['end_s_track']} for x in sto if not x['clean']]


def _label_fields(lab):
    return {k: lab[k] for k in ('reliable', 'n_clean', 'attempts', 'clean_rate', 'mean7_s')}


def _det_fields(rep):
    return {'det_n_flying': rep['n_flying'], 'det_full': rep['n_flying'] >= rep['n_flying_expected'],
            'det_mean_s': rep['mean_flying_s'], 'det_termination': rep['termination'], 'det_end_s_m': rep['end_s_track']}


def source_rows(sources, rescored):
    """D-1 rows: per source job and snapshot (10k, 20k). Kept snapshot: label of the stored stochastic episodes; the
    other: the D-1 re-score (rescored {source job id: result}); missing -> pending (no row)."""
    rows = []
    for x in sources:
        s, r = x['spec'], x['result']
        for c in r['candidates']:
            if c['step'] == r['kept_step']:
                sto = r['stochastic']
            elif s['job_id'] in rescored:
                sto = rescored[s['job_id']]['stochastic']
            else:
                continue
            rows.append({'diag': 'd1', 'setup': s['name'], 'seed': s['seed'], 'step': c['step'], 'job': s['job_id'],
                         'kept': c['step'] == r['kept_step'], 'p': s['p'], **_label_fields(label7(sto)),
                         **_det_fields(c['report']), 'sto_failures': _fail_positions(sto)})
    return rows


def scored_rows(results, diag):
    """Rows of scored jobs (D-1 frozen, D-2, D-3): one per (job, snapshot)."""
    rows = []
    for r in results:
        tf = (r.get('finetune_record') or {}).get('training_failures', [])
        for x in r['snapshots']:
            rows.append({'diag': diag, 'setup': r['name'], 'seed': r['seed'], 'step': x['step'], 'job': r['job'],
                         'p': r['p_applied'], **_label_fields(x['label']), **_det_fields(x['report']),
                         'sto_failures': _fail_positions(x['stochastic']), 'window': x['window'], 'drift': x['drift'],
                         'drift_states_sha256': r['drift_states']['sha256'],
                         'training_failures': [f for f in tf if f['step'] <= x['step']]})
    return rows


# --- D-1 questions (a)-(d) -------------------------------------------------------------------------------------------
def paired_20k_10k(rows):
    """(a) per job with reliable labels at both 10k and 20k: d = L_20k - L_10k [s]; mean, sd, n, 95 % t interval."""
    from scipy.stats import t as student_t
    by = {}
    for r in rows:
        if r['step'] in (10_000, 20_000) and r['reliable']:
            by.setdefault((r['setup'], r['seed'], r['job']), {})[r['step']] = r['mean7_s']
    d = [v[20_000] - v[10_000] for v in by.values() if len(v) == 2]
    n = len(d)
    m = float(np.mean(d)) if n else math.nan
    sd = float(np.std(d, ddof=1)) if n > 1 else math.nan
    h = float(student_t.ppf(.975, n - 1) * sd / math.sqrt(n)) if n > 1 else math.nan
    return {'n': n, 'mean_s': m, 'sd_s': sd, 'ci95_s': [m - h, m + h]}


def setup_means(rows, step=None, kept=False):
    """{setup: mean over seeds of the reliable labels} at a fixed step, or at each job's kept snapshot."""
    by = {}
    for r in rows:
        if r['reliable'] and ((kept and r.get('kept')) or (not kept and r['step'] == step)):
            by.setdefault(r['setup'], []).append(r['mean7_s'])
    return {s: float(np.mean(v)) for s, v in by.items()}


def spearman_table(rows):
    """(b) Spearman of setup means under fixed-10k, fixed-20k and selected (kept), over setups present in all three."""
    from .kstar import spearman
    m = {'fixed_10k': setup_means(rows, 10_000), 'fixed_20k': setup_means(rows, 20_000),
         'selected': setup_means(rows, kept=True)}
    common = sorted(set.intersection(*(set(v) for v in m.values())))
    keys = list(m)
    rho = {f'{a}~{b}': spearman([m[a][s] for s in common], [m[b][s] for s in common])
           for i, a in enumerate(keys) for b in keys[i + 1:]}
    return {'n_setups': len(common), 'spearman': rho, 'means': m}


def gain_vs_distance(rows, frozen, p_native):
    """(c) per setup: L_K - L_0 [s] (K = 10k, 20k; L_0 = the frozen label) vs ||p - p_native||_2 (normalised p)."""
    from .kstar import spearman
    out = {}
    for k in (10_000, 20_000):
        m = setup_means(rows, k)
        pts = []
        for s, v in m.items():
            f = frozen.get(s)
            if f is None or not np.isfinite(f['mean7_s']):
                continue
            dist = float(np.linalg.norm(np.asarray(f['p'], float) - np.asarray(p_native, float)))
            pts.append({'setup': s, 'distance_p': dist, 'gain_s': v - f['mean7_s']})
        out[f'{k // 1000}k'] = {'points': sorted(pts, key=lambda x: x['distance_p']),
                                'spearman_distance_gain': spearman([x['distance_p'] for x in pts],
                                                                   [x['gain_s'] for x in pts])}
    return out


def failure_positions(rows, window_m):
    """(d) stochastic failures (all episodes of each label) and det failures per step: counts, in-window counts,
    sorted end positions [m]."""
    out = {}
    for r in rows:
        o = out.setdefault(f"{r['step'] // 1000}k", {'sto_episodes': 0, 'sto_failures_s': [], 'det_failures_s': []})
        o['sto_episodes'] += r['attempts']
        o['sto_failures_s'] += [f['s_m'] for f in r['sto_failures'] if f['s_m'] is not None]
        if not r['det_full'] and r['det_end_s_m'] is not None:
            o['det_failures_s'].append(r['det_end_s_m'])
    for o in out.values():
        for k in ('sto', 'det'):
            v = sorted(o.pop(f'{k}_failures_s'))
            o[f'{k}_failures'] = len(v)
            o[f'{k}_in_window'] = sum(window_m[0] <= x <= window_m[1] for x in v)
            o[f'{k}_end_s_m'] = [round(x, 1) for x in v]
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][:-1])))


# --- D-2 tables ------------------------------------------------------------------------------------------------------
def gap_by_step(rows, a='lookup02', b='pert4'):
    """D-2 key question: label(a) - label(b) [s] per step, paired by seed (both reliable) and as a difference of means."""
    out = {}
    for k in sorted({r['step'] for r in rows}):
        la = {r['seed']: r['mean7_s'] for r in rows if r['setup'] == a and r['step'] == k and r['reliable']}
        lb = {r['seed']: r['mean7_s'] for r in rows if r['setup'] == b and r['step'] == k and r['reliable']}
        pairs = [la[s] - lb[s] for s in sorted(set(la) & set(lb))]
        out[k] = {'paired_mean_s': float(np.mean(pairs)) if pairs else math.nan, 'n_pairs': len(pairs),
                  'diff_of_means_s': (float(np.mean(list(la.values())) - np.mean(list(lb.values())))
                                      if la and lb else math.nan)}
    return out


def trend_table(rows):
    """D-2 per setup and step: label, clean rate, det full laps, drift (mean L2), min window edge margin, training
    failures so far (all / in the window)."""
    w = C.SnapshotScoring().window_m
    out = {}
    for r in sorted(rows, key=lambda r: (r['setup'], r['step'], r['seed'])):
        o = out.setdefault(r['setup'], {}).setdefault(r['step'], [])
        o.append({'seed': r['seed'], 'mean7_s': r['mean7_s'], 'clean': f"{r['n_clean']}/{r['attempts']}",
                  'det_flying': r['det_n_flying'], 'drift_mean_l2': r['drift']['mean_l2'],
                  'window_edge_min_m': min((x['edge_margin_min_m'] for x in r['window']), default=math.nan),
                  'train_failures': len(r['training_failures']),
                  'train_failures_in_window': sum(w[0] <= f['s_track_m'] <= w[1] for f in r['training_failures'])})
    return out
