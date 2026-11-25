#!/usr/bin/env python
"""C3-R5: centre lines of the older F1 2020 layouts and the F1 2020-only circuits -> data/tracks_extra/.

The pinned bacinger/f1-circuits commits of docs/research/f1_game_track_layouts.md (sections 2.1 and 3;
`c3_config.BACINGER_PINNED`), converted with the C2 recipe (scripts/fetch_track_geometry.py: ENU tangent plane,
periodic smoothing spline at 5 m, PLACEHOLDER constant width, direction and start from the gate on the game laps of
that layout). Raw files go to data/tracks_extra/raw/bacinger/<id>@<commit7>/ (gitignored, own directory each,
size-capped, parsed as JSON only). The polyline length of every candidate (converted and TUM) is measured and printed
next to the official length, then every candidate goes through the gate on the F1 2020 laps of its layout.
A changed raw file stops the script unless --update (QA M13, as C2). No username is read into the output.

Usage: .venv/bin/python scripts/fetch_track_geometry_c3.py [--offline] [--update]
"""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import fetch_track_geometry as F                                                    # noqa: E402
from rlsetup.critic.c3_build import gate_layout, layout_candidates                   # noqa: E402
from rlsetup.critic.c3_config import BACINGER_PINNED, C3Config, LAYOUT_CANDIDATES, LAYOUT_OVERRIDES  # noqa: E402
from rlsetup.critic.config import Config                                            # noqa: E402
from rlsetup.critic.geometry import polyline_length                                  # noqa: E402
from rlsetup.critic.sources.f1_all import F1AllGamesAdapter                          # noqa: E402
from rlsetup.critic.sources.f1laps import STEER_KAPPA_SIGN, load_exports             # noqa: E402


def f1_2020_laps(cfg3: C3Config):
    """{layout key: [(raw distance, raw steer)]} of the F1 2020 laps that pass the C3-R4 QC (steer scale irrelevant
    for the gate: corr is scale invariant)."""
    root = Path(cfg3.data.telemetry_root).expanduser() / 'F1_2020' / 'data'
    data = load_exports([root], log=lambda *a: None, games=('F1 2020',), sort_time_map=False)
    ad = F1AllGamesAdapter()
    out = {}
    for k in sorted(data.laps):
        lap = data.laps[k]
        if not lap.has_samples:
            continue
        si = ad.style_inputs(lap)
        if si.ok:
            key = LAYOUT_OVERRIDES.get((lap.game, lap.track), lap.track)
            out.setdefault(key, []).append((si.raw_distance_m, si.raw_steer_deg))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--update', action='store_true')
    args = ap.parse_args(argv)
    cfg, cfg3 = Config(), C3Config()
    xcfg = cfg.extra_geometry
    raw_root, out_dir = Path(xcfg.raw_dir), Path(cfg.geometry.extra_dir)
    laps = f1_2020_laps(cfg3)
    stem_layout = {stem: lay for lay, cands in LAYOUT_CANDIDATES.items() for kind, stem in cands if kind == 'extra'}
    lic_cache = {}
    for stem, (gid, commit, official) in BACINGER_PINNED.items():
        c = replace(cfg, extra_geometry=replace(xcfg, commit=commit))
        rdir = raw_root / f'{gid}@{commit[:7]}'
        if commit not in lic_cache:
            lp = rdir / 'LICENSE.md'
            lurl = xcfg.licence_url.format(repo=xcfg.repo, commit=commit)
            lic = lp.read_bytes() if args.offline else F.download(lurl, lp, xcfg.max_download_bytes)
            lic_cache[commit] = {'name': 'MIT', 'url': lurl, 'sha256': hashlib.sha256(lic).hexdigest(),
                                 'copy': F.LICENSE_COPY,
                                 'copyright': next((l.strip() for l in lic.decode('utf-8', 'replace').splitlines()
                                                    if 'Copyright' in l), '')}
        url = xcfg.url.format(repo=xcfg.repo, commit=commit, id=gid)
        raw_path = rdir / f'{gid}.geojson'
        raw = raw_path.read_bytes() if args.offline else F.download(url, raw_path, xcfg.max_download_bytes)
        sha = hashlib.sha256(raw).hexdigest()
        side_path = out_dir / f'{stem}.json'
        if side_path.is_file() and not args.update:
            old = json.loads(side_path.read_text()).get('source', {}).get('sha256')
            if old != sha:
                raise SystemExit(f'{stem}: raw sha256 {sha[:12]} != sidecar {str(old)[:12]}; re-run with --update')
        lay = stem_layout[stem]
        side = F.convert(stem, gid, raw, sha, laps.get(lay, []), c, out_dir, url, lic_cache[commit])
        side['layout_key'] = lay
        side['official_length_m'] = official
        side['measured_length_m'] = polyline_length(np.loadtxt(out_dir / f'{stem}.csv', delimiter=',', comments='#')[:, :2])
        side_path.write_text(json.dumps(side, indent=1) + '\n')
        print(f"{stem:18s} {gid}@{commit[:7]}: {side['vertices']} vertices, measured {side['measured_length_m']:.0f} m "
              f"(official {official:.0f}), direction {side['direction']}, {len(laps.get(lay, []))} F1 2020 laps")
    print('\nper-layout gate on the F1 2020 laps (full bar 0.85; z relaxed bar 0.80):')
    for lay in sorted(LAYOUT_CANDIDATES):
        L = laps.get(lay, [])
        tg = gate_layout(lay, L, cfg, STEER_KAPPA_SIGN, ['F1 2020'] * len(L))
        for g, r in tg.results:
            print(f'{lay:18s} {g.kind:5s} {g.stem:18s} laps {r.n_laps:3d} L_geo {r.L_geo:7.0f} L_game {r.L_game:7.0f} '
                  f'dL {100 * r.length_rel:+6.2f} % |corr| {r.median_abs_corr:.3f} '
                  f"{'PASS' if r.passed else 'FAIL ' + r.reason}")
        if not tg.results:
            print(f'{lay:18s} no candidate geometry ({len(L)} laps)')
    for g in layout_candidates('spain_pre2023', cfg):
        print(f'spain_pre2023 candidate {g.kind}:{g.stem} measured length {polyline_length(g.xy):.0f} m')


if __name__ == '__main__':
    main()
