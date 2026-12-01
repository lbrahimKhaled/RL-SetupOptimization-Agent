"""A3-confirm hand-over bundle: the least data another machine (the lab Windows PC) needs to resume the stopped
A3-confirm run (docs/handoff/A3_confirm_windows.md). Standard library only.

    pack    [--repo R] --out ZIP     Mac: write ZIP (+ ZIP.sha256, ZIP.manifest.txt); print size, sha256 and a manifest
    unpack  ZIP --into R [--ocd-dir D] [--sha256 HEX] [--force]
                                     PC: check the zip, extract every file and check it against the manifest; empty
                                     directories (the job-directory names of the other roots) are created; --ocd-dir D
                                     also copies the Mac's results/Catalunya track files into D/results/Catalunya if
                                     they are not there (never overwrites; says if they differ)
    verify  [--repo R] [--all]       PC: every bundle file is present with its sha256 (volatile run files only with --all)
    delta   [--repo R] --out ZIP [--light]
                                     PC: zip of every file of the run roots that is new or changed since the unpack
                                     (--light: without the job policies / traces *.pt, *.npz)
    merge   ZIP --into R             Mac: add a delta to the Mac's run roots (a finished job's result.json is never
                                     overwritten by a different one)

Paths in the zip are relative to the repo root (a3-actor-fix worktree) with '/'. The bundle holds, per root of
runs/a2_pilot: a3_confirm (protocol, lists, saved states incl. pickles, launch log, QSS cache, result.json of every
FINISHED job; job directories without a result.json, i.e. killed mid-run, are left out and are driven again); the frozen
protocols of a3_fix, a3_s4b and a3_s4 with the run.json of their runs; a3_s4_prep; a3_s1's analysis; a2_finalize's protocol, lists and the 40 R6b source results;
a3_s5 and a3_s5fix manifest, final list and their results (comparison); and the inputs: critic bundle and its C3 data,
A1 actor, R6b driver (config + checkpoint), R5 checkpoint (provenance). Plus empty directories named like the job
directories of every other root, so the fine-tune-seed guard (search.used_job_seeds) sees what it saw on the Mac.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

MANIFEST = 'A3_CONFIRM_BUNDLE.json'
LOCAL_MANIFEST = 'runs/.a3_confirm_bundle_manifest.json'          # copy kept by `unpack`, read by `verify` / `delta`
A2 = 'runs/a2_pilot'
CONFIRM = f'{A2}/a3_confirm'
VOLATILE = (f'{CONFIRM}/state/', f'{CONFIRM}/lists/', f'{CONFIRM}/cache/', f'{CONFIRM}/launch_log.jsonl')   # change while it runs
DELTA_ROOTS = (CONFIRM, f'{A2}/a3_s5confirm', 'runs/a3_platform_check')
DELTA_FILES = (f'{A2}/a3_confirm_pc.log',)
GUARD_SKIP = 'a3_confirm'            # roots whose name starts with this are the launch's own for the seed guard
OCD_EXTRA = ('results/Catalunya/safe_line.csv', 'results/Catalunya/safe_line.meta.json')   # in ocd_first_lap
INPUTS = ('runs/critic_c3/bundles_20261122_final/T0_E_critic1.pt',
          'runs/critic_c3/data/20261122_141106Z/dataset.npz', 'runs/critic_c3/data/20261122_141106Z/summary.json',
          'runs/actor_a1/deliver_20261123_120856Z/seed0.pt',
          'runs/mac/D2/bcn_f1_r6b/seed0/config.json', 'runs/mac/D2/bcn_f1_r6b/seed0/checkpoints/best_aided.zip',
          'models_main/bcn_f1_r5_step7000k/seed0/checkpoints/last.zip')
FROZEN = (f'{A2}/a3_fix/protocol.json', f'{A2}/a3_s4b/protocol.json', f'{A2}/a3_s4/protocol.json', f'{A2}/a3_s1/analysis/s1_analysis.json',
          f'{A2}/a3_s4_prep/prep.json', f'{A2}/a3_s4_prep/qss_points.json', f'{A2}/a3_s4_prep/z_rl.json',
          f'{A2}/a3_s4_prep/z_qss.json', f'{A2}/a2_finalize/protocol.json', f'{A2}/a2_finalize/local_actor/screen.json')
FINALIZE_LISTS = ('r6b/lists/benchmark.json', 'r6b_local/lists/screen1.json', 'r6b_holdout/lists/references.json',
                  'r6b_holdout/lists/direct.json', 'r6b_holdout/lists/actor.json')      # s1.D1_SOURCES
S5_OLD = ('a3_s5', 'a3_s5fix')
OLD_STATES = ('a3_fix', 'a3_s4b', 'a3_s4')       # run.json of every run (no pickles): the S5 plans of these roots, and the tests that rebuild them


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def job_dir_name(s):
    return f"{s['group']}_{s['name']}_s{s['seed']}_{s['job_id']}"


def result_ok(path):
    """True if `path` is a result.json of the job named by its directory (the A2 scheduler's 'done')."""
    try:
        return json.loads(Path(path).read_text())['job'] == Path(path).parent.name.rsplit('_', 1)[-1]
    except (OSError, ValueError, KeyError):
        return False


def list_jobs(repo, rel):
    return json.loads((repo / rel).read_text())['jobs']


# --- pack (Mac) ------------------------------------------------------------------------------------------------------
def source_bases(repo):
    """Where the files of a worktree live: the worktree itself, then the checkout its runs/ symlinks point into (the Mac's
    a3-actor-fix worktree links runs/a2_pilot, critic_c3 and actor_a1 to the main checkout, which also holds runs/mac)."""
    bases = [repo]
    link = repo / 'runs/a2_pilot'
    if link.is_symlink():
        bases.append(link.resolve().parents[1])
    return bases


def collect(repo):
    """({arcname: (group, Path)}, [empty directory arcnames], [problems])."""
    files, problems = {}, []
    bases = source_bases(repo)

    def add(group, rel, must=True):
        p = next((b / rel for b in bases if (b / rel).is_file()), None)
        if p is not None:
            files[rel] = (group, p)
        elif must:
            problems.append(f'missing {rel}')

    root = repo / CONFIRM
    for rel in ('protocol.json', 'launch_log.jsonl'):
        add('confirm', f'{CONFIRM}/{rel}', must=rel == 'protocol.json')
    for p in sorted(root.glob('lists/*.json')) + sorted(root.glob('state/*/*')) + sorted(root.glob('cache/*')):
        if p.is_file() and not p.name.endswith('.tmp'):
            files[p.relative_to(repo).as_posix()] = ('confirm', p)
    for d in sorted((root / 'jobs').glob('*')):
        if result_ok(d / 'result.json'):
            files[(d / 'result.json').relative_to(repo).as_posix()] = ('confirm_results', d / 'result.json')
    for rel in INPUTS:
        add('inputs', rel)
    for rel in FROZEN:
        add('frozen', rel)
    fin = f'{A2}/a2_finalize'
    for rel in FINALIZE_LISTS:
        add('frozen', f'{fin}/{rel}')
        root_name = rel.split('/')[0]
        root_name = 'r6b' if root_name == 'r6b_local' else root_name        # s1.D1_SOURCES: jobs root of the screen list
        if (repo / fin / rel).is_file():
            for s in list_jobs(repo, f'{fin}/{rel}'):
                add('frozen_results', f"{fin}/{root_name}/jobs/{job_dir_name(s)}/result.json")
    for name in S5_OLD:
        add('s5_old', f'{A2}/{name}/manifest.json')
        add('s5_old', f'{A2}/{name}/lists/s5_final.json')
        if (repo / A2 / name / 'lists/s5_final.json').is_file():
            for s in list_jobs(repo, f'{A2}/{name}/lists/s5_final.json'):
                add('s5_old_results', f"{A2}/{name}/jobs/{job_dir_name(s)}/result.json")
    for name in OLD_STATES:
        for b in bases:
            for p in sorted((b / A2 / name).glob('state/*/run.json')):
                files[p.relative_to(b).as_posix()] = ('old_states', p)
            if any(k.startswith(f'{A2}/{name}/state/') for k in files):
                break
    empty = set()
    base = repo / A2
    for jobs in sorted(base.glob('*/jobs')) + sorted(base.glob('*/*/jobs')):
        if jobs.relative_to(base).parts[0].startswith(GUARD_SKIP):
            continue
        for d in jobs.iterdir():
            if re.search(r'_s\d+_[0-9a-f]{12}$', d.name) and d.is_dir():
                empty.add(d.relative_to(repo).as_posix())
    have = {str(Path(k).parent.as_posix()) for k in files}
    return files, sorted(empty - have), problems


def cmd_pack(a):
    repo = Path(a.repo).resolve()
    if not a.force and sys.platform != 'win32':
        r = subprocess.run(['pgrep', '-fl', r'scripts/(a3_search|a3_s5|a2_pilot)\.py (run|job)'], capture_output=True, text=True)
        if r.stdout.strip():
            raise SystemExit('a run is still going; stop it first (or --force):\n' + r.stdout)
    files, empty, problems = collect(repo)
    if problems:
        raise SystemExit('cannot pack:\n  ' + '\n  '.join(problems))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.zip.part')
    man = {'kind': 'bundle', 'created_utc': time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime()),
           'files': {}, 'empty_dirs': empty, 'extras': {}}
    git = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    man['repo_commit'] = git.stdout.strip() or None
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for rel, (group, p) in sorted(files.items()):
            data = p.read_bytes()
            z.writestr(zipfile.ZipInfo.from_file(p, rel), data, compress_type=zipfile.ZIP_DEFLATED)
            man['files'][rel] = {'sha256': sha256_bytes(data), 'size': len(data), 'group': group,
                                 'volatile': rel.startswith(VOLATILE)}
        for rel in empty:
            zi = zipfile.ZipInfo(rel + '/')
            zi.external_attr = (0o40755 << 16) | 0x10
            z.writestr(zi, b'')
        ocd = Path(a.ocd) if a.ocd else None
        for rel in OCD_EXTRA:
            if ocd is not None and (ocd / rel).is_file():
                data = (ocd / rel).read_bytes()
                z.writestr('extras/ocd_first_lap/' + rel, data)
                man['extras']['extras/ocd_first_lap/' + rel] = {'sha256': sha256_bytes(data), 'size': len(data)}
        z.writestr(MANIFEST, json.dumps(man, indent=1, sort_keys=True))
    tmp.replace(out)
    h = sha256_file(out)
    Path(str(out) + '.sha256').write_text(f'{h}  {out.name}\n')
    lines = [f'{v["sha256"]}  {k}' for k, v in sorted(man['files'].items())] + \
            [f'{v["sha256"]}  {k}' for k, v in sorted(man['extras'].items())]
    Path(str(out) + '.manifest.txt').write_text('\n'.join(lines) + '\n')
    groups = {}
    for v in man['files'].values():
        g = groups.setdefault(v['group'], [0, 0, hashlib.sha256()])
        g[0] += 1
        g[1] += v['size']
        g[2].update(v['sha256'].encode())
    print(f'{out}  {out.stat().st_size / 1e6:.1f} MB  ({len(files)} files, {len(empty)} empty dirs, '
          f'{len(man["extras"])} extras; repo commit {man["repo_commit"]})')
    print(f'zip sha256  {h}')
    print('group (files, bytes, digest of the file hashes):')
    for k, (n, size, d) in sorted(groups.items()):
        print(f'  {k:<16} {n:>5} {size:>12}  {d.hexdigest()[:16]}')
    print(f'full manifest: {out}.manifest.txt ({len(lines)} lines "sha256  path", also inside the zip as {MANIFEST})')


# --- unpack / verify (PC) ---------------------------------------------------------------------------------------------
def read_manifest(z):
    return json.loads(z.read(MANIFEST))


def cmd_unpack(a):
    zp, repo = Path(a.zip), Path(a.into).resolve()
    side = Path(str(zp) + '.sha256')
    want = a.sha256 or (side.read_text().split()[0] if side.exists() else None)
    got = sha256_file(zp)
    if want and got != want.lower():
        raise SystemExit(f'zip sha256 {got} != expected {want}: the file was damaged or changed in transfer')
    print(f'zip sha256 {got} ' + ('(matches)' if want else '(nothing to compare with: pass --sha256 HEX)'))
    bad, new, same = [], 0, 0
    with zipfile.ZipFile(zp) as z:
        man = read_manifest(z)
        here = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or None
        print(f"bundle made at repo commit {man.get('repo_commit')}; this checkout: {here}" +
              ('' if here == man.get('repo_commit') else '   <-- NOT the same commit: check out the one the Mac printed'))
        for rel, info in sorted(man['files'].items()):
            dest = repo / rel
            data = z.read(rel)
            if sha256_bytes(data) != info['sha256']:
                bad.append(f'{rel}: damaged inside the zip')
                continue
            if dest.exists():
                if sha256_file(dest) == info['sha256']:
                    same += 1
                    continue
                if not a.force:
                    bad.append(f'{rel}: exists with other content (use --force to overwrite)')
                    continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            new += 1
        for rel in man['empty_dirs']:
            (repo / rel).mkdir(parents=True, exist_ok=True)
        for rel, info in man.get('extras', {}).items():
            data = z.read(rel)
            if a.ocd_dir:
                dest = Path(a.ocd_dir) / rel.split('extras/ocd_first_lap/', 1)[1]
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
                    print(f'  extra written: {dest}')
                else:
                    print(f'  extra {dest.name}: ' + ('same as the Mac\'s' if sha256_file(dest) == info['sha256']
                                                     else 'DIFFERENT from the Mac\'s (left as it is; see the handoff)'))
        (repo / LOCAL_MANIFEST).parent.mkdir(parents=True, exist_ok=True)
        (repo / LOCAL_MANIFEST).write_text(json.dumps(man, indent=1, sort_keys=True))
    print(f'{new} files written, {same} already identical, {len(man["empty_dirs"])} empty directories ensured')
    if bad:
        raise SystemExit('PROBLEMS:\n  ' + '\n  '.join(bad[:20]))
    print('unpack OK; next: verify, then the check command of the handoff')


def cmd_verify(a):
    repo = Path(a.repo).resolve()
    mp = repo / LOCAL_MANIFEST
    if not mp.exists():
        raise SystemExit(f'{mp} missing: unpack the bundle first')
    man = json.loads(mp.read_text())
    bad, n, skipped = [], 0, 0
    for rel, info in sorted(man['files'].items()):
        if info['volatile'] and not a.all:
            skipped += 1
            continue
        p = repo / rel
        if not p.is_file():
            bad.append(f'missing {rel}')
        elif sha256_file(p) != info['sha256']:
            bad.append(f'changed {rel}')
        n += 1
    bad += [f'missing directory {d}' for d in man['empty_dirs'] if not (repo / d).is_dir()]
    print(f'{n} files checked' + (f', {skipped} run files (state, lists, cache, launch log) skipped: --all checks them too'
                                  if skipped else '') + f', {len(man["empty_dirs"])} directories')
    if bad:
        raise SystemExit('VERIFY FAILED:\n  ' + '\n  '.join(bad[:30]) + (f'\n  ... {len(bad) - 30} more' if len(bad) > 30 else ''))
    print('verify OK: the files are those of the Mac bundle')


# --- delta (PC) and merge (Mac) -----------------------------------------------------------------------------------------
def cmd_delta(a):
    repo = Path(a.repo).resolve()
    man = json.loads((repo / LOCAL_MANIFEST).read_text()) if (repo / LOCAL_MANIFEST).exists() else {'files': {}}
    old = {k: v['sha256'] for k, v in man['files'].items()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cand = [repo / f for f in DELTA_FILES if (repo / f).is_file()]
    for r in DELTA_ROOTS:
        cand += [p for p in sorted((repo / r).rglob('*')) if p.is_file() and not p.name.endswith(('.tmp', '.part'))]
    dm = {'kind': 'delta', 'created_utc': time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime()), 'files': {},
          'light': bool(a.light), 'empty_dirs': [], 'extras': {}}
    skipped = 0
    tmp = out.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for p in cand:
            rel = p.relative_to(repo).as_posix()
            if a.light and '/jobs/' in rel and rel.endswith(('.pt', '.npz')):
                skipped += 1
                continue
            h = sha256_file(p)
            if old.get(rel) == h:
                continue
            z.write(p, rel)
            dm['files'][rel] = {'sha256': h, 'size': p.stat().st_size, 'group': 'delta', 'volatile': False}
        z.writestr(MANIFEST, json.dumps(dm, indent=1, sort_keys=True))
    tmp.replace(out)
    h = sha256_file(out)
    Path(str(out) + '.sha256').write_text(f'{h}  {out.name}\n')
    print(f'{out}  {out.stat().st_size / 1e6:.1f} MB  ({len(dm["files"])} new or changed files'
          f'{f", {skipped} job *.pt / *.npz left out (--light)" if skipped else ""})\nzip sha256  {h}')


def cmd_merge(a):
    zp, repo = Path(a.zip), Path(a.into).resolve()
    side = Path(str(zp) + '.sha256')
    if side.exists() and sha256_file(zp) != side.read_text().split()[0]:
        raise SystemExit('zip sha256 differs from its .sha256 file')
    bad, new, upd, same = [], [], [], 0
    with zipfile.ZipFile(zp) as z:
        man = read_manifest(z)
        if man['kind'] != 'delta':
            raise SystemExit('not a delta zip')
        plan = []
        for rel, info in sorted(man['files'].items()):
            data = z.read(rel)
            if sha256_bytes(data) != info['sha256']:
                bad.append(f'{rel}: damaged inside the zip')
                continue
            dest = repo / rel
            if dest.exists():
                if sha256_file(dest) == info['sha256']:
                    same += 1
                    continue
                if rel.endswith('/result.json') and result_ok(dest):
                    bad.append(f'{rel}: a finished job here has another result; not overwritten')
                    continue
                upd.append(rel)
            else:
                new.append(rel)
            plan.append((dest, data))
        if bad:
            raise SystemExit('merge refused, nothing written:\n  ' + '\n  '.join(bad[:20]))
        for dest, data in plan:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    print(f'merged into {repo}: {len(new)} new files, {len(upd)} replaced (state, lists, logs and files of killed jobs), '
          f'{same} identical')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('pack')
    p.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--out', required=True)
    p.add_argument('--ocd', default=os.environ.get('A2_OCD_F1_WORKTREE', str(Path.home() / 'Desktop/RESEARCH/ocd_first_lap-f1')))
    p.add_argument('--force', action='store_true')
    p = sp.add_parser('unpack')
    p.add_argument('zip')
    p.add_argument('--into', required=True)
    p.add_argument('--ocd-dir')
    p.add_argument('--sha256')
    p.add_argument('--force', action='store_true')
    p = sp.add_parser('verify')
    p.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--all', action='store_true')
    p = sp.add_parser('delta')
    p.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--out', required=True)
    p.add_argument('--light', action='store_true')
    p = sp.add_parser('merge')
    p.add_argument('zip')
    p.add_argument('--into', required=True)
    a = ap.parse_args()
    {'pack': cmd_pack, 'unpack': cmd_unpack, 'verify': cmd_verify, 'delta': cmd_delta, 'merge': cmd_merge}[a.cmd](a)


if __name__ == '__main__':
    main()
