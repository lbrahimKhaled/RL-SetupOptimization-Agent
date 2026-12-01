"""Where the files named in frozen configs and manifests live on THIS machine (Mac or Windows).

A frozen A2 / A3 object (a driver pin, a job config, a protocol, a prepare output) stores the absolute path of a file
as the machine that wrote it saw it, e.g. `/Users/<name>/Documents/RL-SetupOptimization-Agent/runs/...`. Those strings
are part of an identity: the job id hashes the config, a manifest hashes its protocol. They must therefore never be
rewritten. Instead:

  `localize(path)`   the file to open on this machine. The stored path itself when it exists here (the Mac: nothing
                     changes), else the same file below this checkout (everything after the `RL-SetupOptimization-Agent`
                     or `RL-SetupOptimization-Agent-<worktree>` folder of the stored path, appended to REPO_ROOT, then
                     to a sibling checkout with that folder name). The files are pinned by sha256 wherever it matters,
                     so a wrong file is refused by the caller, not trusted.
  `normalize(obj)`   a JSON object with every absolute path string reduced to `<REPO>/<rest>` ('/'-separated), for
                     comparing two objects that differ only in where their checkout sits (never for hashing).

Environment `A3_LOCALIZE_STRICT=1`: never fall back to the stored path (a rehearsal on the Mac of what a PC without the
Mac's folders sees: a file missing from the checkout is then an error, not silently read from its old place).
"""
from pathlib import Path
import os
import re
from ..provenance import REPO_ROOT

_MARK = re.compile(r'^RL-SetupOptimization-Agent(-[A-Za-z0-9_.]+)?$')
_ABS = re.compile(r'^(/|[A-Za-z]:[\\/]|\\\\)')          # POSIX, drive-letter and UNC absolute paths


def _parts(s):
    return [x for x in re.split(r'[\\/]+', str(s)) if x]


def _after_marker(s):
    """(marker folder, parts after it) of a path string, or None when it has no repo folder."""
    parts = _parts(s)
    for i, x in enumerate(parts):
        if _MARK.match(x):
            return x, parts[i + 1:]
    return None


def _strict():
    return os.environ.get('A3_LOCALIZE_STRICT', '') not in ('', '0')


def localize(path, repo_root=None):
    """The `Path` to open for the stored path string `path` (see the module docstring). A path that cannot be found
    anywhere is returned as given, so the caller's own open() names it in its error."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    p = Path(path)
    if not _strict() and p.exists():
        return p
    hit = _after_marker(path)
    if hit is not None:
        name, rest = hit
        for base in (root, root.parent / name):
            q = base.joinpath(*rest)
            if q.exists():
                return q
    elif not _ABS.match(str(path)):
        q = root / p                                    # a relative path is relative to this checkout
        if q.exists():
            return q
    return p


def canonical(s, repo_root=None):
    """`s` with a leading absolute path into a repo checkout replaced by '<REPO>/<rest>' ('/'-separated); other strings
    unchanged. The repo folder is found by name (`RL-SetupOptimization-Agent[-worktree]`) or as the prefix REPO_ROOT."""
    if not isinstance(s, str) or not _ABS.match(s):
        return s
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    hit = _after_marker(s)
    if hit is not None:
        return '<REPO>/' + '/'.join(hit[1])
    rp, sp = _parts(root), _parts(s)
    if sp[:len(rp)] == rp and len(rp) > 0:
        return '<REPO>/' + '/'.join(sp[len(rp):])
    return s


def normalize(obj, repo_root=None):
    """JSON object `obj` (dict / list / scalars) with `canonical` applied to every string value and dict key."""
    if isinstance(obj, dict):
        return {canonical(k, repo_root): normalize(v, repo_root) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [normalize(v, repo_root) for v in obj]
    return canonical(obj, repo_root)
