"""Where the pieces of the AC car live outside this repo, and how they are verified.

Nothing here is vendored (spec docs/specs/AC_CAR_knobs.md D6 / O6): Jad's `accar` package stays in his
`ocd_first_lap-ac` worktree and is reached by sys.path (a `.pth` in the venv, or RLSETUP_ACCAR_DIR, or the
default location below), and `register()` / the backend check it against a pinned commit. The Kunos data
(F1MODELL) is read from `data/F1MODELL` of this repo, or RLSETUP_F1MODELL, or ~/Downloads/F1MODELL.

Nothing in this module imports `accar`, `ocd_lap` or numpy at import time.
"""
from pathlib import Path
import hashlib
import importlib.util
import os
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]

# Jad's accar (ocd_first_lap worktree `-ac`, branch ac-sf70h-car), commit pinned by the spec (O6).
ACCAR_PINNED_COMMIT = 'b51f7b4'
# sha256 over accar/*.py (name, NUL, bytes, NUL, sorted by name) at that commit; used when git is not available.
ACCAR_PINNED_SOURCES_SHA256 = '11f38fd17f668b635a2d80e3194e54da590e532f02e0d8efacc95bbc76ae6d1d'
# PLACEHOLDER: this machine's location of the worktree; any other machine sets RLSETUP_ACCAR_DIR or a .pth.
ACCAR_DEFAULT_DIR = Path('/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap-ac/ac_sf70h_car')
F1MODELL_CANDIDATES = (REPO_ROOT / 'data' / 'F1MODELL', Path.home() / 'Downloads' / 'F1MODELL')
# The files of the AC data folder the AC car depends on (every .ini and .lut; the folder holds nothing else that matters).
F1MODELL_SUFFIXES = ('.ini', '.lut')


class AcUnavailable(RuntimeError):
    """The AC car cannot be built here: missing accar, wrong accar commit, an ocd_lap without the AC CarSpec fields, or no F1MODELL folder."""


def _git_commit(path):
    try:
        r = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def sources_sha256(accar_pkg_dir):
    """sha256 of the accar package sources (names and bytes of accar/*.py, sorted by name)."""
    h = hashlib.sha256()
    for p in sorted(Path(accar_pkg_dir).glob('*.py')):
        h.update(p.name.encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


_ACCAR_CHECKED = {}


def _accar_spec():
    try:
        return importlib.util.find_spec('accar')
    except ValueError:                      # imported module without a spec
        return None


def accar_dir():
    """The directory that CONTAINS the `accar` package (what must be on sys.path), without importing it. Order: already importable,
    RLSETUP_ACCAR_DIR, ACCAR_DEFAULT_DIR. Raises AcUnavailable."""
    spec = _accar_spec()
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parents[1]
    for cand in (os.environ.get('RLSETUP_ACCAR_DIR'), str(ACCAR_DEFAULT_DIR)):
        if cand and (Path(cand) / 'accar' / '__init__.py').is_file():
            return Path(cand).resolve()
    raise AcUnavailable('accar (Jad\'s AC car package, ocd_first_lap-ac commit %s) not found: put its folder `ac_sf70h_car` on sys.path '
                        '(.pth in the venv) or set RLSETUP_ACCAR_DIR' % ACCAR_PINNED_COMMIT)


def accar_identity(verify=True):
    """{'dir', 'commit' (git HEAD or None), 'sources_sha256', 'pinned_commit'}; with `verify`, raises AcUnavailable unless the commit starts with the
    pinned one (or, without git, the sources digest equals the pinned digest). Cached per directory."""
    d = accar_dir()
    if d not in _ACCAR_CHECKED:
        commit = _git_commit(d)
        digest = sources_sha256(d / 'accar')
        # the files must be the pinned ones (an edited checkout fails even on the right commit); the commit is checked too where git can tell
        ok = digest == ACCAR_PINNED_SOURCES_SHA256 and (commit is None or commit.startswith(ACCAR_PINNED_COMMIT))
        _ACCAR_CHECKED[d] = ({'dir': str(d), 'commit': commit, 'sources_sha256': digest, 'pinned_commit': ACCAR_PINNED_COMMIT}, ok)
    ident, ok = _ACCAR_CHECKED[d]
    if verify and not ok:
        raise AcUnavailable(f'accar at {d} is not the pinned version {ACCAR_PINNED_COMMIT} (commit {ident["commit"]}, '
                            f'sources sha256 {ident["sources_sha256"][:12]} != {ACCAR_PINNED_SOURCES_SHA256[:12]})')
    return dict(ident)


def ensure_accar(verify=True):
    """Make `import accar` work (appends its folder to sys.path; never in front, so nothing is shadowed) and check the pinned version. Returns accar_identity()."""
    d = accar_dir()
    if _accar_spec() is None:
        sys.path.append(str(d))
    return accar_identity(verify)


def ocd_lap_supports_ac():
    """True if the importable `ocd_lap` has the CarSpec fields the AC car needs (steer_max_rad, brake_torque_Nm, setup_cls: ocd_first_lap branch
    sf70h-f1 / the `-ac` worktree; the default checkout lacks them)."""
    try:
        from ocd_lap import cars
    except ImportError:
        return False
    names = getattr(cars.CarSpec, '__dataclass_fields__', {})
    return all(k in names for k in ('steer_max_rad', 'brake_torque_Nm', 'setup_cls'))


def f1modell_dir():
    """The AC data folder: RLSETUP_F1MODELL, else this repo's data/F1MODELL, else ~/Downloads/F1MODELL (the first that has aero.ini). Raises AcUnavailable."""
    cands = ([Path(os.environ['RLSETUP_F1MODELL'])] if os.environ.get('RLSETUP_F1MODELL') else []) + list(F1MODELL_CANDIDATES)
    for c in cands:
        if (c / 'aero.ini').is_file():
            return c
    raise AcUnavailable('AC data folder F1MODELL not found (looked in %s); set RLSETUP_F1MODELL' % ', '.join(str(c) for c in cands))


_F1_HASH = {}


def f1modell_sha256(folder=None):
    """sha256 over the .ini and .lut files of the AC data folder (names and bytes, sorted by name). Cached per folder."""
    folder = Path(folder) if folder is not None else f1modell_dir()
    if folder not in _F1_HASH:
        h = hashlib.sha256()
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in F1MODELL_SUFFIXES and p.is_file():
                h.update(p.name.encode() + b'\0' + p.read_bytes() + b'\0')
        _F1_HASH[folder] = h.hexdigest()
    return _F1_HASH[folder]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_sha256():
    """sha256 over the rlsetup/ac/*.py sources (what a cache key must change with when the translator changes)."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob('*.py')):
        h.update(p.name.encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()
