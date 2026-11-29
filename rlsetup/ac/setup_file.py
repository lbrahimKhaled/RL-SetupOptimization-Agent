"""Read a setup file saved by the game (`[ITEM]` / `VALUE=` blocks of setup.ini items) into an `ACSetup` (docs/specs/AC_DRIVER_4b.md §8.1).

Strict on the 15 knobs, descriptive on everything else (Ibrahim, 29 Nov 2026, decision 3):
  * every knob section (left AND right: SPRING_RATE_LF / RF, WING_1 / WING_2, ...) must be present, numeric, equal left = right, inside the MIN..MAX of
    F1MODELL's setup.ini and on its grid (`ItemBounds.problems`, the hard rule: no knob value outside setup.ini MIN..MAX or off the grid, ever), decode
    to a value inside the knob box (`ACSetup`), and reproduce the file's VALUEs through `ACSetup.saved_values()`; any violation raises `SetupFileError`
    (all violations in one message);
  * the other sections (FUEL, TYRES, dampers, packers, ...) are checked against setup.ini too but only REPORTED (`SetupFileReport.non_knob_problems`):
    the replica keeps its own fixed data for them (AC_CAR_knobs.md).
Decoding: SHOW_CLICKS=2 items store the index from MIN in STEP, SHOW_CLICKS=0 items the item value (`ItemBounds.decode`, camber in 0.1 deg).

Paths are resolved against REPO_ROOT when relative (spawn workers have another cwd). The result is cached per (path, file sha256): the file is read and
checked once per process. Pure parsing: no ocd_lap, no accar. `rlsetup.assetto.car_probe.setups` (SetupBounds) is imported on first use only.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import re

from .knobs import KNOBS, ACSetup
from .sources import REPO_ROOT

EPS = 1e-6
_CACHE = {}          # (resolved path, file sha256) -> SetupFileReport (default bounds only)
_BOUNDS = {}         # default setup.ini bounds, loaded once


class SetupFileError(ValueError):
    """A setup file does not satisfy the hard rule on the 15 knobs (missing / non-numeric / left != right / outside setup.ini MIN..MAX / off the grid /
    outside the knob box / not reproduced by ACSetup.saved_values())."""


@dataclass(frozen=True)
class SetupFileReport:
    """What `read_setup_report` found. `setup` is the snapped ACSetup of the 15 knobs; `non_knob_problems` the setup.ini violations of every OTHER
    section with a VALUE (reported, not raised); `n_knob_sections` the knob sections checked (left and right counted separately)."""
    path: str
    sha256: str
    setup: ACSetup
    n_knob_sections: int
    n_other_sections: int
    non_knob_problems: tuple
    bounds_source: str

    def provenance(self):
        """JSON-ready record for run provenance: file (repo-relative if inside the repo), sha256, setup digest, counts, the non-knob problems."""
        p = Path(self.path)
        try:
            rel = str(p.relative_to(REPO_ROOT))
        except ValueError:
            rel = str(p)
        return {'path': rel, 'sha256': self.sha256, 'setup_digest': self.setup.digest(), 'n_knob_sections': self.n_knob_sections,
                'n_other_sections': self.n_other_sections, 'non_knob_problems': list(self.non_knob_problems), 'bounds_source': self.bounds_source}


def resolve_path(path):
    """`path` as an absolute Path: a relative one is taken from REPO_ROOT (not the cwd)."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _default_bounds():
    if 'bounds' not in _BOUNDS:
        from rlsetup.assetto.car_probe.setups import SetupBounds
        _BOUNDS['bounds'] = SetupBounds.load()
    return _BOUNDS['bounds']


def _saved_value(secs, sec, problems):
    """float VALUE of section `sec` or None (a problem is appended)."""
    kv = secs.get(sec)
    if kv is None or 'VALUE' not in kv:
        problems.append(f'[{sec}]: section or VALUE missing')
        return None
    try:
        v = float(kv['VALUE'])
    except ValueError:
        problems.append(f'[{sec}] VALUE={kv["VALUE"]}: not a number')
        return None
    if not math.isfinite(v):
        problems.append(f'[{sec}] VALUE={kv["VALUE"]}: not a finite number')
        return None
    return v


def read_setup_report(path, *, bounds=None):
    """Parse and check the setup file at `path` (see module doc). `bounds`: a SetupBounds (default: the F1MODELL setup.ini of this repo; only the
    default is cached). Returns a SetupFileReport; raises FileNotFoundError or SetupFileError."""
    from rlsetup.assetto.car_probe.setups import ini_dict
    p = resolve_path(path)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    key = (str(p), sha)
    if bounds is None and key in _CACHE:
        return _CACHE[key]
    bnd = _default_bounds() if bounds is None else bounds
    text = raw.decode('utf-8', errors='replace')
    secs = ini_dict(text)
    headers = re.findall(r'^\s*\[(.+?)\]\s*$', text, flags=re.M)
    knob_secs = {sec for k in KNOBS for sec in k.sections}
    problems = [f'[{s}]: section appears {headers.count(s)} times' for s in sorted(knob_secs) if headers.count(s) > 1]
    values, n_knob = {}, 0
    for k in KNOBS:
        saved = {}
        for sec in k.sections:
            v = _saved_value(secs, sec, problems)
            ib = bnd.item(sec)
            if ib is None:
                problems.append(f'[{sec}]: no such item in {bnd.source or "setup.ini"}; cannot check it')
            elif v is not None:
                problems += [f'[{sec}] VALUE={secs[sec]["VALUE"]}: {why}' for why in ib.problems(v)]
            if v is not None and ib is not None:
                saved[sec] = (v, ib.decode(v))
            n_knob += 1
        if len(saved) == len(k.sections):
            vs = [saved[s][0] for s in k.sections]
            if max(vs) - min(vs) > EPS:
                problems.append(f'{k.name}: left != right ({", ".join(f"[{s}]={saved[s][0]:g}" for s in k.sections)})')
            else:
                values[k.field] = saved[k.sections[0]][1]
    setup = None
    if not problems:
        try:
            setup = ACSetup(**values)
        except ValueError as e:
            problems.append(str(e))
    if not problems:
        if not setup.is_snapped():
            problems.append('decoded setup is not on the knob grid (setup.ini and the knob table disagree)')
        back = setup.saved_values()
        problems += [f'[{sec}]: file VALUE {float(secs[sec]["VALUE"]):g} != saved_values() {v:g} (setup.ini and the knob table disagree)'
                     for sec, v in back.items() if abs(float(secs[sec]['VALUE']) - v) > EPS]
    if problems:
        shown = '\n  '.join(problems[:15]) + (f'\n  ... and {len(problems) - 15} more' if len(problems) > 15 else '')
        raise SetupFileError(f'{p}: {len(problems)} problem(s) on the 15 knobs:\n  {shown}')
    other, n_other = [], 0
    for sec, kv in secs.items():
        if sec in knob_secs or 'VALUE' not in kv:
            continue
        n_other += 1
        ib = bnd.item(sec)
        if ib is None:
            other.append(f'[{sec}] VALUE={kv["VALUE"]}: no such item in {bnd.source or "setup.ini"}; cannot check it')
            continue
        try:
            other += [f'[{sec}] VALUE={kv["VALUE"]}: {why}' for why in ib.problems(float(kv['VALUE']))]
        except ValueError:
            other.append(f'[{sec}] VALUE={kv["VALUE"]}: not a number')
    report = SetupFileReport(path=str(p), sha256=sha, setup=setup, n_knob_sections=n_knob, n_other_sections=n_other,
                             non_knob_problems=tuple(other), bounds_source=bnd.source)
    if bounds is None:
        _CACHE[key] = report
    return report


def read_setup_ini(path, *, bounds=None):
    """The snapped ACSetup of the setup file at `path` (strict on the 15 knobs; see the module doc). Relative paths are taken from REPO_ROOT."""
    return read_setup_report(path, bounds=bounds).setup
