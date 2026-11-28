"""The setup files of the setup test: which items are varied, the file text, and where the game's setups folder is.

Items and units are the knobs of rlsetup.ac.knobs (setup.ini of F1MODELL): camber 0.1 deg, toe 0.01 mm of steering-rod shift, rod 0.1 mm,
wing deg. A file stores the spinner position of every item (`ACSetup.saved_value`: the index from MIN in STEP for SHOW_CLICKS=2 items, the value
for SHOW_CLICKS=0 items). The base of every file is a TEMPLATE, the default setup saved once by the game (all items, as the game writes them);
only the varied sections are changed, left = right. Without a template the writer falls back to our own 15-knob text (`ACSetup.saved_values()`
plus a [CAR] header), which is UNVERIFIED to load in the game (docs/handoff/AC_CAR_knobs_coder.md §7).

Hard rule (Ibrahim): every value of every file written lies inside the MIN..MAX of F1MODELL's setup.ini and on its grid. `SetupBounds` is built from
that setup.ini (not from the knob table) and `write_files` checks ALL sections of ALL files before the first file is written; one violation writes nothing.
"""
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import sys

from rlsetup.ac.knobs import ACSetup, KNOB, CAMBER_LIKELY_AC_DEFAULT_U

PREFIX = 'rlprobe_'
TEMPLATE_NAME = 'rlprobe_template'
# probe item -> (knob name, short tag)
ITEMS = {'camber_front': 'camber_front_deg', 'camber_rear': 'camber_rear_deg', 'toe_front': 'toe_front_deg', 'toe_rear': 'toe_rear_deg',
         'rod_front': 'ride_height_front_m', 'rod_rear': 'ride_height_rear_m', 'wing_front': 'front_wing_deg'}
GROUP = {'camber': ('camber_front', 'camber_rear'), 'toe': ('toe_front', 'toe_rear'), 'rod': ('rod_front', 'rod_rear'), 'wing': ('wing_front',)}
TAG = {'camber_front': 'camF', 'camber_rear': 'camR', 'toe_front': 'toeF', 'toe_rear': 'toeR', 'rod_front': 'rodF', 'rod_rear': 'rodR', 'wing_front': 'wingF'}


@dataclass(frozen=True)
class SetupPlan:
    n: int
    tag: str                      # e.g. 'camF_m10'
    varies: str                   # probe item name, None for the default
    value: float                  # item value of the varied item (item units), None for the default
    items: dict                   # probe item -> item value (every varied item of this setup, default values for the others)
    measures: tuple               # ('static',) or ('static', 'wing')

    @property
    def filename(self):
        return f'{PREFIX}{self.n:02d}_{self.tag}.ini'

    def to_dict(self):
        return {'n': self.n, 'tag': self.tag, 'varies': self.varies, 'value': self.value, 'items': self.items, 'measures': list(self.measures), 'file': self.filename}


# --- setup.ini bounds and grid (the hard rule) ---------------------------------------------------------------------------------------
LABELS = {'CAMBER_': .1}      # item prefixes whose MIN / MAX in setup.ini are in display units: the item counts in 0.1 deg (research W2c, rustyAC setup.rs)
EPS = 1e-6


class SetupBoundsError(ValueError):
    """A setup file would hold a value outside setup.ini's MIN..MAX or off its grid (or an item the check cannot judge). Nothing was written."""


def ini_dict(text):
    """{section: {key: value}} of an AC .ini text; ';' comments and '//' lines dropped, the first duplicate key wins."""
    out, cur = {}, None
    for line in text.splitlines():
        line = line.split(';')[0].strip()
        if not line or line.startswith('//'):
            continue
        m = re.match(r'^\[(.+)\]$', line)
        if m:
            cur = out.setdefault(m.group(1), {})
        elif '=' in line and cur is not None:
            k, v = line.split('=', 1)
            cur.setdefault(k.strip(), v.strip())
    return out


@dataclass(frozen=True)
class ItemBounds:
    """One setup.ini item. lo / hi / step are in ITEM units (camber: MIN / MAX already divided by the label). mode = SHOW_CLICKS: the saved VALUE is the
    index from MIN in STEP (2), the position value / STEP (1) or the item value (0)."""
    section: str
    mode: int
    lo: float
    hi: float
    step: float

    def decode(self, saved):
        """Item value of a saved VALUE."""
        if self.mode == 2:
            return self.lo + saved * self.step
        if self.mode == 1:
            return self.step * saved
        return saved

    def encode(self, value):
        """Saved VALUE of an item value (no rounding: a non-grid value stays visibly non-integer)."""
        if self.mode == 2:
            return (value - self.lo) / self.step
        if self.mode == 1:
            return value / self.step
        return value

    def problems(self, saved):
        """Reasons a saved VALUE is not allowed (empty = fine): not finite, off the grid, outside MIN..MAX."""
        out = []
        if not math.isfinite(saved):
            return ['not a finite number']
        if self.mode in (1, 2):
            if abs(saved - round(saved)) > EPS:
                out.append(f'spinner position {saved:g} is not a whole number')
        value = self.decode(saved)
        if not self.lo - EPS <= value <= self.hi + EPS:
            out.append(f'item value {value:g} outside [{self.lo:g}, {self.hi:g}]')
        if self.mode == 0:
            k = (value - self.lo) / self.step
            if abs(k - round(k)) > EPS:
                out.append(f'item value {value:g} is off the grid {self.lo:g} + n x {self.step:g}')
        elif self.mode == 1 and not self.lo - EPS <= value <= self.hi + EPS:
            pass
        return out

    def snap(self, value):
        """Nearest grid value inside [lo, hi] (ties up), in item units."""
        k = math.floor((value - self.lo) / self.step + .5)
        top = math.floor((self.hi - self.lo) / self.step + EPS)
        return self.lo + min(max(k, 0), top) * self.step


class SetupBounds:
    """MIN / MAX / STEP / SHOW_CLICKS of every item of a setup.ini; `check_text` judges a whole setup file."""

    def __init__(self, items, source=''):
        self.items, self.source = dict(items), source

    @classmethod
    def from_text(cls, text, source=''):
        d = ini_dict(text)
        default_mode = int(float(d.get('DISPLAY_METHOD', {}).get('SHOW_CLICKS', 0)))
        items = {}
        for sec, kv in d.items():
            if not {'MIN', 'MAX', 'STEP'} <= set(kv):
                continue
            label = next((l for pre, l in LABELS.items() if sec.startswith(pre)), 1.)
            lo, hi = round(float(kv['MIN']) / label, 6), round(float(kv['MAX']) / label, 6)
            items[sec] = ItemBounds(sec, int(float(kv.get('SHOW_CLICKS', default_mode))), lo, hi, float(kv['STEP']))
        return cls(items, source)

    @classmethod
    def load(cls, path=None):
        """From `path`, else the F1MODELL setup.ini of this repo (rlsetup.ac.sources.f1modell_dir: RLSETUP_F1MODELL, data/F1MODELL)."""
        if path is None:
            from rlsetup.ac import sources
            path = sources.f1modell_dir() / 'setup.ini'
        path = Path(path)
        return cls.from_text(path.read_text(errors='replace'), str(path))

    def item(self, section):
        return self.items.get(section)

    def check_text(self, text, name='file'):
        """(problems, n_checked): every section with a VALUE line is checked against its item; a section setup.ini does not know is a problem (it cannot
        be judged, and the rule covers all values). problems = ['<name> [SECTION] VALUE=x: reason', ...]."""
        problems, n = [], 0
        for sec, kv in parse_sections(text):
            vals = [v for k, v in kv if k == 'VALUE']
            if not vals:
                continue
            ib = self.items.get(sec)
            if ib is None:
                problems.append(f'{name} [{sec}] VALUE={vals[0]}: no such item in setup.ini ({self.source or "bounds"}); cannot check it')
                continue
            n += 1
            try:
                saved = float(vals[0])
            except ValueError:
                problems.append(f'{name} [{sec}] VALUE={vals[0]}: not a number')
                continue
            problems += [f'{name} [{sec}] VALUE={vals[0]}: {why}' for why in ib.problems(saved)]
        return problems, n


def assert_inside_bounds(files, bounds):
    """files: {name: text}. Raises SetupBoundsError listing every violation (nothing is written by the caller before this passes). Returns the number of
    sections checked."""
    problems, n = [], 0
    for name, text in files.items():
        p, k = bounds.check_text(text, name)
        problems += p
        n += k
    if problems:
        shown = '\n  '.join(problems[:12]) + (f'\n  ... and {len(problems) - 12} more' if len(problems) > 12 else '')
        raise SetupBoundsError(f'{len(problems)} setup value(s) outside setup.ini MIN..MAX or off its grid; no file written:\n  {shown}')
    return n


# --- documents / setups folders ------------------------------------------------------------------------------------------------------
def documents_dir(environ=None, platform=None):
    """The user's Documents folder. AUB machines redirect it to a network share, so Windows asks the shell (CSIDL_PERSONAL) instead of
    guessing %USERPROFILE%\\Documents (check_ac.py does the same); elsewhere ~/Documents."""
    platform = sys.platform if platform is None else platform
    if platform == 'win32':
        import ctypes
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0:
            return Path(buf.value)
    return Path.home() / 'Documents'


def ac_docs_dir(environ=None, platform=None):
    """Documents\\Assetto Corsa (AC_DOCS overrides)."""
    environ = os.environ if environ is None else environ
    if environ.get('AC_DOCS'):
        return Path(environ['AC_DOCS'])
    return documents_dir(environ, platform) / 'Assetto Corsa'


def setup_dirs(car, track, layout, docs, *, generic=True):
    """[(dir, exists)] where the files go: the folder of the loaded track (an existing `<track>-<layout>` or `<track>` folder, else `<track>-<layout>` for a
    track with a layout, `<track>` otherwise), and `generic` (listed for every track) unless generic=False. The names are the folder names the game
    uses as far as known; the files are written to both so one of them shows in the load list."""
    base = Path(docs) / 'setups' / car
    cands = ([f'{track}-{layout}'] if layout else []) + [track]
    chosen = next((c for c in cands if (base / c).is_dir()), cands[0])
    dirs = [base / chosen] + ([base / 'generic'] if generic else [])
    return [(d, d.is_dir()) for d in dirs]


# --- template parsing --------------------------------------------------------------------------------------------------------------
def parse_sections(text):
    """Ordered [(section, [(key, value)])] of an ini text (no comments handling beyond ';' lines; the game's files have none)."""
    out, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r'^\[(.+)\]$', s)
        if m:
            cur = (m.group(1), [])
            out.append(cur)
        elif cur is not None and '=' in s and not s.startswith(';'):
            k, v = s.split('=', 1)
            cur[1].append((k.strip(), v.strip()))
    return out


def item_from_saved(knob, saved):
    """Item value (setup.ini units) of a saved VALUE: SHOW_CLICKS=2 stores the index from MIN in STEP, SHOW_CLICKS=0 the value."""
    saved = float(saved)
    return knob.ac_min + saved * knob.step if knob.show_clicks == 2 else saved


def template_defaults(text):
    """{probe item: item value} read from a template text (the game-written default setup); left sections are used, a left/right difference is returned in
    the second value as a list of strings."""
    secs = {name: dict(kv) for name, kv in parse_sections(text)}
    out, notes = {}, []
    for item, knob_name in ITEMS.items():
        knob = KNOB[knob_name]
        names = knob.sections
        vals = [item_from_saved(knob, secs[n]['VALUE']) for n in names if n in secs and 'VALUE' in secs[n]]
        if not vals:
            notes.append(f'{item}: section {names[0]} missing in the template')
            continue
        out[item] = vals[0]
        if len(set(vals)) > 1:
            notes.append(f'{item}: left / right differ in the template {vals}; the left value is the base')
    return out, notes


def fallback_defaults():
    """Item defaults without a template: the knob defaults, with the likely AC camber (-29 / -19 units, research W2c) instead of the replica's 0."""
    base = {item: KNOB[k].default for item, k in ITEMS.items()}
    base['camber_front'], base['camber_rear'] = CAMBER_LIKELY_AC_DEFAULT_U
    return base


# --- the plan --------------------------------------------------------------------------------------------------------------------
def _clip(knob, v):
    return min(max(v, knob.ac_min), knob.ac_max)


def _fmt(v):
    s = f'{v:g}'.replace('-', 'm').replace('.', 'p')
    return s


def plan_setups(base, cfg, groups=('camber', 'toe', 'rod', 'wing'), bounds=None):
    """The ordered list of SetupPlan: the default first, then each requested item varied alone. A varied value is snapped to the grid of its setup.ini item
    and clipped to MIN..MAX (`bounds` = SetupBounds, loaded from the repo's F1MODELL setup.ini if None); a variation that lands on the default or on an
    earlier variation of the same item is dropped. The base values are NOT touched: a base off the grid is caught by `write_files`."""
    bounds = SetupBounds.load() if bounds is None else bounds
    unknown = set(groups) - set(GROUP)
    if unknown:
        raise ValueError(f'unknown setup item group(s) {sorted(unknown)}; choose from {sorted(GROUP)}')
    plans = [SetupPlan(1, 'default', None, None, dict(base), ('static', 'wing'))]
    values = {'camber_front': [base['camber_front'] + d for d in cfg.camber_deltas], 'camber_rear': [base['camber_rear'] + d for d in cfg.camber_deltas],
              'toe_front': list(cfg.toe_front_values), 'toe_rear': list(cfg.toe_rear_values),
              'rod_front': [base['rod_front'] + d for d in cfg.rod_front_deltas], 'rod_rear': [base['rod_rear'] + d for d in cfg.rod_rear_deltas],
              'wing_front': list(cfg.wing_front_values)}
    for group in ('camber', 'toe', 'rod', 'wing'):
        if group not in groups:
            continue
        for item in GROUP[group]:
            ib = bounds.item(KNOB[ITEMS[item]].sections[0])
            seen = [base[item]]
            for raw in values[item]:
                v = float(ib.snap(raw))
                if any(abs(v - s) < 1e-9 for s in seen):
                    continue
                seen.append(v)
                items = dict(base)
                items[item] = v
                plans.append(SetupPlan(len(plans) + 1, f'{TAG[item]}_{_fmt(v)}', item, v, items, ('static', 'wing') if item == 'wing_front' else ('static',)))
    return plans


# --- file text ------------------------------------------------------------------------------------------------------------------
def saved_for(item, value, bounds=None):
    """{section: VALUE} of one probe item at item value `value` (left = right). Strict: a value outside MIN..MAX or off the grid raises SetupBoundsError
    (it is never rounded onto the grid here: `ACSetup.saved_value` would hide the violation for the index items)."""
    bounds = SetupBounds.load() if bounds is None else bounds
    out = {}
    for sec in KNOB[ITEMS[item]].sections:
        ib = bounds.item(sec)
        if ib is None:
            raise SetupBoundsError(f'{item}: [{sec}] is not an item of setup.ini ({bounds.source})')
        saved = ib.encode(float(value))
        why = ib.problems(saved)
        if why:
            raise SetupBoundsError(f'{item}={value:g} -> [{sec}] VALUE={saved:g}: ' + '; '.join(why))
        out[sec] = int(round(saved)) if abs(saved - round(saved)) < EPS else saved
    return out


def render(plan, car, template_text=None, bounds=None):
    """The text of the setup file of `plan`: the template with the varied sections replaced (all four wheels' sections of the varied items; the rest is
    the game's own text), or, without a template, our 15-knob text under a [CAR] header with the base values of the plan. Returns (text, mode)."""
    bounds = SetupBounds.load() if bounds is None else bounds
    changes = {}
    for item, value in plan.items.items():
        changes.update(saved_for(item, value, bounds))
    if template_text is None:
        setup = ACSetup(**{KNOB[ITEMS[i]].field: _inside_box(KNOB[ITEMS[i]], v) for i, v in plan.items.items()})
        saved = setup.saved_values()
        for sec, v in changes.items():                       # the plan's values win where the knob box was narrower than setup.ini
            saved[sec] = v
        body = ''.join(f'[{sec}]\nVALUE={v}\n\n' for sec, v in saved.items())
        return f'[CAR]\nMODEL={car}\n\n{body}', 'partial (our 15 knobs, unverified to load)'
    nl = '\r\n' if '\r\n' in template_text else '\n'
    lines, cur, done = [], None, set()
    for line in template_text.splitlines():
        m = re.match(r'^\s*\[(.+)\]\s*$', line)
        if m:
            cur = m.group(1)
        elif cur in changes and re.match(r'^\s*VALUE\s*=', line):
            line = f'VALUE={changes[cur]}'
            done.add(cur)
        lines.append(line)
    text = nl.join(lines) + nl
    for sec in changes:
        if sec not in done:
            text += f'{nl}[{sec}]{nl}VALUE={changes[sec]}{nl}'
    return text, 'template'


def _inside_box(knob, v):
    """The ACSetup constructor refuses values outside the (narrowed) knob box; the plan's real values are written over the box ones."""
    return min(max(v, knob.low), knob.high)


def render_all(plans, car, template_text=None, bounds=None):
    """{filename: text} of every plan (no file is touched)."""
    return {plan.filename: render(plan, car, template_text, bounds)[0] for plan in plans}


def check_all(plans, car, template_text=None, bounds=None):
    """The hard rule on the files the plans would produce: returns the number of sections checked or raises SetupBoundsError. Pure (writes nothing)."""
    bounds = SetupBounds.load() if bounds is None else bounds
    return assert_inside_bounds(render_all(plans, car, template_text, bounds), bounds)


def write_files(plans, car, dirs, template_text=None, bounds=None):
    """Write every plan's file into every directory (created if missing). ALL files are rendered and checked against setup.ini first (SetupBoundsError,
    nothing written, if any value is outside MIN..MAX or off the grid). Only `rlprobe_*` names are ever replaced. Returns [{'file', 'dir', 'mode'}]."""
    bounds = SetupBounds.load() if bounds is None else bounds
    texts = {plan.filename: render(plan, car, template_text, bounds) for plan in plans}
    assert_inside_bounds({name: t for name, (t, _) in texts.items()}, bounds)
    written = []
    for plan in plans:
        text, mode = texts[plan.filename]
        for d, _ in dirs:
            d = Path(d)
            d.mkdir(parents=True, exist_ok=True)
            path = d / plan.filename
            if path.exists() and not path.name.startswith(PREFIX):
                raise FileExistsError(path)
            tmp = path.with_name(path.name + '.tmp')
            tmp.write_text(text, encoding='utf-8', newline='')
            os.replace(tmp, path)
            written.append({'file': plan.filename, 'dir': str(d), 'mode': mode})
    return written
