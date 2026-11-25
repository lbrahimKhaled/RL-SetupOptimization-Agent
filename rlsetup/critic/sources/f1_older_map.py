"""Older F1 games (F1 2020, F1 23, F1 24) -> the 15 OCD knobs, by Ibrahim's decision 8 (C3 spec section 0).

Rule: a click value c of an older game becomes the fraction of that game's own menu range,
frac = (c - c_min) / (c_max - c_min), and the F1 25/26 map (`f1_game_map.game_to_knobs`, review R1 constants)
is evaluated at the F1 25/26 click with the same fraction, c25 = c25_min + frac (c25_max - c25_min). This applies to
wings, suspension, anti-roll bars and ride heights. Camber and toe enter in degrees as published, with the F1 25 signs
(front toe-out +, rear toe-in -). Brake bias pct / 100. Diff: F1 2020 and F1 23 lock = (pct - 50) / 50 (50 % = open,
the F1 24+ meaning), F1 24+ lock = pct / 100.

Every older-game constant is ASSUMED (c3_config.GAME_MENUS, DIFF_OPEN_PCT): no game publishes physical values, and
decision 8 assumes the older menus span the same physical ranges as F1 25/26. The game one-hot g and the game levels
of the nuisance absorb level differences. F1 25 / F1 26 rows go through the map unchanged (identity rescale).
Engine braking (F1 24), brake pressure and tyre pressures have no OCD knob and are not read (decision 2).
"""
from typing import Mapping
import numpy as np
from ..c3_config import CLICK_COLUMNS, DIFF_OPEN_PCT, F1_25_MENU, GAME_MENUS
from ..config import CarConfig
from .f1_game_map import F1GameMapConfig, GAME_COLUMNS, game_to_knobs

DIFF_COLUMNS = ('differential_on_throttle_pct', 'differential_off_throttle_pct')


def to_f1_25_scale(table: Mapping[str, np.ndarray], games) -> dict:
    """{GAME_COLUMNS: values} on the F1 25/26 menu scale (decision 8). `games` (n,) canonical game labels.
    Click knobs: same fraction of the menu range; diff: (pct - open) / (100 - open) x 100 so that the F1 25 map's
    pct / 100 gives the decision-8 lock; camber, toe, brake bias unchanged."""
    games = np.asarray(games, object)
    unknown = sorted(set(games) - set(GAME_MENUS))
    if unknown:
        raise ValueError(f'no decision-8 menu for games {unknown}')
    out = {c: np.asarray(table[c], float).copy() for c in GAME_COLUMNS}
    for g in sorted(set(games)):
        m = games == g
        menu = GAME_MENUS[g]
        for col, kind in CLICK_COLUMNS.items():
            lo, hi = menu[kind]
            lo25, hi25 = F1_25_MENU[kind]
            out[col][m] = lo25 + (out[col][m] - lo) / (hi - lo) * (hi25 - lo25)
        open_pct = DIFF_OPEN_PCT[g]
        for col in DIFF_COLUMNS:
            out[col][m] = (out[col][m] - open_pct) / (100. - open_pct) * 100.
    return out


def all_games_to_knobs(table: Mapping[str, np.ndarray], games, cfg: F1GameMapConfig = F1GameMapConfig(),
                       car: CarConfig = CarConfig()) -> np.ndarray:
    """(N, 15) physical OCD knobs in KNOB_ORDER for rows of any of the five games (decision 8 + review R1)."""
    return game_to_knobs(to_f1_25_scale(table, games), cfg, car)


__all__ = ['DIFF_COLUMNS', 'all_games_to_knobs', 'to_f1_25_scale']
