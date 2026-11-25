"""Constants of stage C3 (setup critic trials on all F1 game data). Every number cites its spec item.

Binding: docs/specs/C3_review.md (C3-R1..R17, [ARCH] 1-6) > docs/specs/C3_critic_trials.md (sections 0 and 0b are
Ibrahim's decisions and win over both) > the C2 specs. Everything here that is not measured is labelled: ASSUMED
(Ibrahim's decision 8: the older-game map constants), PLACEHOLDER (no measurement or decision behind it).

Hard rule (section 0.2): the 15 knobs of `config.KNOB_ORDER`, normalised with `knobs.normalise`, are inputs to every
model of every trial. Nothing in this file selects, merges or masks a knob.
"""
from dataclasses import dataclass, field

GAMES = ('F1 2020', 'F1 23', 'F1 24', 'F1 25', 'F1 26')     # canonical labels (`f1laps.game_label`)
OLDER_GAMES = ('F1 2020', 'F1 23', 'F1 24')

# ---------------------------------------------------------------------------------------------------
# decision 8: older-game click -> fraction of that game's own menu range -> the F1 25/26 physical span
# ---------------------------------------------------------------------------------------------------
# Menu ranges per game (docs/research/f1_2020_23_24_setup_units.md section 4; F1 25/26: C2_style_critic S0).
# Every older-game range is ASSUMED to span the same physical range as the F1 25/26 menu (decision 8); a per-game
# flag (the game one-hot g and the game levels of the nuisance) absorbs level differences.
F1_25_MENU = {'wing': (0., 50.), 'suspension': (1., 41.), 'arb': (1., 21.), 'ride_height_front': (15., 35.),
              'ride_height_rear': (40., 60.)}
GAME_MENUS = {
    'F1 2020': {'wing': (1., 11.), 'suspension': (1., 11.), 'arb': (1., 11.), 'ride_height_front': (1., 11.),
                'ride_height_rear': (1., 11.)},                      # ASSUMED (decision 8), research section 4
    'F1 23': {'wing': (0., 50.), 'suspension': (1., 41.), 'arb': (1., 21.), 'ride_height_front': (30., 50.),
              'ride_height_rear': (30., 50.)},                       # ASSUMED (decision 8)
    'F1 24': {'wing': (0., 50.), 'suspension': (1., 41.), 'arb': (1., 21.), 'ride_height_front': (10., 40.),
              'ride_height_rear': (40., 100.)},                      # ASSUMED (decision 8)
    'F1 25': F1_25_MENU, 'F1 26': F1_25_MENU,
}
# game column -> menu kind of the click knobs (camber, toe, diff, brake bias are not clicks)
CLICK_COLUMNS = {'front_wing': 'wing', 'rear_wing': 'wing', 'front_suspension': 'suspension',
                 'rear_suspension': 'suspension', 'front_anti_roll_bar': 'arb', 'rear_anti_roll_bar': 'arb',
                 'front_ride_height': 'ride_height_front', 'rear_ride_height': 'ride_height_rear'}
# Diff (decision 8): F1 2020 and F1 23 lock = (pct - 50) / 50 (50 % = open, the F1 24+ meaning; ASSUMED, from the
# F1 24 developer statement "50 % lock in F1 23 was effectively like 0 % lock in F1 24", search extract only);
# F1 24+ lock = pct / 100 (C2 R1).
DIFF_OPEN_PCT = {'F1 2020': 50., 'F1 23': 50., 'F1 24': 0., 'F1 25': 0., 'F1 26': 0.}
# Suspension: every game's slider maps to OCD ride frequency (decision 8, ASSUMED). F1 24+ "suspension" is a heave
# spring, earlier games a combined spring (research section 2); left to the game flag. Camber and toe: degrees as
# published, F1 25 signs (front toe-out +, rear toe-in -); the F1 2020 labels are unconfirmed (ASSUMED).

# ---------------------------------------------------------------------------------------------------
# C3-R5: track key = (game, layout)
# ---------------------------------------------------------------------------------------------------
# (game, game track name) -> layout key for the layouts that differ from F1 23-26
# (docs/research/f1_game_track_layouts.md section 7.1). Every other (game, track) keeps the track name as its key
# when its median lap distance is within `layout_length_rel` of the F1 25/26 median (checked at build).
LAYOUT_OVERRIDES = {('F1 2020', 'abudhabi'): 'abudhabi_pre2021', ('F1 2020', 'australia'): 'australia_pre2022',
                    ('F1 2020', 'singapore'): 'singapore_pre2023', ('F1 2020', 'spain'): 'spain_pre2023'}
# Geometry candidates of the layouts that are not in C2's TRACK_GEOMETRY, in gate order (C3-R5.2: the TUM file first
# where TUM has the old layout, then the sourced file). ('tum', stem) = vendored TUM racetrack-database file;
# ('extra', stem) = data/tracks_extra/<stem>.csv converted by scripts/fetch_track_geometry_c3.py.
LAYOUT_CANDIDATES = {
    'spain_pre2023': (('tum', 'Catalunya'), ('extra', 'Catalunya_pre2023')),
    'abudhabi_pre2021': (('tum', 'YasMarina'), ('extra', 'YasMarina_pre2021')),
    'australia_pre2022': (('tum', 'Melbourne'), ('extra', 'Melbourne_pre2022')),
    'singapore_pre2023': (('extra', 'Singapore_pre2023'),),
    'france': (('extra', 'PaulRicard'),),
    'russia': (('tum', 'Sochi'), ('extra', 'Sochi_bacinger')),
    'vietnam': (),                  # no curated centre line (research section 3): NaN geometry, nothing dropped (0b)
}
# Pinned sources of the extra stems above (research sections 2.1 and 3). bacinger/f1-circuits, MIT licence.
BACINGER_PINNED = {
    'Catalunya_pre2023': ('es-1991', '0d958c40116b25742be76a7573b44e0940a6dfc7', 4655.),
    'YasMarina_pre2021': ('ae-2009', 'c2e66128e634fa6c96fafb135e025d240b9d0ebf', 5554.),
    'Melbourne_pre2022': ('au-1953', '1d45fce1881aa7cc16b15045517e5ee7c03a0f65', 5303.),
    'Singapore_pre2023': ('sg-2008', '086f5fb7e241ef7a1c75eb8e5dff94a4b5014142', 5063.),
    'PaulRicard': ('fr-1969', '8094e957b8d6aa8b9f4510c93968556cccd30e02', 5842.),
    'Sochi_bacinger': ('ru-2014', '8094e957b8d6aa8b9f4510c93968556cccd30e02', 5848.),
}   # stem -> (bacinger id, commit, official length [m] of the layout, report only: the `length` property is not used)
TUM_PINNED_COMMIT = 'e59595d1f3573b30d1ded6a08984935b957688e0'      # research 2.2; checked against the vendored clone

# Gate groups (C3-R5.2 "the gate runs per (game, layout)"): F1 25 and F1 26 stay one group, as in C2 (F1 26 is F1 25
# with the 2026 season pack, research 1.2), so the C2 style numbers of F1 25/26 laps are unchanged (deviation D3).
GATE_GROUPS = {'F1 2020': 'F1 2020', 'F1 23': 'F1 23', 'F1 24': 'F1 24', 'F1 25': 'F1 25/26', 'F1 26': 'F1 25/26'}

# Barcelona (0b.2): the target is the OCD Catalunya file = the F1 2020 Spain layout; results are also reported on
# all Spain rows. Both labelled.
BARCELONA_TARGET = 'spain_pre2023'
SPAIN_ALL = ('spain', 'spain_pre2023')


@dataclass(frozen=True)
class C3DataConfig:
    """The C3 data build (one build = round E; round T is its subset, C3-R2)."""
    games: tuple = GAMES
    # C3-R3 / 0b.1: option (a) = 'drop' (in-box rows only). The C2 <= 5 % stop rule stays for F1 23-26 and is waived
    # for F1 2020 only; drop counts per game and knob are reported.
    older_game_box: str = 'drop'                # 'drop' | 'keep_outside' | 'exclude_game' (only 'drop' is binding)
    box_stop_rule_waived: tuple = ('F1 2020',)
    layout_length_rel: float = .005             # C3-R5.1: a shared key needs the lap distance within 0.5 %
    small_group_rows: int = 10                  # C3-R2.5: fewer rows -> no robust-z drop, hard cut only, flagged
    # C3-R12: F1 24 patch era, 2 levels (before 8 Jul 2024 / after); days since 1970-01-01
    patch_era_game: str = 'F1 24'
    patch_era_cut_day: int = 19912              # 2024-07-08
    dedup_url: bool = True                      # C3-R2.4
    team_setups_file: str = '~/Downloads/f1_2020_all_team_setups.csv'
    clean_file: str = '~/Downloads/f1laps_f12020_all_teams_clean.csv'     # no user column: dedup cross-check only (R12)
    telemetry_root: str = '~/Downloads/f1_setups_with_actual_telemetry'


@dataclass(frozen=True)
class LapQCConfig:
    """C3-R4 telemetry QC and C3-R6 steering rescale."""
    max_time_closure_rel: float = .01           # R4.1 (= C2 R3)
    max_channel_end_rel: float = .02            # R4.1: last sample distance of each used channel vs the time map
    prefix_min_cover: float = .90               # R4.2: a non-monotone lap keeps segment targets on its prefix
    max_time_gap_m: float = 50.                 # R4.2: segments overlapping a time-map gap > 50 m are masked
    steer_saturation: float = .99               # R6: F1 2020 laps with max |steer| >= 0.99 -> S_corner_peak_angle NaN
    steer_censor_games: tuple = ('F1 2020',)
    steer_reference_games: tuple = ('F1 25', 'F1 26')   # R6: k_game = median mean|steer| of these / that of the game
    game_style_share_flag: float = .05          # R6: flag a style number whose game share of variance exceeds this


@dataclass(frozen=True)
class SegmentConfig:
    """C3-R8 segment table (spec 1.5): equal normalised lap distance."""
    n_segments: int = 50
    sensitivity: tuple = (40, 100)              # reported once on the winning setting only
    min_samples: int = 2                        # a response with fewer samples in a segment is masked
    response_targets: tuple = ('speed_mean', 'speed_min', 'speed_max', 'throttle_mean', 'brake_mean', 'steer_abs_mean')
    context_features: tuple = ('pos_sin', 'pos_cos', 'kappa_abs_mean', 'kappa_abs_max', 'kappa_signed_mean',
                               'dist_next_corner_m', 'dist_prev_corner_m')


@dataclass(frozen=True)
class C3Config:
    data: C3DataConfig = field(default_factory=C3DataConfig)
    qc: LapQCConfig = field(default_factory=LapQCConfig)
    segments: SegmentConfig = field(default_factory=SegmentConfig)


# ---------------------------------------------------------------------------------------------------
# trials (spec section 3, C3-R13, 0c) and the pre-registered bars (written to bars.json before training)
# ---------------------------------------------------------------------------------------------------
# T0 = the C2 delivered configuration (C3-R13) with TD3 twins (0c.2 / C3-T1: the default twins of every trial; the
# C2 bootstrap twins are run once as the comparison, C3-T1.5). T1 / T2 specs at the selected size are added after the
# capacity sweep (C3-R7) and passed to scripts/critic_c3.py; T3 is the segment critic (scripts/critic_c3_t3.py).
C3_TRIALS = {
    'T0': {'c3': {'arch': 'group_c2', 'hidden': 16, 'grouped': True}, 'c2': {'arch': 'full_c2', 'hidden': 32}},
}
# T1 capacity grid (C3-R7) and the TD3 reference points (0c.3, C3-T3: fixed points outside the line, round E, wd 0)
SWEEP_WIDTHS = (16, 32, 64, 128, 256)
SWEEP_DEPTHS = (1, 2, 3)
SWEEP_WD = (0., 1e-5, 1e-4, 1e-3)
TD3_POINTS = {
    'td3_paper_relu': {'arch': 'fused', 'widths': (400, 300), 'act': 'relu', 'layernorm': False, 'reinject': True,
                       'init': 'torch', 'grouped': False, 'wd_grid': (0.,)},
    'td3_paper_silu_ln': {'arch': 'fused', 'widths': (400, 300), 'act': 'silu', 'layernorm': True, 'reinject': True,
                          'init': 'torch', 'grouped': False, 'wd_grid': (0.,)},
    'td3_code_relu': {'arch': 'fused', 'widths': (256, 256), 'act': 'relu', 'layernorm': False, 'init': 'torch',
                      'grouped': False, 'wd_grid': (0.,)},
    'td3_code_silu_ln': {'arch': 'fused', 'widths': (256, 256), 'act': 'silu', 'layernorm': True, 'init': 'torch',
                         'grouped': False, 'wd_grid': (0.,)},
}
TD3_TEST = {                            # C3-R9 + C3-T6 (fixed before any run)
    'n_splits': 5,                      # person halves A / B, roles swapped -> 10 runs
    'n_contexts': 500,                  # B rows with style; g = own game; start p = own setup
    'step': .05,                        # normalised gradient step in normalised p
    'max_steps': 200, 't_grid': (0, 5, 10, 25, 50, 100, 200),
    'budget_quantile': .95, 'budget_min_unique': 20,      # D* per (game, layout); pooled within game below 20
    'gbt': {'max_iter': 300, 'learning_rate': .05, 'max_leaf_nodes': 15, 'min_samples_leaf': 40,
            'l2_regularization': 1., 'val_person_frac': .10, 'iter_step': 10},
    'knn_k': 32,                        # within game, on [p, z^], uniform weights
    'ensemble_n': 5,                    # T0 critic-3 referee ensemble (reported, gradient cosine; not in the primary)
    'referee_qualify_ci_low_gt': .5,    # referee pair accuracy on held-out A pairs
    'older_games': ('F1 2020', 'F1 23', 'F1 24'),
    'ensemble_members': 5, 'ensemble_k': (0., .5, 1., 2.),   # R9.9 add-on (report only): person-bootstrap members
}
QUERY_GAME = 'uniform'                  # g at an OCD/AC query (0b.3 config; spec 0d.1: uniform over the round's games)
ACTIVATION_TIE_DEFAULT = 'relu'         # C3-T4.5 tie at equal size; Ibrahim's decision (spec 0d): ReLU (was 'silu_ln' during the runs)

BARS_C3 = {
    'placebo': {'rule': 'C3-R17: F_person r0, p permuted within (game, layout) in training, real test p. Round E: '
                        'pair-accuracy CI includes 0.5; both rounds: R2-gain CI includes 0 or lies below. Missed -> stop '
                        'and report an implementation fault; never tuned.'},
    'line': {'rule': 'C3-R7.3: primary held-out R2 gain (F_person r0, selection set); co-condition round E pair '
                     'accuracy; selected = smallest parameter count (LayerNorm affine excluded, C3-T4.4) within one '
                     'paired person-cluster bootstrap SE of the best on both conditions.'},
    'selection': {'rule': 'C3-R10 with C3-T6: every candidate critic 1 through the B23 ladder; eligible iff F_person '
                          'pair accuracy at e = 0 on round E pairs r1-r2 is non-inferior to T0 (paired CI low > -0.02); '
                          'winner = best primary TD3 metric (referee gain of the Q1 ascent at freeze) among eligible '
                          'candidates passing the floor (beats random direction and placebo, paired CI low > 0); ties '
                          '(CI of the difference includes 0) -> smaller parameter count, then T0 > T1 > T2 > T3; '
                          'activation tie at equal size -> ' + ACTIVATION_TIE_DEFAULT + ' (C3-T4.5).',
                  'noninferiority_margin': -.02},
    'critic2': {'rule': 'C3-R10: critic 2 = T3 iff its lap MAE on round-T held-out telemetry rows beats T0 critic 2 and '
                        'nuisance-only with CI excluding 0 on F_person and F_cell; else T0 critic 2.'},
    't3_aux': {'rule': 'C3-R8.7: delivered T3 aux-on equal weights; switch to aux-off iff aux-off beats it on F_person r0 '
                       'lap MAE with paired CI excluding 0; Du cosine variant only if aux-on - aux-off point estimate is '
                       'worse, adopted only with CI excluding 0 against both.'},
    'smoothing': {'rule': 'C3-T5.3: on the R10 winner; adopt "on" iff the Q1-ascent primary metric improves with paired '
                          'CI low > 0 and the "on" model stays eligible; else "off".', 'sigma': .2, 'clip': .5},
}


__all__ = ['ACTIVATION_TIE_DEFAULT', 'QUERY_GAME', 'BARS_C3', 'C3_TRIALS', 'SWEEP_DEPTHS', 'SWEEP_WD', 'SWEEP_WIDTHS', 'TD3_POINTS', 'TD3_TEST',
           'BACINGER_PINNED', 'BARCELONA_TARGET', 'C3Config', 'C3DataConfig', 'CLICK_COLUMNS', 'DIFF_OPEN_PCT',
           'F1_25_MENU', 'GAMES', 'GAME_MENUS', 'GATE_GROUPS', 'LAYOUT_CANDIDATES', 'LAYOUT_OVERRIDES', 'LapQCConfig',
           'OLDER_GAMES', 'SPAIN_ALL', 'SegmentConfig', 'TUM_PINNED_COMMIT']
