"""C4 constants: the pre-registered decision rule (review A9, frozen into every C4 training run before any job runs),
the builds and the C3 runs that stand for the OLD build."""

BUILDS = ('OLD', 'CLEAN_TT', 'CLEAN_ALL')                  # compared builds (spec 3)
CHECK_BUILDS = ('CLEAN_TT_BESTN', 'CLEAN_TT_SEED2')        # A2 sensitivity, A4 selection-noise check (T0 only)
TIE_BUILD = 'CLEAN_TT'                                     # Ibrahim, 23 Nov: a CLEAN_TT vs CLEAN_ALL tie keeps CLEAN_TT
OLD_RUNS = {'T0': 'runs/critic_c3/T0_20261122_142026Z', 'T2': 'runs/critic_c3/T2_20261122_180535Z'}   # C3, unchanged
C3_SWEEP = 'runs/critic_c3/sweep_20261122_142612Z'         # T2's round-E size (C3 sweep line)
N_BOOT = 2000

DECISION_RULE = {
    'source': 'docs/specs/C4_review.md A9 (binding), Ibrahim 23 Nov (tie -> CLEAN_TT)',
    'test': 'A8 common test: all CLEAN_TT rows, each scored by the F_person fold that holds its person out; outcomes '
            'averaged over the 3 F_person salts per pair; pairs = same (game, driver, layout, session TT), different '
            'setup, different label; person-cluster bootstrap, 2,000 draws. Predictions converted to lap seconds with '
            "the model's own build median, then to the CLEAN_TT gap. Also the OLD-defined TT test (held-out persons' "
            'OLD TT rows, OLD pairs).',
    'steps': [
        '1. Primary contrasts per model (T0, T2): CLEAN_TT - OLD and CLEAN_ALL - OLD, paired pair accuracy on the A8 '
        'test. Secondary: CLEAN_TT - CLEAN_ALL.',
        '2. "Cleaning improves the critic" only if CI low > 0 on the A8 test and the point estimate > 0 on the '
        'OLD-defined test; "no measurable change" if the CI includes 0; "worse" if CI high < 0.',
        '3. Adoption: a clean build replaces OLD unless it is worse (CI high < 0). CLEAN_TT vs CLEAN_ALL: the higher '
        'point estimate if the CI of the difference excludes 0; a tie keeps CLEAN_TT (Ibrahim).',
        '4. Model within the chosen build: C3 rules (placebo bar, TD3 floor, then smaller, then T0 > T2).',
        '5. CIs, never point estimates alone. TD3-test gains are used only as within-build floor checks (A10).',
        '6. Reported, not gated: pair accuracy on pairs with |delta label| >= sigma_TT and their count.'],
    'tie_build': TIE_BUILD,
    'not_used_for_selection': ['CLEAN_TT_BESTN (A2)', 'CLEAN_TT_SEED2 (A4)', 'TD3-test gain levels across builds (A10)',
                               'guard-off placebo (A11, diagnostic)'],
}

__all__ = ['BUILDS', 'C3_SWEEP', 'CHECK_BUILDS', 'DECISION_RULE', 'N_BOOT', 'OLD_RUNS', 'TIE_BUILD']
