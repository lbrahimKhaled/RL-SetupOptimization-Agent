"""A2 pilot (docs/specs/A2_ocd_pilot.md, binding amendments A1-A18 in docs/specs/A2_review.md): score proposed car
setups in OCD with the R5 SAC driver, fine-tuned per setup.

    config.py       protocol constants (fine-tune, evaluation episodes, paths)
    critic_link.py  read-only import of the C3 critic / knob helpers from the actor-a1 worktree
    setup_map.py    p (15 critic knobs, normalised) -> OCD Setup, feasibility gate, applied-parameter diff
    tables.py       per-setup QSS profile and corner table (R5 unit topology, speed fields rebuilt; A6)
    job.py          one scoring job (setup, seed): frozen extra, fine-tune, selection, reporting, J
    analysis.py     round-1 analysis helpers (paired differences, Spearman with bootstrap CI)
Runner: scripts/a2_pilot.py.
"""
