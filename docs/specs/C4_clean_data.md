# C4 — cleaned critic data and retrained critics

Status: APPROVED WITH AMENDMENTS — binding amendments A1–A13 in `docs/specs/C4_review.md` override this text (notably K2 → median lap, not best). Ibrahim's decisions of 23 Nov 2026 (below) + lead's rules. Scope: clean the C3 build, retrain the C3 winner
design (T0) and the bigger-heads design (T2, the one that passes the placebo bar) on the cleaned data, and show
with numbers why the cleaned data is better. The A1 actor waits for the retrained critic.

## 0. Why (audit of the C3 build, 21,867 rows)
- Lap-to-lap noise swamps the setup effect: same driver, track, session type and setup still spread by 1.16 %
  (Time Trial 0.71 %, Qualifying 1.22 %, Race 1.30 %); different setups of that driver spread by 1.22 %.
- Repeats: 10,122 rows repeat a (driver, game, layout, setup); 1,270 repeat (driver, game, layout, session, setup).
- Presets/copied setups: 4,917 rows (22 %) use a setup shared by ≥ 20 drivers in the game; median gap +0.44 %
  (slower). One preset has 497 rows; a typical own setup has 1–3 rows per track.
- Not a problem: 1,752 rows with identical lap times are chance millisecond collisions between different drivers.
- Assists: F1 26 5,558 rows with TC/ABS on; kept (Ibrahim).

## 1. Ibrahim's decisions (23 Nov 2026)
1. Sessions: build both — **CLEAN_TT** (Time Trial only) and **CLEAN_ALL** (all sessions, each row weighted by
   1/σ²_session) — train both, compare, keep the better on held-out drivers.
2. Assists: keep as now.
3. Presets (setups shared by ≥ 20 drivers): "remove some of them, not all".
4. "Within-driver only" setup learning: explained to Ibrahim, not adopted unless he asks.

## 2. Cleaning rules (applied in this order, each logged with counts per game)
- K1 exact duplicates: same (driver, game, layout, session, setup, lap time) → keep one.
- K2 repeated laps: same (driver, game, layout, session, setup) → keep the best (fastest) lap. Reason: the other
  laps carry mistakes/traffic; the setup's capability is the best lap.
- K3 presets: a setup is a preset if ≥ 20 distinct drivers of the same game used it. Keep every preset row whose
  driver also ran a non-preset setup on the same (game, layout) (a within-driver comparison, 746 rows). Of the
  other preset rows, keep at most 5 per (game, layout, preset), chosen by a fixed seed (≈ 914 rows). 5 ≈ the
  upper tail of how often a non-preset setup appears per track (99th percentile 13.7, 90th 3).
- K4 session build: CLEAN_TT keeps Time Trial rows; CLEAN_ALL keeps all sessions with weights
  w = (σ_TT/σ_session)² from the audit (TT 1, Quali 0.34, Race 0.30); weights enter the training loss
  (and the nuisance ridge) as sample weights; evaluation metrics stay unweighted.
- Everything the C3 build already applies stays (dry, OCD box drop, ≥ 0.92 × pole, robust z ≤ 3.5 per (game,
  layout, session) — recomputed after K1–K3).
- Labels (% gap to the (game, layout, session) median) are recomputed on the cleaned rows.

## 3. Training and comparison
- Models: T0 (C2 design, C3 winner) and T2 (heads at the C3 sweep's selected size for round E) — critic 1 and
  critic 3, exactly as in C3 (same code paths, same bars).
- Builds: OLD (C3 build, unchanged), CLEAN_TT, CLEAN_ALL.
- One person → fold map shared by all three builds (hash of the person key), so held-out persons are the same.
- Common test set for the comparison: held-out persons' rows of CLEAN_TT (Time Trial, cleaned). Every model is
  scored there: pair accuracy (same-session setup pairs), R² gain over its nuisance, MAE. Also each build's own
  C3 metric set.
- Placebo bar (C3-R17) on every build × model.
- TD3 test (C3 section 5, same referees protocol, referees trained on each build's B half) for the best two
  models.
- Selection: the critic with the best common-test pair accuracy that passes the placebo bar and the TD3-test
  floor; ties → C3 tie rules (smaller, then T0 > T2). That critic becomes TD3's Q and the A1 actor's critic.

## 4. "Why the data is clean" — evidence in the results
- Rule-by-rule log: rows removed per rule and game, with examples.
- Before/after: duplicates = 0, repeats = 0, preset share, max rows per setup per track, label SD, per-session
  noise, rows and same-session pairs per game.
- Model evidence on the common test set (OLD vs CLEAN_TT vs CLEAN_ALL), placebo pass/fail, TD3-test gain vs
  claim gap.

## 5. Ibrahim decision after review (23 Nov 2026)
- Tie between CLEAN_TT and CLEAN_ALL on the pre-registered rule (A9): CLEAN_TT is kept.
