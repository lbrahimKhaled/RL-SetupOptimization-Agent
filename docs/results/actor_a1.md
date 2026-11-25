# A1 results: TD3 setup actor, trained offline against the C3 critic

Stage A1, 23 Nov 2026. Spec: A1_setup_actor.md with the binding review A1_review.md (A1–A12) and the lead amendment
L1. Runs are gitignored.

Critic: the C3 winner (T0|E critic 1, on the C3 data build). After C4 it stays TD3's Q and the realism prior.

Conventions (as in C3):
- Gains are lap-time gains by the referees, in % (positive = faster). They come from the C3 TD3 test: ten
  half-splits, 500 held-out contexts per split.
- CIs are 95 %, from a person-cluster bootstrap with runs as strata. Persons appear in 5 of the 10 runs, so the CIs
  are a little narrow (C3 QA note m4).
- D* is the C3 distance budget of a (game, layout) cell.
- Held-out contexts are split in two halves. SEL is used to select. REP is used to confirm the winner.

## Summary

- **Winner: top-set anchor, α = 1, Q1 score.** It is one of two eligible arms; the other is the same arm on q_min.
  They tie, and the rule prefers Q1. The winner is confirmed on REP.
- **The winner gains 0.035 % [0.022, 0.049] lap time** by the referees on SEL, and 0.035 % [0.027, 0.043] on REP.
  - It beats the placebo-critic actor by 0.044 % [0.033, 0.055].
  - It beats a random step of the same length by 0.044 % [0.033, 0.055].
  - It beats the C3 lookup control by 0.016 % [0.008, 0.024], and the C3 per-context ascent by 0.019 %
    [0.010, 0.030].
- **The critic still overclaims.** At the winner's outputs it claims 0.53 %. The referees find 0.035 %, about 15
  times less.
- **Delivered:** 5 seeds trained on all rows. Every Barcelona proposal is feasible without projection.
  - For the median style and four of the seven Barcelona persons, the seeds agree within 0.3 D*.
  - For the other three persons they spread up to 1.5 D*.
- The full test ran at 10,000 training steps, not 20,000, to fit the time budget (see Run notes).

## Offline test: all arms (SEL, critic-1 actor)

Gates:
- (i) the same arm trained on the real critic 3 beats it trained on the placebo critic 3;
- (ii) it beats a random step of the same length;
- (iii) at least 95 % of outputs are feasible before projection;
- (iv) the median distance to the support is at most D*;
- (v) the uniform-ĝ gain is above 0 and above the placebo's.

| Arm | Gain | (i) critic 3 − placebo | (ii) − random | (iii) feasible | (iv) distance / D* | (v) uniform ĝ | Eligible |
|---|---|---|---|---|---|---|---|
| top, α 0.25, Q1 | +0.014 [+0.003, +0.026] | +0.039 [+0.029, +0.052] | +0.022 [+0.012, +0.032] | 0.98 | 0.54 | −0.017 [−0.025, −0.008] | no |
| top, α 0.25, q_min | +0.015 [+0.004, +0.028] | +0.043 [+0.033, +0.053] | +0.022 [+0.012, +0.033] | 0.98 | 0.52 | −0.014 [−0.021, −0.005] | no |
| top, α 0.5, Q1 | +0.024 [+0.012, +0.037] | +0.047 [+0.038, +0.058] | +0.033 [+0.023, +0.045] | 0.99 | 0.66 | −0.004 [−0.012, +0.004] | no |
| top, α 0.5, q_min | +0.025 [+0.012, +0.039] | +0.058 [+0.048, +0.069] | +0.033 [+0.022, +0.045] | 0.97 | 0.66 | −0.002 [−0.010, +0.007] | no |
| **top, α 1, Q1** | **+0.035 [+0.022, +0.049]** | +0.043 [+0.032, +0.054] | +0.043 [+0.033, +0.055] | 0.97 | 0.92 | +0.015 [+0.006, +0.025] | **yes** |
| top, α 1, q_min | +0.034 [+0.021, +0.048] | +0.062 [+0.052, +0.073] | +0.043 [+0.031, +0.055] | 0.97 | 0.90 | +0.011 [+0.001, +0.020] | yes |
| top, α 2, Q1 | +0.035 [+0.023, +0.048] | +0.042 [+0.031, +0.053] | +0.042 [+0.032, +0.053] | 0.94 | 1.24 | +0.020 [+0.010, +0.031] | no |
| top, α 2, q_min | +0.032 [+0.019, +0.045] | +0.063 [+0.054, +0.073] | +0.039 [+0.028, +0.051] | 0.93 | 1.22 | +0.017 [+0.007, +0.027] | no |
| top, α 4, Q1 | +0.022 [+0.012, +0.034] | +0.045 [+0.032, +0.058] | +0.029 [+0.020, +0.039] | 0.88 | 1.65 | +0.012 [+0.001, +0.024] | no |
| top, α 4, q_min | +0.029 [+0.018, +0.042] | +0.072 [+0.060, +0.085] | +0.035 [+0.025, +0.046] | 0.87 | 1.58 | +0.019 [+0.008, +0.031] | no |
| own, α 0.25, Q1 | −0.013 [−0.023, −0.003] | +0.010 [+0.006, +0.014] | −0.003 [−0.011, +0.005] | 0.98 | 0.66 | −0.023 [−0.032, −0.013] | no |
| own, α 0.25, q_min | −0.014 [−0.023, −0.004] | +0.004 [−0.001, +0.008] | −0.004 [−0.012, +0.004] | 0.99 | 0.66 | −0.028 [−0.037, −0.017] | no |
| own, α 0.5, Q1 | −0.012 [−0.022, −0.001] | +0.018 [+0.013, +0.022] | −0.002 [−0.011, +0.008] | 0.99 | 0.74 | −0.023 [−0.033, −0.013] | no |
| own, α 0.5, q_min | −0.011 [−0.021, −0.000] | +0.009 [+0.005, +0.013] | −0.001 [−0.010, +0.009] | 0.99 | 0.73 | −0.025 [−0.034, −0.015] | no |
| own, α 1, Q1 | +0.008 [−0.003, +0.020] | +0.017 [+0.013, +0.021] | +0.019 [+0.010, +0.028] | 0.98 | 0.94 | −0.006 [−0.016, +0.004] | no |
| own, α 1, q_min | +0.006 [−0.004, +0.017] | +0.020 [+0.015, +0.025] | +0.017 [+0.008, +0.026] | 0.99 | 0.94 | −0.006 [−0.015, +0.004] | no |
| own, α 2, Q1 | +0.010 [−0.001, +0.023] | +0.019 [+0.013, +0.025] | +0.020 [+0.010, +0.030] | 0.96 | 1.21 | +0.001 [−0.009, +0.012] | no |
| own, α 2, q_min | +0.007 [−0.005, +0.021] | +0.030 [+0.025, +0.036] | +0.017 [+0.007, +0.028] | 0.96 | 1.19 | −0.006 [−0.016, +0.005] | no |
| own, α 4, Q1 | +0.014 [+0.001, +0.028] | +0.044 [+0.036, +0.053] | +0.022 [+0.011, +0.033] | 0.94 | 1.51 | +0.003 [−0.007, +0.014] | no |
| own, α 4, q_min | +0.016 [+0.003, +0.031] | +0.062 [+0.053, +0.073] | +0.025 [+0.013, +0.037] | 0.94 | 1.47 | +0.001 [−0.009, +0.012] | no |
| BC only, top set (reference) | +0.005 [−0.004, +0.015] | +0.034 [+0.027, +0.042] | +0.013 [+0.005, +0.021] | 0.98 | 0.45 | −0.014 [−0.022, −0.005] | – |
| no anchor, Q1 (reference) | +0.013 [+0.001, +0.024] | −0.000 [−0.014, +0.014] | +0.018 [+0.006, +0.029] | 0.94 | 2.60 | +0.027 [+0.015, +0.038] | – |
| no anchor, q_min (reference) | +0.004 [−0.007, +0.016] | −0.035 [−0.052, −0.018] | +0.010 [−0.003, +0.021] | 0.96 | 2.57 | +0.016 [+0.004, +0.027] | – |

What the table shows:
- **The anchor matters most.**
  - Top-set arms have higher gains than own-row arms at every α.
  - Own-row arms at low α make laps slower. They pull toward the driver's own setup, which is often mediocre.
- **α = 1 is the largest α that keeps the outputs near the data.** At α 2 and 4 the median distance passes D*. At α 4
  fewer than 95 % of outputs are feasible before projection.
- **Without an anchor the actor leaves the data.**
  - Its outputs lie 2.6 D* from the support.
  - It does no better than the placebo critic. This is the out-of-support failure the anchor is there to prevent.
- **Q1 and q_min give similar gains** at every top-set α. The points differ by at most 0.007.

## Winner on SEL and REP

| | SEL (2,597 contexts) | REP (2,401 contexts) |
|---|---|---|
| gain | +0.035 [+0.022, +0.049] | +0.035 [+0.027, +0.043] |
| gain at uniform ĝ | +0.015 [+0.006, +0.025] | +0.025 [+0.017, +0.032] |
| − placebo-critic actor | +0.044 [+0.033, +0.055] | +0.045 [+0.036, +0.054] |
| − random step | +0.044 [+0.033, +0.055] | +0.037 [+0.029, +0.044] |
| − C3 lookup | +0.016 [+0.008, +0.024] | +0.010 [+0.004, +0.016] |
| − C3 per-context ascent | +0.019 [+0.010, +0.030] | +0.010 [+0.002, +0.018] |
| feasible before projection | 96.8 % | 96.0 % |
| lift warnings | 0 % | 0 % |
| median distance / D* | 0.92 | 0.90 |
| share beyond D* | 40 % | 36 % |
| knobs within 2 % of a box edge | 31 % | 31 % |
| critic's claimed gain | 0.53 % | 0.55 % |

- The actor does better than both C3 controls. It does better than the best real setup the critic can pick
  (lookup), and better than climbing the critic from each row's own setup.
- All gates hold on REP, so the winner is confirmed.
- The critic is unchanged by actor training.
- Every one of the 15 knobs gets a gradient from the critic (the hard rule).

Referees: at least one referee qualifies in 7 of the 10 runs. Runs 0, 5 and 9 have none and are left out, as in C3.
The kNN referee qualifies in 3 runs and the GBT referee in 6.

## Delivery: Barcelona proposals

- **Training:** the winner arm on all round-E rows against the delivered critic-1 bundle, 5 seeds, 10,000 steps.
- **Queries:** the pre-2023 Spain layout at uniform ĝ. Styles are the median style and the 7 Barcelona persons who
  have a style.

| Style | Critic q1 (5 seeds) | Distance / D* | Seed spread, max / D* |
|---|---|---|---|
| median | 0.30–0.33 | 0.71–0.77 | 0.17 |
| person 1 | 0.31–0.36 | 0.76–0.85 | 0.23 |
| person 2 | 0.44–0.48 | 0.73–0.78 | 0.16 |
| person 3 | 0.41–0.54 | 0.80–1.09 | 0.96 |
| person 4 | 0.31–0.56 | 0.79–1.13 | 1.51 |
| person 5 | 0.34–0.46 | 0.75–1.02 | 1.33 |
| person 6 | 0.33–0.36 | 0.78–0.84 | 0.21 |
| person 7 | 0.46–0.50 | 0.76–0.86 | 0.27 |

- **Feasibility.** All 40 proposals are feasible as output: K_b > 0 and no lift warnings. The projection did not
  move any of them.
- **Seed spread.**
  - For persons 3, 4 and 5 the seeds disagree by more than D*. These are different modes, not noise.
  - All 5 seeds go forward as candidates, as the spec says. None is averaged.
- **Distance.** D* for Barcelona is the median Barcelona cell budget (0.68 in normalised units). There are 27 unique
  Barcelona setups to measure distance against.

Median-style proposal in OCD units, per seed, with the nearest real Barcelona setup:

| Knob | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Nearest real |
|---|---|---|---|---|---|---|
| ride frequency front, Hz | 3.34 | 3.44 | 3.37 | 3.33 | 3.25 | 3.00 |
| ride frequency rear, Hz | 2.52 | 2.50 | 2.50 | 2.50 | 2.50 | 2.50 |
| roll stiffness, kN·m/rad | 280.2 | 302.8 | 302.9 | 299.3 | 328.9 | 272.3 |
| roll stiffness front share | 0.538 | 0.545 | 0.538 | 0.541 | 0.539 | 0.565 |
| ride height front, mm | 20.0 | 20.0 | 20.0 | 20.0 | 20.0 | 24.0 |
| rake, mm | 15.5 | 15.5 | 16.2 | 16.7 | 15.4 | 29.0 |
| aero level | 0.792 | 0.801 | 0.792 | 0.791 | 0.789 | 0.750 |
| aero front share | 0.482 | 0.481 | 0.482 | 0.482 | 0.480 | 0.467 |
| brake bias front | 0.504 | 0.504 | 0.503 | 0.502 | 0.508 | 0.500 |
| camber front, deg | −3.49 | −3.49 | −3.49 | −3.50 | −3.41 | −3.00 |
| camber rear, deg | −1.48 | −1.52 | −1.46 | −1.49 | −1.49 | −1.50 |
| toe front, deg | 0.099 | 0.103 | 0.101 | 0.099 | 0.103 | 0.100 |
| toe rear, deg | −0.321 | −0.306 | −0.317 | −0.320 | −0.312 | −0.350 |
| diff lock, drive | 0.343 | 0.376 | 0.361 | 0.363 | 0.352 | 0.400 |
| diff lock, coast | 0.197 | 0.180 | 0.202 | 0.199 | 0.191 | 0.300 |

- **Front ride height** is 20 mm in all 40 proposals. That is the lower bound of the knob's range (normalised −1),
  which the real setups also reach.
- **Diff lock, coast.** OCD ignores this knob. It is still output and scored (the hard rule). Its value has no
  effect in OCD.
- **Full set.** The proposals for all styles and seeds, in normalised and OCD units, are stored with the delivered
  actors.

## Not done yet

- **Sim round trip.** Each proposal should go into the simulator's setup, be accepted without clamps, and stay
  finite for a few constant-input steps. This is the sim-runner's step after delivery.

## Run notes

- **10,000 steps, not 20,000.** A first launch at 20,000 steps needed about 2.3 h with a measurement job using the
  other cores. That is over the ~2 h budget, so it was stopped after run 0 and relaunched at 10,000 steps (the lead's
  rule). The delivery uses the same 10,000 steps.
- 690 jobs: 23 arms × 3 critics × 10 runs, on 4 workers. It took 91 minutes.

## Limitations

- **The critic is a game-data critic.** The referees confirm about 0.035 %, while the critic claims about 0.5 %. An
  offline actor cannot resolve more than the critic and the referees can. The simulator loop is the real test.
- **The referees share the data's confounding** (C3 caveat). The primary gain rests mostly on the GBT referee.
- **Not the OCD driving agent's style.** The style for OCD and AC is not computed yet. The proposals use game
  persons' styles and the median style.
- **The placebo bar.** The C3 critic misses it through its off-support guard (C3 open point 1). The actor gates
  compare against a placebo critic for this reason, and the winner passes them.
