# A2 pilot, round 1: proposed setups driven in OCD

23 Nov 2026. 53 jobs, all finished. Measurement only: no critic or actor was updated.

## Short answer
- No setup beat the fine-tuned R5 control by a margin the noise allows us to see.
- The fine-tune alone moves the lap time by about 0.3-0.4 s from seed to seed. That is the resolution of this loop.
- The deterministic 6-lap run is fragile. Many setups crash once, at the same three places.
- The game critic ranks the setups' QSS lap times well (rho 0.63). It does not rank the driven lap times (rho 0.17).
- The QSS lap time does not predict the driven lap time either (rho 0.08).
- Actor proposals with the median style drive as fast as R5. Actor proposals for the two far-apart persons mostly do not drive.
- Real game setups (lookup) drive half the time and are no faster than R5. Random setups never drive.

## What was done
- Driver: the R5 SAC driver (Barcelona, F1 car, 7.0M steps).
- Every setup sets all 15 critic knobs. The other knobs stay as in the R5 setup.
- A setup that needs a negative anti-roll bar, or that gets an OCD warning, would be marked infeasible. None was.
- Per setup, the QSS speed profile is recomputed. The reward keeps R5's 8 corner units; only their speeds change.
- Fine-tune: 20k steps from the R5 weights, empty buffer, entropy weight frozen at R5's value. Snapshots at 10k and 20k.
- A separate selection run (start 1200 m before the line, 4 laps) picks the snapshot.
- Score J = mean of flying laps 2-6 of one deterministic 6-lap run of the kept snapshot.
- Status: clean5 (5 flying laps), partial (1-4), undrivable (0).
- Reliability: 10 stochastic one-lap runs (seeds 0-9) of the kept snapshot. They do not enter J.
- Every run starts at R5's own evaluation start speed, for every setup.
- Fine-tune seeds 0-4. A setup's seed is its index in its group, mod 5. The R5 control has all five seeds.
- Groups: C0 controls (13), C1 actor proposals (18), C2 best real game setups by the critic (10),
  C3 random setups in the critic's support box (5), C4 one knob moved by 0.3 from R5 (7).
- The job list was fixed and hashed before any non-control job ran.

## Fine-tune effect and noise (controls)
| setup | seeds | J per seed [s] | stochastic clean |
|---|---|---|---|
| R5, no fine-tune | - | 85.32 (partial, 3 laps) | 9/10 |
| R5, fine-tuned | 0-4 | undrivable, 85.57 (partial), 85.93 (partial), 85.07, 85.23 | 10/10 each |
| aero level 0.40, fine-tuned | 0-2 | 86.58, undrivable, 86.52 | 6, 8, 7 /10 |
| aero level 0.60, fine-tuned | 0-2 | 85.56, 85.37, 85.61 | 8, 10, 10 /10 |

- The same job run twice gives the same bits: same J, same laps, same crash points.
- The fine-tune does not make R5 slower on average: 85.45 s over the 4 seeds that drive, vs 85.32 s frozen.
- It does make the stochastic laps more reliable on R5: 10/10 on every seed, 9/10 frozen.
- Seed noise, pooled over the three replicated setups: 0.28 s (6 degrees of freedom).
  Counting only clean5 runs it is 0.11 s, but that hides the crashes.
- On R5 alone the seed sd is 0.38 s. With so few seeds these sd values are uncertain by about a factor of two.
- Paired seed differences could not be estimated (one degree of freedom), so the fallback is used:
  a setup "beats the control" only if it is more than 0.79 s faster at the same seed.
- Only R5 seeds 3 and 4 are clean5. So the paired test is possible only for setups run with seed 3 or 4.
  An unpaired check against the clean5 control mean (85.15 s; margin 0.68 s) is given as a second view.
- The aero 0.40 car was not drivable frozen; after the fine-tune it drives on 2 of 3 seeds, about 1.4 s slower than R5.
  Its QSS lap is only 0.66 s slower, so most of that gap is the driver, not the car.

## Crashes
- Most deterministic runs that fail go off at the same three spots: about 3965 m, 1690-1760 m and 3465 m.
- R5 already crashed there in training. The frozen R5 itself goes off in lap 5.
- Of the 22 reporting runs of the fine-tuned controls (two snapshots each), only 8 finish all 6 laps.
- In 6 of 11 fine-tuned control jobs one snapshot is clean and the other crashes.
- So whether a setup counts as clean5 depends a lot on the fine-tune seed and the snapshot.

## All setups
| group | setup | seed | status | J [s] | J 10k / 20k [s] | kept | stoch. clean | stoch. mean [s] | QSS lap [s] | J - QSS [s] | critic q1 | dist. to R5 |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | r5_frozen | 0 | partial | 85.32 | 85.32 | - | 9/10 | 87.61 | 84.74 | 0.58 | -0.76 | 0.00 |
| C0 | r5_ft | 0 | undrivable | - | - / - | 20k | 10/10 | 87.43 | 84.74 | - | -0.76 | 0.00 |
| C0 | r5_ft | 1 | partial | 85.57 | 85.57 / - | 10k | 10/10 | 87.77 | 84.74 | 0.83 | -0.76 | 0.00 |
| C0 | r5_ft | 2 | partial | 85.93 | 85.93 / - | 10k | 10/10 | 87.58 | 84.74 | 1.19 | -0.76 | 0.00 |
| C0 | r5_ft | 3 | clean5 | 85.07 | - / 85.07 | 20k | 10/10 | 87.39 | 84.74 | 0.33 | -0.76 | 0.00 |
| C0 | r5_ft | 4 | clean5 | 85.23 | 85.23 / - | 10k | 10/10 | 87.53 | 84.74 | 0.50 | -0.76 | 0.00 |
| C0 | aero0.40_ft | 0 | clean5 | 86.58 | - / 86.58 | 20k | 6/10 | 88.36 | 85.40 | 1.18 | -0.78 | 0.20 |
| C0 | aero0.40_ft | 1 | undrivable | - | - / - | 20k | 8/10 | 88.68 | 85.40 | - | -0.78 | 0.20 |
| C0 | aero0.40_ft | 2 | clean5 | 86.52 | 86.52 / - | 10k | 7/10 | 88.69 | 85.40 | 1.12 | -0.78 | 0.20 |
| C0 | aero0.60_ft | 0 | clean5 | 85.56 | 85.56 / 85.68 | 10k | 8/10 | 87.68 | 84.14 | 1.42 | -0.74 | 0.20 |
| C0 | aero0.60_ft | 1 | clean5 | 85.37 | 85.55 / 85.37 | 20k | 10/10 | 87.57 | 84.14 | 1.23 | -0.74 | 0.20 |
| C0 | aero0.60_ft | 2 | clean5 | 85.61 | 85.61 / 85.56 | 10k | 10/10 | 87.77 | 84.14 | 1.47 | -0.74 | 0.20 |
| C0 | r5_ft_repeat | 0 | undrivable | - | - / - | 20k | 10/10 | 87.43 | 84.74 | - | -0.76 | 0.00 |
| C1 | a0_median | 0 | clean5 | 85.14 | 85.14 / 85.37 | 10k | 9/10 | 87.18 | 83.15 | 1.99 | 0.32 | 2.93 |
| C1 | a0_person2 | 1 | undrivable | - | - / - | 20k | 6/10 | 93.88 | 85.47 | - | 0.44 | 3.17 |
| C1 | a0_person3 | 2 | undrivable | - | - / - | 10k | 4/10 | 97.42 | 85.00 | - | 0.46 | 3.17 |
| C1 | a1_median | 3 | clean5 | 85.24 | 85.24 / 85.32 | 10k | 9/10 | 87.27 | 83.17 | 2.07 | 0.33 | 2.91 |
| C1 | a1_person2 | 4 | undrivable | - | - / - | 10k | 7/10 | 96.48 | 85.35 | - | 0.48 | 3.15 |
| C1 | a1_person3 | 0 | clean5 | 88.69 | - / 88.69 | 20k | 10/10 | 90.65 | 84.74 | 3.95 | 0.47 | 3.13 |
| C1 | a2_median | 1 | clean5 | 85.42 | 85.42 / 85.61 | 10k | 10/10 | 87.33 | 83.16 | 2.26 | 0.31 | 2.91 |
| C1 | a2_person2 | 2 | undrivable | - | - / - | 20k | 9/10 | 93.09 | 85.34 | - | 0.48 | 3.17 |
| C1 | a2_person3 | 3 | partial | 88.50 | 91.14 / 88.50 | 20k | 10/10 | 89.17 | 84.13 | 4.37 | 0.51 | 3.17 |
| C1 | a3_median | 4 | partial | 86.01 | - / 86.01 | 20k | 9/10 | 87.95 | 83.20 | 2.80 | 0.30 | 2.92 |
| C1 | a3_person2 | 0 | undrivable | - | - / - | 10k | 4/10 | 93.75 | 85.40 | - | 0.46 | 3.19 |
| C1 | a3_person3 | 1 | undrivable | - | - / - | 20k | 2/10 | 91.95 | 84.03 | - | 0.41 | 3.18 |
| C1 | a4_median | 2 | clean5 | 85.24 | 85.24 / - | 10k | 10/10 | 87.40 | 83.25 | 1.99 | 0.30 | 2.89 |
| C1 | a4_person2 | 3 | undrivable | - | - / - | 20k | 6/10 | 97.06 | 85.46 | - | 0.46 | 3.15 |
| C1 | a4_person3 | 4 | undrivable | - | - / - | 20k | 1/10 | 92.65 | 83.33 | - | 0.54 | 3.14 |
| C1 | a3_person4 | 0 | clean5 | 85.27 | 85.27 / 85.49 | 10k | 10/10 | 87.25 | 83.12 | 2.15 | 0.31 | 2.81 |
| C1 | a2_person5 | 1 | undrivable | - | - / - | 10k | 2/10 | 93.16 | 84.16 | - | 0.46 | 3.19 |
| C1 | a3_person7 | 2 | undrivable | - | - / - | 20k | 4/10 | 96.13 | 85.03 | - | 0.48 | 3.19 |
| C2 | lookup01 | 0 | clean5 | 85.72 | 85.72 / 85.78 | 10k | 9/10 | 87.18 | 82.65 | 3.07 | 0.24 | 2.49 |
| C2 | lookup02 | 1 | undrivable | - | - / - | 20k | 10/10 | 86.87 | 83.22 | - | 0.22 | 2.47 |
| C2 | lookup03 | 2 | undrivable | - | - / - | 20k | 10/10 | 87.30 | 83.26 | - | 0.21 | 2.47 |
| C2 | lookup04 | 3 | clean5 | 85.09 | - / 85.09 | 20k | 8/10 | 86.62 | 83.28 | 1.81 | 0.21 | 2.50 |
| C2 | lookup05 | 4 | undrivable | - | - / - | 10k | 5/10 | 87.26 | 83.67 | - | 0.19 | 2.50 |
| C2 | lookup06 | 0 | undrivable | - | - / 86.72 | 10k | 9/10 | 87.65 | 82.20 | - | 0.19 | 2.55 |
| C2 | lookup07 | 1 | clean5 | 85.78 | 86.07 / 85.78 | 20k | 10/10 | 87.32 | 82.99 | 2.78 | 0.19 | 2.49 |
| C2 | lookup08 | 2 | clean5 | 85.54 | 85.54 / 85.51 | 10k | 8/10 | 87.10 | 82.98 | 2.57 | 0.19 | 2.47 |
| C2 | lookup09 | 3 | clean5 | 86.48 | 86.48 / 86.38 | 10k | 10/10 | 87.74 | 83.03 | 3.45 | 0.19 | 2.50 |
| C2 | lookup10 | 4 | clean5 | 86.07 | 86.07 / - | 10k | 10/10 | 87.39 | 83.04 | 3.03 | 0.19 | 2.49 |
| C3 | random1 | 0 | undrivable | - | - / - | 20k | 0/10 | - | 90.50 | - | -1.13 | 3.14 |
| C3 | random2 | 1 | undrivable | - | - / - | 10k | 1/10 | 88.01 | 85.41 | - | -0.62 | 2.83 |
| C3 | random3 | 2 | undrivable | - | - / - | 20k | 0/10 | - | 87.37 | - | -1.08 | 3.30 |
| C3 | random4 | 3 | undrivable | - | - / - | 10k | 0/10 | - | 89.48 | - | -1.59 | 3.70 |
| C3 | random5 | 4 | undrivable | - | - / - | 20k | 0/10 | - | 88.14 | - | -0.61 | 3.07 |
| C4 | camber_rear_deg_down | 0 | clean5 | 85.31 | 85.31 / - | 10k | 9/10 | 87.56 | 84.70 | 0.61 | -0.59 | 0.30 |
| C4 | rake_m_up | 1 | clean5 | 85.81 | 85.81 / - | 10k | 9/10 | 88.16 | 84.91 | 0.90 | -0.90 | 0.30 |
| C4 | rake_m_down | 2 | clean5 | 85.13 | 85.13 / 84.95 | 10k | 10/10 | 87.38 | 84.60 | 0.53 | -0.63 | 0.30 |
| C4 | brake_bias_front_up | 3 | clean5 | 85.58 | 85.58 / 85.55 | 10k | 7/10 | 87.48 | 84.90 | 0.68 | -0.92 | 0.30 |
| C4 | brake_bias_front_down | 4 | clean5 | 85.22 | 85.27 / 85.22 | 20k | 9/10 | 87.62 | 84.84 | 0.37 | -0.70 | 0.30 |
| C4 | ride_height_front_m_up | 0 | clean5 | 86.08 | 86.08 / - | 10k | 9/10 | 87.89 | 84.99 | 1.08 | -0.86 | 0.30 |
| C4 | ride_height_front_m_down | 1 | clean5 | 85.14 | - / 85.14 | 20k | 10/10 | 87.27 | 84.49 | 0.65 | -0.66 | 0.30 |

Notes: J is blank when no flying lap was completed. "dist. to R5" is the distance in the normalised knob space (each knob from -1 to 1).
Stochastic means are over clean laps only.

## Which setups beat the control
| group | setups | clean5 | partial | undrivable | median J of clean5 [s] | best J [s] | beat control (paired) | beat control (unpaired) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| C1 actor | 18 | 6 | 2 | 10 | 85.26 | 85.14 | none (1 testable) | none |
| C2 lookup | 10 | 6 | 0 | 4 | 85.75 | 85.09 | none (3 testable) | none |
| C3 random | 5 | 0 | 0 | 5 | - | - | none | none |
| C4 one knob | 7 | 7 | 0 | 0 | 85.31 | 85.13 | none (2 testable) | none |

- The best laps are within 0.1 s of the clean R5 control mean (85.15 s): lookup04 85.09 s, C4 rake down 85.13 s,
  actor a0_median 85.14 s. That is far inside the noise.
- Clearly slower than the control (unpaired): lookup09, lookup10, front ride height +0.3, actor a1_person3.
- No setup can be called better than R5 from this round.

## Critic vs OCD
Spearman rank correlations, one point per distinct setup (replicated controls averaged), with 95% bootstrap intervals.
Positive means the critic's higher score goes with a faster lap.

| what | set | n | rho | 95% interval |
|---|---|---:|---:|---|
| critic q1 vs driven lap (-J) | all clean5 | 22 | 0.17 | -0.30 to 0.57 |
| same, given the distance to R5 (partial) | all clean5 | 22 | 0.30 | - |
| critic q1 vs QSS lap (-QSS) | all clean5 | 22 | 0.63 | 0.19 to 0.85 |
| critic q1 vs -J | C1 clean5 | 6 | -0.14 | -1.0 to 0.80 |
| critic q1 vs -J | C2 clean5 | 6 | 0.66 | -0.33 to 1.0 |
| critic q1 vs -J | C4 | 7 | 0.64 | -0.18 to 1.0 |
| critic q1 vs mean stochastic lap | all with >= 5 clean stochastic laps | 33 | -0.12 | -0.48 to 0.33 |
| critic q1 vs mean stochastic lap | C1 only | 12 | -0.60 | -0.77 to -0.09 |

- With clean5 and partial runs together: rho 0.04 (n 24).
- The critic agrees with QSS, a driver-free lap-time model. It does not agree with what this driver achieves after 20k steps.
- Inside the actor group the sign is reversed: proposals with higher critic scores (the person styles) are slower or undrivable.
- One-knob checks (C4): 6 of 7 moves are within the noise ("unresolved"). Front ride height +0.3 is clearly slower
  (+0.92 s, unpaired), as the critic says. No move disagreed with the critic beyond the noise.
- This measures whether the game-learned ordering carries over to this simulator with this driver. It says nothing about
  whether the critic is right about the game or the real car.

## QSS lap vs driven lap
| set | n | rho (QSS vs J) | 95% interval |
|---|---:|---:|---|
| all clean5 | 22 | 0.08 | -0.45 to 0.51 |
| C4 (small moves) | 7 | 0.93 | 0.41 to 1.0 |
| all with >= 5 clean stochastic laps, vs stochastic mean | 33 | 0.66 | 0.38 to 0.84 |

- Near R5 (C4), QSS orders the setups well.
- Far from R5 it does not. The gap J - QSS grows with the distance to R5 (rho 0.69, 0.41 to 0.81).
- R5's gap is 0.3-0.6 s. The game setups have QSS laps 1-2.5 s faster than R5, yet drive 0.0-1.3 s slower:
  their gap is 1.8-3.4 s.
- So the driver after 20k steps does not reach what these cars could do. The adaptation gap, not the setup, decides J far from R5.

## Actor vs lookup vs random
| group | drivable (clean5 + partial) | median J clean5 [s] | best J [s] | stochastic clean (median) |
|---|---|---:|---:|---:|
| C1 actor, median style | 5 / 5 + nearest extra 1/1 | 85.24 | 85.14 | 9.5/10 |
| C1 actor, persons 2, 3, 5, 7 | 2 / 12 | - | 88.69 | 5/10 |
| C2 lookup | 6 / 10 | 85.75 | 85.09 | 9.5/10 |
| C3 random | 0 / 5 | - | - | 0/10 |

- Median-style actor proposals: all drivable, J 85.14-86.01 s, about as fast as R5.
- Person-style proposals (persons 2, 3, 5, 7): mostly undrivable. Their stochastic laps take 89-97 s.
  They have an almost open differential (drive lock 0.00-0.04; median style 0.34-0.38; R5 1.0).
  Person 2 also runs low aero (0.50-0.51 instead of about 0.79 for the median style).
- All actor proposals put the front ride height at its lowest value (20 mm) and the rake at 12-19 mm (R5: 35 mm and 50 mm).
  OCD gave no warning for them.
- Real game setups drive more often than random ones and less often than the median-style actor.
- Random setups: none drives; their QSS laps are 85.4-90.5 s.

## Snapshot choice (10k vs 20k)
- In 15 jobs both snapshots finished a reporting run. The chosen snapshot was faster in 10 and slower in 5.
- On average the choice gained 0.24 s (one large case: a2_person3, 91.14 vs 88.50 s).
- Flagged (chosen snapshot slower in the reporting run): aero 0.60 seed 2, lookup08, lookup09, rake down, brake bias up.
  In each the two snapshots differ by less than 0.2 s. One matters for the ranking: rake down at 20k was 84.96 s,
  which would be the fastest lap of the round. It is still inside the noise.

## Limits
- One driver, one track, one fine-tune seed per proposed setup.
- J comes from one deterministic run. Crashes at three known spots decide many results.
- 20k steps may be too short for setups far from R5.
- The noise estimate rests on 11 control jobs; its uncertainty is about a factor of two.
- Nothing here says a setup is better in general or on a real car.

## What this suggests for the next round (for discussion, not decided)
- Score with more than one seed per setup, or with the stochastic laps, to get below the 0.3-0.4 s noise.
- Decide how a partial or crashed run scores (open item from the spec review).
- Consider whether the driver needs a longer or different fine-tune before far setups can be judged.
