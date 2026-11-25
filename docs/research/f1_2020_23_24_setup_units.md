# F1 2020 / F1 23 / F1 24: setup menu ranges, labels and physical units (22 Nov 2026)

Author: web-researcher. Companion to `docs/research/c2_game_setup_units.md` (F1 25/26), same format.

Limits that apply to everything below:
- **EA forum pages return HTTP 403 to this agent.** That covers the official F1 24 UDP spec thread (https://forums.ea.com/discussions/f1-24-general-discussion-en/f1-24-udp-specification/8369125), the Casey Ringley F1 24 Q&A thread (https://forums.ea.com/discussions/f1-24-general-discussion-en/f1%C2%AE-24-qa---casey-ringley-sr-game-designer---lead-vehicle-handling/8356145) and all F1 23 forum threads. Quotes attributed to those pages below come from search-engine extracts of the pages, **not from opening them**, and are marked "(search extract)".
- The original Codemasters F1 2020 spec (forums.codemasters.com/topic/50942) is offline. Struct quotes come from reproductions (readthedocs, GitHub), as listed.
- simracingsetup.com returns a bot-check page; anything from it is a search extract only.
- Menu ranges come from f1laps.com slider ranges plus independent guides. No official EA/Codemasters document listing setup ranges was found for any of the three games.
- No usernames from setup data are reproduced here.

## 0. Which cars each game models

| Game | Season licence | Regulation era | Source |
|---|---|---|---|
| F1 2020 (Codemasters, 10 Jul 2020) | "the official video game of the 2020 Formula 1 and Formula 2 Championships" | Pre-ground-effect (2017–2021 rules), 13-inch wheels | https://en.wikipedia.org/wiki/F1_2020_(video_game) |
| F1 23 (Codemasters / EA Sports, 16 Jun 2023) | "the official licence for the 2023 Formula One and Formula 2 championships"; "overhauled driving physics" | Ground effect (2022–2025 rules), 18-inch wheels | https://en.wikipedia.org/wiki/F1_23 |
| F1 24 (Codemasters / EA Sports, 31 May 2024) | "the 2024 Formula One and Formula 2 championships"; "development was focused on the career mode and handling model" | Ground effect (2022–2025 rules), 18-inch wheels | https://en.wikipedia.org/wiki/F1_24 |

The 2022 rules: "The technical regulations reintroduced the use of ground effects for the first time since venturi tunnels…"; "Wheel diameter increased from 13 inches (33 cm) to 18 inches (46 cm)." (https://en.wikipedia.org/wiki/2022_Formula_One_World_Championship). F1 22 was the first game with "new car models with updated physics" for those rules (https://en.wikipedia.org/wiki/F1_22).

## 1. UDP `CarSetupData` per game (field types, units in comments)

All three use the same field order. None of the comments give a range.

| Field | F1 2020 | F1 23 | F1 24 |
|---|---|---|---|
| `m_frontWing`, `m_rearWing` | uint8, "Front/Rear wing aero" | same | same |
| `m_onThrottle`, `m_offThrottle` | uint8, "Differential adjustment on/off throttle (percentage)" | same | same |
| `m_frontCamber`, `m_rearCamber` | float, "camber angle (suspension geometry)" | same | same |
| `m_frontToe`, `m_rearToe` | float, "toe angle (suspension geometry)" | same | same |
| `m_frontSuspension`, `m_rearSuspension` | uint8, "Front/Rear suspension" (no unit) | same | same |
| `m_frontAntiRollBar`, `m_rearAntiRollBar` | uint8 (rear comment reads "Front anti-roll bar" in the original; corrected by the readthedocs copy) | same typo | same typo |
| `m_frontSuspensionHeight`, `m_rearSuspensionHeight` | uint8, "Front/Rear ride height" (no unit) | same | same |
| `m_brakePressure`, `m_brakeBias` | uint8, "(percentage)" | same | same |
| `m_engineBraking` | absent | absent | **uint8, "Engine braking (percentage)"** |
| tyre pressures (RL, RR, FL, FR) | float, "(PSI)" | same | same |
| `m_ballast`, `m_fuelLoad` | uint8, float | same | same |
| Packet size / format | 1102 bytes, version 1 | 1107 bytes, `m_packetFormat` 2023 | 1133 bytes, `m_packetFormat` 2024 |

Sources:
- F1 2020: https://f1-2020-telemetry.readthedocs.io/en/stable/telemetry-specification.html ("copied (with the minor changes listed below) from the CodeMasters forum topic"; one listed change is the rear ARB comment fix). Cross-check: Rust crate https://docs.rs/cm-telemetry/2.3.1/src/cm_telemetry/f1/f1_2020.rs.html (same fields, cites https://forums.codemasters.com/topic/50942-f1-2020-udp-specification/).
- F1 23: https://github.com/MacManley/f1-23-udp (README reproduces the spec).
- F1 24: https://github.com/MacManley/f1-24-udp (README; "What has changed since last year?" lists "Added engine braking parameter to car setups packet", "Added plank height data to the Motion Ex packet"). The author states "I do not have F1 24 and therefore am unable to test the library". Same struct (with `m_engineBraking`) appears in an F1 26 issue: https://github.com/yoinc-development/f1-udp/issues/55 (13 Oct 2026).
- F1 24 Motion Ex adds `float m_frontAeroHeight; // Front plank edge height above road surface` and `m_rearAeroHeight` (no unit in comment) (https://github.com/MacManley/f1-24-udp). A forum user says these are "in mm, and represents the height of the plank from the ground. I verified this in MoTeC I2 Pro with data I collected from F1 24" (F1 25 UDP thread reply, https://forums.ea.com/discussions/f1-25-general-discussion-en/discussion-f1%C2%AE-25-udp-specification/12187351/replies/12294672, search extract, UNVERIFIED).

My reading: wings, suspension, ARB and ride height are integers in all three games (uint8), so one click = 1 unit. Camber/toe/tyre pressure are floats with a menu step not stated anywhere.

## 2. Physical units: what is and is not said

**Ride height**
- F1 24, developer statement: Casey Ringley (EA, Sr Game Designer, Lead Vehicle Handling), F1 24 Q&A: "Tuning UI values are approximately the ride height at each axle in mm." He also warns that going too low risks scraping the plank. (search extract; page 403; UNVERIFIED wording.)
- F1 23: no statement found. A user asked on the EA forum "Do you know what the new 30-50 range in ride height (front and rear) means in terms of actual measurement of the floor from the ground?"; no answer surfaced (https://forums.ea.com/discussions/f1-23-en/f1-23-udp-telemetry-data-and-bottoming-out/8392652, search extract). racinggames.gg calls the 30–50 range "likely to reflect the higher ride height rules" of 2022 (preview, see §4), a guess, not a statement.
- F1 2020: nothing. The 1–11 scale is unitless in every guide found. One comparison says an F1 2020 ride height of 3–4 should become 5–6 in F1 2021 (https://simracingsetup.com/f1-2021-game/how-f1-2021-car-setups-are-different-from-f1-2020/, search extract, page blocked, UNVERIFIED).

**Suspension / anti-roll bar: no N/mm or Hz values published for any of the three games.**
- Direction only: F1 24 "(Soft 1 – 41 Firm)" for suspension and "(Soft 1 – 21 Firm)" for ARB (https://simracingcockpit.gg/f1-24-setup-guide/, 17 Jun 2024). F1 22 / 2020-style: "Softer suspensions (low values)", "Stiffer suspensions (higher values)", "Stiffer anti-roll bars (high values)" (https://www.f1laps.com/blog/f1-game-car-setups-explained/, 6 Nov 2024). F1 23: "1 (soft) – 41 (firm)" (search extract of simracingsetup F1 23 article, UNVERIFIED).
- **What "suspension" means changed in F1 24.** racinggames.gg (22 Apr 2024, reporting the F1 24 reveal): "New setup options will let you tweak the heave and roll stiffnesses individually instead of combining them, which is more representative of the real cars." (https://racinggames.gg/f1/f1-24-physics-and-handling-changes). Ringley in the Q&A: the suspension stiffness "is primarily for heave and ride height control while anti-roll bars adjust stiffness in pure roll", which avoids having to "unintentionally add a ton of rear roll stiffness by adding rear spring for ride height control in a straight line" (search extract, UNVERIFIED wording). So in F1 24 the "Suspension" slider is a heave (third) spring; in F1 23 and earlier it was a combined spring that also added roll stiffness (my reading of "instead of combining them").

**Differential**
- All three: "(percentage)" in UDP. Meaning per F1 24 developer: "For F1, the number you set is now a target for how much wheel speed difference the active differential will try to remove." And: "50% 'lock' in F1 23 was effectively like 0% lock (fully open diff) in F1 24." (Ringley Q&A, search extract, UNVERIFIED wording.)

**Camber, toe**: degrees in the menu (all guides show "°"). UDP: float "angle", no sign convention.

**Tyre pressure**: psi in UDP and menu. **Brake pressure, bias, engine braking**: percent.

**Model changes that affect mapping between games**
- F1 23: "overhauled driving physics" (Wikipedia F1 23). traxion.gg (26 May 2023): "the scaling for adjustment is bigger, and thus finer"; suspension went from 1–11 in F1 22 to "1 to 41", the author suggests 5/11 ≈ 19/41 (https://traxion.gg/why-f1-23s-revised-handling-is-a-step-in-the-right-direction/). That is a linear rescale by a journalist, not a developer mapping.
- F1 24 launch: dynamic camber/toe, roll centres, anti-dive/anti-squat; engine braking "now something you can adjust like other parameters in the car setup menu"; Ringley named F1 2020 a "great balance and good reference point for how the cars behave and respond to inputs" (https://www.thedrive.com/news/inside-ea-sports-f1-24s-massive-physics-overhaul, 22 Apr 2024). That is a remark about feel, not about setup scales.

## 3. Patches within a game

**F1 2020**: no patch note found that changes setup ranges. Patch 1.17 fixed "tire pressure being set to zero after rejoining a session" (search extract of https://operationsports.com/f1-2020-patch-1-17-available-today-patch-notes, not opened). Low confidence that nothing changed; I did not open all F1 2020 patch notes.

**F1 23**: no patch note found that changes setup ranges or handling. Excerpts of v1.05, v1.07–v1.10 list feature/bug fixes only; v1.15 "Fixed an issue where the front suspension on the official cars was not attached to the wheel" (visual); v1.16 reverted a Barcelona change that "with certain setup changes enabled, was causing a collision on the Start/Finish line" (search extracts of https://ea.com/games/f1/f1-23/news/f1-23-patch-notes-v115 and EA forum blog; pages not opened). **I found no source for a mid-season ride-height/suspension range change in F1 23.** One conflicting data point: solox.gg's F1 23 table (updated 5 Oct 2026, https://solox.gg/f1-23-setups-database/) lists a front ride height of 24 at Zandvoort, below the 30 minimum reported everywhere else; I could not resolve it (possibly a table error). Your scraped F1 23 data (front 30–40) shows nothing below 30.

**F1 24**: three handling patches, none listed as changing setup ranges.
- v1.3 (released 10 Jun 2024): "Fixed tyre model response to rapidly changing slip angle/ratio"; "Adjusted slip curves for post-peak falloff, load sensitivity, and camber effects…"; "Revised suspension kinematics to reflect 2024 car designs"; "Gear ratios matched to 2024 race data"; team performance adjusted (https://racinggames.gg/article/f1-24-handling-patch-release-date-confirmed; https://www.bsimracing.com/f1-24-update-v1-03-deployed-better-car-handling/). Lee Mather: "The changes set out to calm down the front end of the car…".
- v1.6 (8 Jul 2024): "Tyre pressure adjustments will now have more of an effect on tyre grip and heat"; "Having a very high amount of Engine Braking is now less likely to cause the player to lock up their brakes"; kerbs more unsettling (https://racinggames.gg/f1/f1-24-update-16-patch-notes).
- v1.7 (late Jul 2024, Season 2): gamepad handling, slipstream/DRS; EA's issues list says "Reset leaderboards following the v1.6 patch" (search extract of https://forums.ea.com/blog/f1-games-game-info-hub-en/f1%c2%ae-24---community-raised-issues-last-update-march-3/8404929, not opened).
- Ranges in a launch-week guide (17 Jun 2024, simracingcockpit) and f1laps (current) agree, which suggests no range change after v1.3 (my inference).

Implication: F1 24 Time Trial laps before v1.3 (before 10 Jun 2024) and before v1.6 (8 Jul 2024) were set on different physics with the same menu scales. If f1laps rows carry a date, they can be split at these dates.

## 4. Menu ranges per game

### F1 2020
Primary range source: f1laps F1 2020 meta page slider ranges (https://www.f1laps.com/f1-20/setups/bahrain/meta/). Cross-checks: an F1 2020 Time Trial setup on f1laps (Bahrain, 17 May 2021) with values 1, 9, 1, 11, 2, 3 for suspension/ARB/ride height and 21.0/19.5 psi (https://www.f1laps.com/f1-20/setups/bahrain/888438ce-4907-4913-b70e-14523280b2e2/); realsport101 Zandvoort guide (3 Dec 2020): "Going all the way to the minimum on both front and rear toe… so I suggest 0.05 and 0.20", "sticking with the default -1.50" rear camber, "I would go all the way to 50% brake bias", "running a 50% on-throttle differential" (https://realsport101.com/f1/f1-2020-dutch-grand-prix-setup-guide-verstappen-netherlands-zandvoort-wings-suspension-aero-career-my-team). The F1 22 table on the f1laps blog gives identical ranges except wings 0–50 (https://www.f1laps.com/blog/f1-game-car-setups-explained/), and racinggames.gg says F1 22 took wings "from 1-11 to 0-50" (preview, see F1 23).

| Parameter | Menu range | Step | Label / direction | Physical unit (source) | Confidence |
|---|---|---|---|---|---|
| Front / rear wing | 1–11 | 1 (uint8) | "Front/Rear Wing Aero"; higher = more downforce | none published | High (f1laps + your data 1–11) |
| Diff on throttle | 50–100 % | 1 % (inferred: 51 %, 52 % seen in an f1laps setup) | higher = more locked | % (UDP) | High |
| Diff off throttle | 50–100 % | 1 % (inferred) | higher = more locked | % (UDP) | High |
| Front camber | −3.50 to −2.50° | 0.1° (inferred from guide values −2.6, −3.1) | more negative = more camber | deg (menu) | High |
| Rear camber | −2.00 to −1.00° | 0.1° (inferred: −1.1, −1.4, −1.5) | as above | deg | High |
| Front toe | 0.05 to 0.15° | 0.01° (inferred: 0.06, 0.07, 0.09) | menu label "Front Toe" on f1laps; whether the game says toe-out is UNVERIFIED | deg | Medium-high |
| Rear toe | 0.20 to 0.50° | 0.01° (inferred: 0.23, 0.26) | "Rear Toe"; toe-in label UNVERIFIED | deg | High (your data 0.2–0.5) |
| Front / rear suspension | 1–11 | 1 | higher = stiffer (combined heave + roll spring, pre-F1 24 model) | none | High |
| Front / rear ARB | 1–11 | 1 | higher = stiffer | none | High |
| Front / rear ride height | 1–11 | 1 | higher = taller | none (unitless; no mm statement) | High range, unit unknown |
| Brake pressure | 50–100 % | 1 % (UNVERIFIED) | | % | Medium-high (f1laps + F1 22 table) |
| Front brake bias | 50–70 % | 1 % (inferred: 51 %) | % to front | % | High |
| Front tyre pressure | 21.0–25.0 psi | UNVERIFIED | | psi | Medium-high |
| Rear tyre pressure | 19.5–23.5 psi | UNVERIFIED | | psi | Medium-high |
| Engine braking | not in game | n/a | | n/a | High (absent from UDP) |

### F1 23
Range sources: racinggames.gg preview, 26 May 2023, pre-release build (https://racinggames.gg/article/f1-23-preview-new-handling-is-a-huge-improvement): "Front & rear suspension now has a range of 1-41, while front & rear anti-roll bars are 1-21. Front and rear ride height is set to 30-50"; "Front camber now goes from 2.50 to 3.50, with no minuses. Rear camber values are 1.00 to 2.00"; "front toe is set from 0.00 to 0.10, and rear toe is 0.10 to 0.30"; "Front pressure now has a range of 22.0 to 25.0 psi and rear pressures are 20.0 to 23.0 psi." f1laps F1 23 meta pages give the same plus wings 0–50, diff 50–100 %, brake pressure 80–100 %, bias 50–70 % (https://www.f1laps.com/f1-23/setups/bahrain/meta ; https://www.f1laps.com/f1-23/setups/netherlands/meta/). f1laps shows camber as "-3.5° to 3.5°" / "-2° to 2°", which I read as a display artefact of the sign issue; released-game guides and your data show negative values (e.g. "-2.50°" front, "-1.00°" rear: https://earlygame.com/sports/f1-23-setups-explained, 28 Jun 2023; https://gameplay.tips/guides/f1-23-every-track-best-car-setup-dry-wet.html, 14 Jun 2023). A search extract of simracingsetup says "Codemasters addressed this and fixed the labelling issue by switching the min and max values" for camber, and that rear toe max fell "to a max of just 0.15° in F1 23"; the page is blocked (UNVERIFIED), and the 0.15 rear-toe claim conflicts with the racinggames preview, f1laps (0.1–0.3) and your data (0.1–0.3).

| Parameter | Menu range | Step | Label / direction | Physical unit (source) | Confidence |
|---|---|---|---|---|---|
| Front / rear wing | 0–50 | 1 (uint8) | higher = more downforce | none | High |
| Diff on throttle | 50–100 % | 1 % (inferred: 50–57 % in solox table) | higher = more locked. F1 24 dev: F1 23 50 % ≈ fully open in F1 24 terms | % | High |
| Diff off throttle | 50–100 % | 1 % (inferred) | as above | % | High |
| Front camber | −3.50 to −2.50° | 0.1° (inferred: −2.60) | more negative = more camber | deg | High (sign: medium) |
| Rear camber | −2.00 to −1.00° | 0.1° (inferred) | | deg | High |
| Front toe | 0.00 to 0.10° | 0.01° (inferred: 0.03 in a guide) | "Front toe-out" (earlygame, 28 Jun 2023); gameplay.tips shows "Front Toe" | deg | High range, medium label |
| Rear toe | 0.10 to 0.30° | 0.01° (inferred: 0.12, 0.25) | "Rear toe-in" (earlygame) | deg | High (racinggames + f1laps + your data) |
| Front / rear suspension | 1–41 | 1 | 1 soft – 41 firm; combined spring (pre-F1 24 model) | none | High |
| Front / rear ARB | 1–21 | 1 | higher = stiffer | none | High (your data 1–14 inside) |
| Front / rear ride height | 30–50 | 1 | higher = taller | none stated for F1 23 | High range; unit unknown |
| Brake pressure | 80–100 % | 1 % (inferred: 96, 98 % in solox table) | | % | Medium (f1laps only) |
| Front brake bias | 50–70 % | 1 % | % to front | % | Medium-high |
| Front tyre pressure | 22.0–25.0 psi | UNVERIFIED | | psi | High (two sources) |
| Rear tyre pressure | 20.0–23.0 psi | UNVERIFIED | | psi | High (two sources) |
| Engine braking | not in game | n/a | | n/a | High (absent from UDP) |

### F1 24
Range sources, two independent and in agreement: simracingcockpit.gg, 17 Jun 2024 (https://simracingcockpit.gg/f1-24-setup-guide/) and f1laps F1 24 meta slider ranges (https://www.f1laps.com/f1-24/setups/bahrain/meta).

| Parameter | Menu range | Step | Label / direction | Physical unit (source) | Confidence |
|---|---|---|---|---|---|
| Front / rear wing | 0–50 | 1 (uint8) | higher = more downforce | none | High |
| Diff on throttle | 10–100 % | 1 % (UNVERIFIED) | "(Unlocked 10% – 100% Locked)"; value is a target for wheel-speed difference removed (Ringley, search extract) | % | High |
| Diff off throttle | 10–100 % | 1 % (UNVERIFIED) | same | % | High |
| Engine braking | 0–100 % | UNVERIFIED | "(Min 0% – 100% Max)" | % | High |
| Front camber | −3.50 to −2.50° | 0.1° (UNVERIFIED) | | deg | High |
| Rear camber | −2.20 to −0.70° | 0.1° (UNVERIFIED) | (wider than F1 23 and F1 25) | deg | High |
| Front toe | 0.00 to 0.50° | 0.01° (UNVERIFIED) | "Front Toe-Out" | deg | High |
| Rear toe | 0.00 to 0.50° | 0.01° (UNVERIFIED) | "Rear Toe-In" | deg | High |
| Front / rear suspension | 1–41 | 1 | "(Soft 1 – 41 Firm)"; heave stiffness, decoupled from roll (F1 24 model) | none in N/mm | High |
| Front / rear ARB | 1–21 | 1 | "(Soft 1 – 21 Firm)"; pure roll stiffness | none | High |
| Front ride height | 10–40 | 1 | "(Min 10 – 40 Max)" | approx. mm at the axle (Ringley, search extract, UNVERIFIED) | High range; medium unit |
| Rear ride height | 40–100 | 1 | "(Min 40 – 100 Max)" | approx. mm at the axle (same) | High range; medium unit |
| Brake pressure | 80–100 % | 1 % | | % | High |
| Front brake bias | 50–70 % | 1 % | "(Front 70% – 50% Rear)" | % | High |
| Front tyre pressure | 22.5–29.5 psi | UNVERIFIED | | psi | High |
| Rear tyre pressure | 20.5–26.5 psi | UNVERIFIED | | psi | High |

Your F1 24 observations (front RH 12–32, rear 45–83, diff on 15–100, ARB 1–21, camber F −3.5..−2.8, rear toe 0.0–0.5) all sit inside these ranges.

Steps marked "inferred" are my reading of values seen in guides; steps marked UNVERIFIED have no evidence. Both can be checked directly from your scraped data (smallest non-zero difference between sorted unique values per game and field).

## 5. Can a click be mapped between games?

What sources say:
- Wings: F1 22 changed the slider "from 1-11 to 0-50" (racinggames.gg preview). No statement that 0–50 spans the same physical angle range as 1–11.
- Suspension: 1–11 (F1 2020/22) → 1–41 (F1 23); a journalist's linear rescale "5 out of 11 might correspond to about 19" (traxion.gg). In F1 24 the same 1–41 slider changed meaning (heave only, roll moved to the ARB) (racinggames.gg 22 Apr 2024; Ringley, search extract).
- ARB: 1–11 → 1–21 (F1 23 onwards).
- Ride height: 1–11 (F1 2020, unitless) → 30–50 (F1 23, unit unstated) → 10–40 / 40–100 (F1 24, "approximately … mm", developer). Even between two pre-ground-effect games (2020 → 2021), a guide says the same physical target needed different numbers (3–4 → 5–6; search extract, UNVERIFIED).
- Differential: F1 2020/23 50–100 %, F1 24 10–100 %, and per the F1 24 developer "50% 'lock' in F1 23 was effectively like 0% lock (fully open diff) in F1 24" (search extract). So the same number means a different lock between F1 23 and F1 24.
- Toe and camber ranges differ per game (F1 2020 toe F 0.05–0.15 / R 0.20–0.50; F1 23 F 0.00–0.10 / R 0.10–0.30; F1 24 F/R 0.00–0.50; F1 24 rear camber −2.2..−0.7 vs −2.0..−1.0 in F1 2020/23). These are degrees in all games, so the values are comparable as angles, as long as the label convention (front toe-out, rear toe-in) holds. For F1 2020 the label is UNVERIFIED.

No source states that the same click gives the same physical stiffness or height across games. Everything above points the other way.

## Implications for us (interpretation)
1. Do not pool raw suspension/ARB/ride-height/wing/diff clicks across F1 2020, F1 23 and F1 24. At minimum, normalise each to [0, 1] within its own game's menu range and keep a game indicator; better, treat each game as its own scale.
2. F1 24 (and probably F1 25/26, which share the 1–41 / 1–21 scales; UNVERIFIED that they share the heave/roll split) "suspension" is a heave spring. In F1 2020/23 it is a combined spring. Mapping either to an OCD spring rate is a different assumption per game and needs Ibrahim's sign-off.
3. Ride height has a developer statement for mm only in F1 24 (approximate, per axle, search extract). F1 23's 30–50 and F1 2020's 1–11 have no unit. Assuming mm for F1 23 is not supported; for F1 2020 it is clearly wrong (1–11).
4. The diff is the clearest case of a non-transferable scale: F1 23 50 % ≈ F1 24 open diff. If diff enters the critic, encode it per game.
5. Camber and toe are in degrees in every game and can be compared directly, with front = toe-out, rear = toe-in (F1 23, F1 24, F1 25 confirmed by guides; F1 2020 unconfirmed).
6. For F1 24, split laps by date at 10 Jun 2024 (v1.3 handling patch) and 8 Jul 2024 (v1.6 tyre-pressure/engine-braking change) if the scraped rows have dates.
7. The 403 pages (Ringley Q&A, F1 24 UDP thread) are the highest-value unopened sources. If Ibrahim can open them in a browser, the two quotes in §2 can be checked verbatim.

## Sources
- UDP: https://f1-2020-telemetry.readthedocs.io/en/stable/telemetry-specification.html ; https://docs.rs/cm-telemetry/2.3.1/src/cm_telemetry/f1/f1_2020.rs.html ; https://github.com/MacManley/f1-23-udp ; https://github.com/MacManley/f1-24-udp ; https://github.com/yoinc-development/f1-udp/issues/55
- EA forum (403, search extracts only): https://forums.ea.com/discussions/f1-24-general-discussion-en/f1%C2%AE-24-qa---casey-ringley-sr-game-designer---lead-vehicle-handling/8356145 ; https://forums.ea.com/discussions/f1-24-general-discussion-en/f1-24-udp-specification/8369125 ; https://forums.ea.com/discussions/f1-25-general-discussion-en/discussion-f1%C2%AE-25-udp-specification/12187351/replies/12294672 ; https://forums.ea.com/discussions/f1-23-en/f1-23-udp-telemetry-data-and-bottoming-out/8392652 ; https://forums.ea.com/discussions/f1-23-en/question-about-the-differential-adjustment-scale/8400097
- f1laps: https://www.f1laps.com/f1-20/setups/bahrain/meta/ ; https://www.f1laps.com/f1-20/setups/bahrain/888438ce-4907-4913-b70e-14523280b2e2/ ; https://www.f1laps.com/f1-23/setups/bahrain/meta ; https://www.f1laps.com/f1-23/setups/netherlands/meta/ ; https://www.f1laps.com/f1-24/setups/bahrain/meta ; https://www.f1laps.com/blog/f1-game-car-setups-explained/
- Guides / press: https://simracingcockpit.gg/f1-24-setup-guide/ ; https://racinggames.gg/article/f1-23-preview-new-handling-is-a-huge-improvement ; https://traxion.gg/why-f1-23s-revised-handling-is-a-step-in-the-right-direction/ ; https://earlygame.com/sports/f1-23-setups-explained ; https://gameplay.tips/guides/f1-23-every-track-best-car-setup-dry-wet.html ; https://solox.gg/f1-23-setups-database/ ; https://realsport101.com/f1/f1-2020-dutch-grand-prix-setup-guide-verstappen-netherlands-zandvoort-wings-suspension-aero-career-my-team ; https://racinggames.gg/f1/f1-24-physics-and-handling-changes ; https://www.thedrive.com/news/inside-ea-sports-f1-24s-massive-physics-overhaul
- Patches: https://racinggames.gg/article/f1-24-handling-patch-release-date-confirmed ; https://www.bsimracing.com/f1-24-update-v1-03-deployed-better-car-handling/ ; https://racinggames.gg/f1/f1-24-update-16-patch-notes ; https://ea.com/games/f1/f1-23/news/f1-23-patch-notes-v115 (search extract)
- Blocked (search extracts only): https://simracingsetup.com/f1-23/f1-23-car-setups-whats-changing/ ; https://simracingsetup.com/f1-2021-game/how-f1-2021-car-setups-are-different-from-f1-2020/
- Wikipedia: https://en.wikipedia.org/wiki/F1_2020_(video_game) ; https://en.wikipedia.org/wiki/F1_23 ; https://en.wikipedia.org/wiki/F1_24 ; https://en.wikipedia.org/wiki/F1_22 ; https://en.wikipedia.org/wiki/2022_Formula_One_World_Championship
