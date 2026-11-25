# F1 game track layouts (F1 2020, F1 23-26) and centre lines for older layouts

Date: 2026-11-22. Author: web-researcher. For: C3-R5 (track key = (game, layout)) and C3-R6 (steering scale), `docs/specs/C3_review.md` ("Needs research" items 1-3).

Conventions: "Source says" = quoted or paraphrased from the cited page. "My reading" = interpretation. UNVERIFIED = no source opened that states it. Lap distances "from telemetry" are the team's numbers in `docs/specs/C3_review.md` E4, not external sources.

Limitations of this agent: web fetch returns a model summary of a page, not the raw bytes; no shell, so **no polyline lengths were computed** and nothing was downloaded. EA forum pages (forums.ea.com) returned 403 for every fetch; anything from there is a search-engine snippet only and is marked so.

---

## 1. Which layout each game uses

### 1.1 Real-world layout history (lengths)

| Circuit | Layout | Years (F1) | Official length | Source |
|---|---|---|---|---|
| Barcelona-Catalunya | GP circuit with final-sector chicane, old La Caixa (T10) | 2007-2020 | 4.655 km, 16 turns | Wikipedia infobox, https://en.wikipedia.org/wiki/Circuit_de_Barcelona-Catalunya |
| | with chicane + 2021 T10 hairpin | 2021-2022 | 4.675 km, 16 turns | same ("For 2021, the La Caixa hairpin was remodelled again, slower than the original one but faster than the F1 one.") |
| | without chicane (2021 T10 kept) | 2023-present | 4.657 km, 14 turns | same ("From the 2023 Spanish Grand Prix, Formula One stopped using the 2007 chicane"); the-race.com / autosport also report the drop: https://autosport.com/all/news/spanish-gp-drops-final-sector-chicane-for-2023-f1-race/10437096/ (search result, not opened) |
| Yas Marina | original | 2009-2020 | 5.554 km, 21 turns | https://en.wikipedia.org/wiki/Yas_Marina_Circuit |
| | reworked | 2021-present | 5.281 km, 16 turns | same: "Turns 4, 5, and 6 were replaced by a single, less severe hairpin", "turns 11 through 14 were replaced by a sweeping banked curve", "turns 18 through 20 were made less tight" |
| Albert Park | GP circuit | 1996-2020 (raced to 2019) | 5.303 km | https://en.wikipedia.org/wiki/Albert_Park_Circuit |
| | reworked | 2022-present (infobox says "2021-present"; 2020/2021 races cancelled) | 5.278 km | same: "Turn 13 was significantly altered, and turns 9 and 10 were removed"; track widened at T1, 3, 6, 15 |
| Marina Bay | T16-17 reprofiled | 2018-2022 | 5.063 km, 23 turns | https://en.wikipedia.org/wiki/Marina_Bay_Street_Circuit |
| | new straight replaces T16-19 ("bypassing the technical Float section") | 2023-2024 | 4.940 km (article text also says 4.928), 19 turns | same |
| | GP circuit | 2025-present | 4.927 km, 19 turns | same (no reason given for the 13 m change, see c2_track_geometry.md) |

### 1.2 Game evidence

- **F1 22 (1 Jul 2022) was the first game to update Barcelona (T10), Albert Park and Yas Marina.** GamingBolt, 20 May 2022, https://gamingbolt.com/f1-22-updates-in-game-spanish-australian-and-abu-dhabi-tracks-to-match-real-world-versions : Barcelona "offers a new layout on Turn 10"; Albert Park has "more detailed height and camber, thanks to LIDAR data" and updated turn layouts; Yas Marina: T5 hairpin moved and "the chicane was removed".
  - My reading: F1 2020 (July 2020) therefore has the pre-2021 versions of all three. No source opened states the F1 2020 layouts directly.
- **F1 23 (16 Jun 2023) shipped the chicane-less Barcelona at launch.** Traxion, 2 Jun 2023, https://traxion.gg/up-to-date-spanish-and-singapore-grand-prix-layouts-coming-to-f1-23/ : quoting EA "Wave goodbye to the final chicane", layout "updated for F1 23 at launch". Racinggames.gg (updated 2 Jun 2023), https://racinggames.gg/f1/f1-23-tracks-full-calendar-new-circuits-alterations-more : "Codemasters confirmed the updated Circuit de Barcelona-Catalunya circuit will be in F1 23 at launch."
- **F1 23 got the 2023 Marina Bay layout only in patch v1.10 (late Aug 2023).** Traxion (2 Jun 2023, same URL): the updated circuit "will also appear in F1 23, albeit in a post-release update". Autosport esports, 30 Aug 2023, https://www.autosport.com/esports/news/updated-singapore-track-and-ricciardo-now-in-f1-23/10513395/ : added in "v1.10"; T16-19 unavailable, new straight after T14, new tight T16 (formerly T19), laps "about seven seconds quicker" (author test). The EA patch-notes page https://www.ea.com/games/f1/f1-23/news/f1-23-patch-notes-v110 returned no relevant text when fetched; the EA forum copy returned 403.
  - My reading: any F1 23 Singapore lap recorded before v1.10 would be the 5.06 km layout. C3 E4 reports 4,920 m for F1 23-26 Singapore, so our F1 23 laps appear to be post-v1.10.
- **"F1 26" is not a standalone game.** Search snippets (pages not opened: VGC 403, Racer 429): EA announced in Nov 2025 "no F1 26"; F1 25 got a paid 2026 season expansion, sold as "F1 25: 2026 Season Edition" (https://www.videogameschronicle.com/news/ea-sports-says-therell-be-no-f1-26-with-f1-25-getting-a-paid-2026-season-expansion-instead ; https://store.playstation.com/en-fi/product/UP0006-PPSA24662_00-2026SEASONEDITIO). My reading: our "F1 26" rows are F1 25 with the 2026 Season Pack; track geometry for these four circuits is the F1 25 geometry unless the pack changed it (UNVERIFIED; C3 E4 shows equal lap distances for F1 23-26, which supports "no change").
- F1 25 added reverse layouts of Silverstone, Red Bull Ring and Zandvoort, usable in Time Trial (search snippet; https://traxion.gg/f1-25s-laser-scanned-tracks-reverse-layouts-and-improved-customisation-detailed , not opened). Not one of the four asked about, but if any F1 25/26 Time Trial rows are reverse layouts they need their own layout key. UNVERIFIED whether our data contains any.

### 1.3 Barcelona chicane in F1 2020 vs F1 23+

- F1 23+: no chicane. Sourced (1.2).
- F1 2020: chicane present. **Not stated by any source I opened.** Evidence (my reading):
  1. The game predates the 2021 and 2023 real-world changes, and F1 22 is the first game documented to change Barcelona at all (1.2).
  2. Lap length cannot discriminate: 4.655 km (2007-2020) vs 4.657 km (2023+). Telemetry 4,640 m fits either.
  3. Median lap 76.5 s in F1 2020 vs 71.6-74.4 s in F1 23-26 (C3 E4) is consistent with the slower chicane layout, but car era also differs.
  4. A direct check is the speed trace: the chicane gives a deep minimum (roughly 2nd-3rd gear) about 250-350 m before the line; the 2023 layout has a fast sweep there. (UNVERIFIED distances; derive from the old bacinger file, section 2.)
- Confidence F1 2020 = 2007-2020 layout (chicane + original La Caixa): high-medium.

---

## 2. Centre lines for the older layouts

### 2.1 bacinger/f1-circuits: one file per circuit, but old layouts are recoverable from git history

- The `circuits/` folder has 40 files, **one per circuit** (no per-layout versions), https://github.com/bacinger/f1-circuits/tree/master/circuits . The README does not explain the year in the id (it is the opening year: es-1991, ae-2009, au-1953 match `opened`), nor which layout a file shows. Licence MIT.
- Layout changes were made by **overwriting** the file. The file history therefore holds the old layouts:

| file | commit history (https://github.com/bacinger/f1-circuits/commits/master/circuits/<id>.geojson) | pre-change version to use | post-change version |
|---|---|---|---|
| es-1991 | 7fca597 (6 Oct 2020) ... 0d958c4 (11 Nov 2020), 2ecac65 (29 May 2023) | `0d958c40116b25742be76a7573b44e0940a6dfc7`: 138 vertices, `length` 4655 | `2ecac6544247c30efae9855935150525211b7d07` (= current geometry): 150 vertices, `length` still 4655 |
| ae-2009 | 4459e7c (24 Sep 2020) ... 87f827b (22 Nov 2020), 13b16dc (31 Oct 2023), e840b7f (16 Jan 2024) | `c2e66128e634fa6c96fafb135e025d240b9d0ebf` (parent of 13b16dc): 117 vertices, `length` 5554 | `13b16dc10518248bbe538f33472e119458d282e8`: `length` 5554 -> 5281; latest `e840b7f8f134b1840e65bddad5f6655055b11922` |
| au-1953 | e9b5b41 (29 Oct 2020), 1d45fce (9 Nov 2020), 1bfab79 (7 Sep 2023) | `1d45fce1881aa7cc16b15045517e5ee7c03a0f65`: 131 vertices, `length` **5027** | `1bfab799d4c8fd25fc6bdc35cb4202793f87788e`: `length` 5027 -> 5278, about 131 -> 146 vertices |
| sg-2008 | c4f7f34 (30 Oct 2020), c30f891, 086f5fb (22 Nov 2020), 1f3f09d (11 Nov 2022, "2023 track update"), dcba544 (8 Sep 2023) | `086f5fb7e241ef7a1c75eb8e5dff94a4b5014142`: 112 vertices, `length` 5063 | `dcba5449321fd9f05c0fd8b6d84589fe6dbac6d2`: `length` 4928 (changed in 1f3f09d) |

Raw-file URLs (pre-change, for F1 2020):
- https://raw.githubusercontent.com/bacinger/f1-circuits/0d958c40116b25742be76a7573b44e0940a6dfc7/circuits/es-1991.geojson
- https://raw.githubusercontent.com/bacinger/f1-circuits/c2e66128e634fa6c96fafb135e025d240b9d0ebf/circuits/ae-2009.geojson
- https://raw.githubusercontent.com/bacinger/f1-circuits/1d45fce1881aa7cc16b15045517e5ee7c03a0f65/circuits/au-1953.geojson
- https://raw.githubusercontent.com/bacinger/f1-circuits/086f5fb7e241ef7a1c75eb8e5dff94a4b5014142/circuits/sg-2008.geojson

Notes and checks:
- **Barcelona chicane verified in the coordinates (my reading of the fetched vertex lists).** In the 0d958c4 version the last vertices before the closing point run south-east to lat 41.574020, then turn north-east to 41.574237 (about +24 m north over about 40 m east), then south-east again: a left-right kink about 300 m before the start line, i.e. the T14-15 chicane. In the 2ecac65 version the same stretch descends monotonically (41.574752 -> 41.574540 -> 41.574383 -> 41.574237 -> 41.574158): a sweep, no chicane. Both versions run from the start line south-west down the main straight, consistent with clockwise running. The old file predates the 2021 T10 change, so it is the 2007-2020 layout, which is what F1 2020 should use.
- **The `length` property is not a measured length.** au-1953 carried 5027 until Sep 2023; that is the 1953-58 "Original Circuit" length per Wikipedia (5.027 km), not the 5.303 km GP circuit. es-1991 kept 4655 after the 2023 geometry update. The polyline length must be measured (C2 R2 gate).
- My reading: the pre-change bacinger versions show the pre-change layouts because they were committed in Oct-Nov 2020, before the real changes (2021 Yas, 2022 Melbourne, 2023 Barcelona/Singapore), and the next commit for each file coincides with the real-world change and updates `length` accordingly (except Barcelona, where only the geometry changed). Yas, Melbourne and Singapore pre-change geometries were **not inspected vertex by vertex**; confirm with the measured length (5,554 / 5,303 / 5,063 m expected) and the gate.
- bacinger lagged reality: the current ae-2009 geometry arrived Oct 2023 (2.5 years after the Yas rework) and au-1953 Sep 2023. So "master at date X" is not "layout of year X".

### 2.2 TUM racetrack-database: all three relevant files are pre-2021 layouts

- Repo history (https://github.com/TUMFTM/racetrack-database/commits/master): track data added 6 May 2020 (`1764427` "Added track data and readme"), reworked 7 May 2020 (`2b44832`, origin moved to S/F line), only README/IMS commits after that; head `e59595d1f3573b30d1ded6a08984935b957688e0` (18 Sep 2021, "Updated readme"), which is the commit in our local vendor clone (`/Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap/vendor/racetrack-database/.git/logs/refs/heads/master`).
- Source data: OSM GPS points, smoothed (README lines 35-38). The README gives no layout year for any track.
- My reading: the data predates every change discussed here, so **TUM YasMarina = 2009-2020 layout, TUM Melbourne = 1996-2020 layout, TUM Catalunya = 2007-2020 layout**, and TUM has no Marina Bay. This matches C2 rejecting these three files against F1 25/26 laps.
- Visual check (my reading of `racelines/YasMarina_raceline.png`): there is a short S-bend just before the northern hairpin, consistent with the old T5-T6 chicane (removed in 2021). Not conclusive at plot resolution.
- URLs (pinned):
  - https://raw.githubusercontent.com/TUMFTM/racetrack-database/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/Catalunya.csv
  - https://raw.githubusercontent.com/TUMFTM/racetrack-database/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/YasMarina.csv
  - https://raw.githubusercontent.com/TUMFTM/racetrack-database/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/Melbourne.csv
- Licence LGPL-3.0 (local `vendor/racetrack-database/LICENSE`; see c2_track_geometry.md 1.1).

### 2.3 OpenStreetMap
- OSM holds the current state only; old layouts are only in OSM history (way versions), which would need per-way history reconstruction. Not attempted. My reading: bacinger history and TUM are much cheaper sources for the old layouts.
- Old Marina Bay T16-19 (Float section): OSM relation 421263 is current (version 107, May 2026, c2_track_geometry.md 1.4), so it would show the 2023+ straight. Not checked whether the old roads are still members.

### 2.4 Other repos
- f1laps (the telemetry service) has a public repo `f1laps/f1-track-vectors` ("SVG files for all Formula 1 tracks", MIT, "not maintained anymore"), https://github.com/f1laps/f1-track-vectors . SVG drawings, no metric frame; the file list shows only README/LICENSE. Not usable as centre lines.
- No other open repo with per-year F1 layouts was found in this session (earlier session: f1tenth_racetracks = TUM copies; krrakenn/f1track = no licence; see c2_track_geometry.md 1.2, 1.6).

---

## 3. F1 2020-only circuits

| Circuit | F1 layout | length | centre line | notes |
|---|---|---|---|---|
| Paul Ricard (France) | 1C-V2, full circuit with Mistral chicane, used by F1 2018-2022 | 5.842 km, 15 turns (https://en.wikipedia.org/wiki/Circuit_Paul_Ricard) | bacinger `fr-1969`: https://raw.githubusercontent.com/bacinger/f1-circuits/8094e957b8d6aa8b9f4510c93968556cccd30e02/circuits/fr-1969.geojson ; 203 vertices, `length` 5842 | TUM has no Paul Ricard. Whether the geometry includes the Mistral chicane is UNVERIFIED (stated `length` matches 1C-V2, but section 2.1 shows `length` is not proof). Measure. |
| Sochi (Russia) | GP circuit 2014-2021, no layout change reported | 5.848 km (https://en.wikipedia.org/wiki/Sochi_Autodrom) | TUM: https://raw.githubusercontent.com/TUMFTM/racetrack-database/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/Sochi.csv (passes the C2 gate on F1 2020 laps, 0.852, C3 E4). Alternative bacinger `ru-2014`: https://raw.githubusercontent.com/bacinger/f1-circuits/8094e957b8d6aa8b9f4510c93968556cccd30e02/circuits/ru-2014.geojson ; 101 unique vertices, `length` 5848 | Use TUM (has widths). |
| Hanoi (Vietnam) | 23-corner layout (a corner was added in Dec 2019), anticlockwise; never raced | 5.613 km per Wikipedia infobox (https://en.wikipedia.org/wiki/Hanoi_Circuit); other pages say 5.607 km (search snippets) | **No bacinger or TUM file.** OSM relation 11782124 (`type=circuit`, `name:en=Hanoi Street Circuit`, 31 member ways, all roles empty, version 28, 2026-11-06): https://www.openstreetmap.org/relation/11782124 ; API: https://api.openstreetmap.org/api/0.6/relation/11782124 . Member way 761985295 is `highway=raceway`, `oneway=yes`, 65 nodes, open. Overpass for the geometry: `[out:json];relation(11782124);way(r);out geom;` (Overpass returned 502 in this session) | Whether the relation traces the full 23-corner 2020 layout is UNVERIFIED; check the assembled loop length against 5.61 km and the F1 2020 lap distance, and the direction. ODbL. Wikipedia: construction "completed in February 2020". |

- The bacinger commit `8094e95` was the repo head on 15 Nov 2026 per `docs/research/c2_track_geometry.md`; I did not re-check the head today.
- For France and Vietnam the real-world T_ref issue is separate (C3 B1).

---

## 4. TUM Catalunya: which Barcelona layout

- **The 2007-2020 F1 layout: with the T14-T15 final-sector chicane and the pre-2021 La Caixa (T10).** Official length 4.655 km.
- Evidence:
  - Data committed May 2020 (section 2.2), before both the 2021 T10 and the 2023 chicane changes. Source: commit list.
  - Plot `vendor/racetrack-database/racelines/Catalunya_raceline.png` (my reading): a sharp V-shaped kink in the final sector just before the main straight, near (0, 330) m in the plot frame, consistent with the chicane; the bacinger 2023 file has no such kink there (section 2.1).
  - Team measurement L = 4,650 m (C3 E4) is within 0.1 % of 4.655 km. It is also within 0.2 % of 4.657 km, so length alone does not identify the layout.
  - Gate scores (C3 E4): TUM Catalunya matches F1 2020 Spain best (0.818) and fails F1 23 (0.801), while the 2023 bacinger file passes F1 23 (0.915). Consistent with TUM = chicane layout.
- My reading on why it still fails the 0.85 bar on F1 2020: the F1 2020 steering channel is a weaker alignment signal (Zandvoort: 0.842 with F1 2020 laps vs 0.938 with F1 25 laps on the same file, C3 E4), plus OSM smoothing. So a fail on F1 2020 is not, on its own, evidence of a wrong layout.
- Consequence for OCD (interpretation): the OCD driving runs on racetrack-database Catalunya are on the **pre-2021 chicane layout**, i.e. F1 2020's layout, not F1 23-26's.

---

## 5. F1 2020 steering channel (`m_steer`)

### 5.1 What the spec says
- F1 2020 UDP spec, community copy of the Codemasters forum spec (https://f1-2020-telemetry.readthedocs.io/en/stable/telemetry-specification.html ; original thread https://forums.codemasters.com/topic/50942-f1-2020-udp-specification/ , not opened): `CarTelemetryData.m_steer` (float) "Steering (-1.0 (full lock left) to 1.0 (full lock right))". The same packet has `m_throttle` "(0.0 to 1.0)" and `m_brake` "(0.0 to 1.0)".
- F1 23 spec (reproduced in https://github.com/MacManley/f1-23-udp, MIT): `m_steer` has the identical comment.
- Both specs also have `m_frontWheelsAngle` "Current front wheels angle in radians" (F1 2020: in `PacketMotionData`, player car only; F1 23: in `PacketMotionExData`).
- **The spec does not say** whether "full lock" means the device's full input or the car's maximum road-wheel angle, nor whether the value is taken before or after deadzone/linearity/saturation, controller filtering, or the steering assist. No source found answers this.

### 5.2 Settings that can make the normalised input clip at 1.0
- EA F1 22 accessibility calibration page (https://www.ea.com/able/resources/f1-22/steam/calibration): Steering Saturation "Adjust the slider to change the how much rotation is considered maximum lock and scales appropriately" (0-100, default 0); Steering Linearity "the amount of difference in sensitivity between the centre point and the remainder of wheel rotation"; Steering Deadzone (0-100, default 0).
- Feral's F1 2012 FAQ (https://support.feralinteractive.com/en/mac-linux-games/f12012/faqs/advanced_wheel, search snippet only): increase saturation "to reduce the amount you have to rotate the wheel to turn the car a given amount".
- My reading: with saturation > 0, full in-game lock is reached before the end of the physical travel, so a post-calibration input saturates at +/-1.0. If `m_steer` is the post-calibration input (UNVERIFIED), F1 2020 laps that peak at 1.0 are drivers who hit full in-game lock, by setting or by technique (gamepad thumbstick fully over). This is a plausible mechanism, not a sourced one.

### 5.3 Does full-lock angle differ between F1 2020 and F1 23/24/25?
- **No primary source found that gives the in-game maximum road-wheel angle for any of the games.**
- Indirect, non-primary:
  - Brian Koponen, F1 22 wheel guide, 12 Sep 2022 (https://www.briankoponen.com/f1-22-logitech-g29-g920-settings/): F1 22 "will set the correct steering angle in the game itself and has a proper soft lock"; "they have finally added an easy way to adjust the steering angle in-game"; "Maximum Wheel Rotation (F1 & F2) should be no larger than 360°". My reading: wheel-rotation handling changed in F1 22, so device-to-`m_steer` mapping for wheel users likely differs between F1 2020 and F1 22+.
  - EA forum posts (search snippets only, pages 403): F1 22 steering "feels slower" than F1 2020; an F1 25 thread says F1 25 gives "significantly more [lock] at the same wheel setting" than F1 24 (https://forums.ea.com/discussions/f1-25-general-discussion-en/fix-the-controller-tyre-wear-now/12427499/replies/12429010). F1 24 patch v1.7 "updated gamepad settings" per EA highlights (search snippet; https://forums.ea.com/discussions/f1-24-general-discussion-en/petition-to-revert-controller-handling-to-before-the-1-7-patch/8369533). Anecdotal.
- My reading of the 1.8x scale difference (C3 E3: median per-lap mean |steer| 0.173 / 0.144 / 0.098 / 0.118 / 0.126 for F1 2020 / 23 / 24 / 25 / 26): candidate causes are (a) a different full-lock road-wheel angle per game or per car model (2017-21 cars vs ground-effect cars), so the same corner needs a different fraction of lock; (b) different controller/wheel mapping defaults and filters per game (F1 22 wheel change, F1 24 v1.7 gamepad change, F1 25 lock change, all anecdotal); (c) a different mix of gamepad and wheel users per game. None is confirmed. The F1 24 < F1 25 ordering in the data agrees in direction with the F1 25 "more lock" complaint only if the value is device-side; that is speculation.
- **How to settle it (recommendation):** `m_frontWheelsAngle` (radians) is in the spec of both games. If the f1laps export or any raw UDP capture has it, the ratio `m_frontWheelsAngle / m_steer` per game gives the full-lock road-wheel angle directly and replaces the assumed k_game of C3-R6. Whether f1laps stores it: UNVERIFIED (f1laps' telemetry code is not public; github.com/f1laps has only `f1-track-vectors` and `mcp`). A 1-lap own capture in F1 25 would give the F1 25 value; F1 2020/23/24 values would need those games.

---

## 6. Summary table

Lengths: official (source in 1.1) / game telemetry where C3 E4 gives it. Confidence refers to the layout assignment.

| Game | Circuit | Layout | Length | Centre line (pinned URL) | Confidence |
|---|---|---|---|---|---|
| F1 2020 | Abu Dhabi | 2009-2020 original (21 turns) | 5,554 m / 5,540 m | TUM https://raw.githubusercontent.com/TUMFTM/racetrack-database/e59595d1f3573b30d1ded6a08984935b957688e0/tracks/YasMarina.csv ; bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/c2e66128e634fa6c96fafb135e025d240b9d0ebf/circuits/ae-2009.geojson | high (length + F1 22 first to update) |
| F1 2020 | Australia | 1996-2020 | 5,303 m / 5,290 m | TUM .../e59595d1.../tracks/Melbourne.csv ; bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/1d45fce1881aa7cc16b15045517e5ee7c03a0f65/circuits/au-1953.geojson (stated `length` 5027 is wrong) | high |
| F1 2020 | Singapore | 2018-2022 (23 turns, Float section) | 5,063 m / 5,060 m | bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/086f5fb7e241ef7a1c75eb8e5dff94a4b5014142/circuits/sg-2008.geojson ; no TUM | high (length) |
| F1 2020 | Spain | 2007-2020, chicane + original La Caixa | 4,655 m / 4,640 m | TUM .../e59595d1.../tracks/Catalunya.csv ; bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/0d958c40116b25742be76a7573b44e0940a6dfc7/circuits/es-1991.geojson (chicane visible in vertices) | medium-high (inferred, no direct game source) |
| F1 2020 | France | Paul Ricard 1C-V2 (Mistral chicane) | 5,842 m / not measured | bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/8094e957b8d6aa8b9f4510c93968556cccd30e02/circuits/fr-1969.geojson | layout high; file content UNVERIFIED |
| F1 2020 | Russia | Sochi 2014-2021 | 5,848 m | TUM .../e59595d1.../tracks/Sochi.csv (gate 0.852 pass) | high |
| F1 2020 | Vietnam | Hanoi, 23 corners (Dec 2019 revision) | 5,613 m (5,607 m elsewhere) | OSM relation 11782124 https://www.openstreetmap.org/relation/11782124 (assemble via Overpass) | layout medium; centre line UNVERIFIED |
| F1 23 | Abu Dhabi | 2021+ (16 turns) | 5,281 m / 5,270 m | bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/e840b7f8f134b1840e65bddad5f6655055b11922/circuits/ae-2009.geojson | high |
| F1 23 | Australia | 2022+ | 5,278 m / 5,270 m | bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/1bfab799d4c8fd25fc6bdc35cb4202793f87788e/circuits/au-1953.geojson | high |
| F1 23 | Singapore | before v1.10: 2018-2022; from v1.10 (Aug 2023): 2023 straight | 5,063 m -> 4,940 m (official 2023) / 4,920 m | bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/dcba5449321fd9f05c0fd8b6d84589fe6dbac6d2/circuits/sg-2008.geojson (2023+) | high; our laps look post-v1.10 |
| F1 23 | Spain | 2023+, no chicane, 2021 La Caixa | 4,657 m | bacinger https://raw.githubusercontent.com/bacinger/f1-circuits/2ecac6544247c30efae9855935150525211b7d07/circuits/es-1991.geojson (gate 0.915 pass) | high (EA/Codemasters quoted) |
| F1 24 | all four | same as F1 23 post-v1.10 | as F1 23 | as F1 23 | medium-high (no real-world change 2023-24; no game source checked) |
| F1 25 | Abu Dhabi / Australia / Spain | as F1 23 | as F1 23 | as F1 23 | medium-high (same reasoning; C3 lengths equal) |
| F1 25 | Singapore | 2023+ layout; whether the 13 m 2025 change (4,927 m) is modelled is UNVERIFIED | 4,927-4,940 m / 4,920 m | as F1 23 | medium-high |
| F1 26 (= F1 25 + 2026 Season Pack, my reading) | all four | as F1 25 | as F1 25 | as F1 25 | medium (pack's track changes not checked) |

---

## 7. Implications for us (interpretation)

1. The (game, layout) key of C3-R5 is confirmed for four F1 2020 tracks: `abudhabi_pre2021`, `australia_pre2022`, `singapore_pre2023`, `spain_pre2023` (chicane). F1 23-26 share one layout per track, assuming our F1 23 Singapore laps are post-v1.10 (the 4,920 m length says so).
2. For F1 2020 geometry, use the **pinned pre-change bacinger commits** (section 2.1) and the TUM files as the two candidates per layout, as C3-R5 point 2 proposes. Measure polyline length first; do not trust the bacinger `length` property.
3. The OCD Barcelona (TUM Catalunya) is the F1 2020 layout. For Needs-Ibrahim 2 this means: an F1 2020 Spain head matches the simulated track; an F1 23-26 Spain head matches the current real track. A sim on the 2023 layout would need the bacinger 2ecac65 file plus widths.
4. Gate failures on F1 2020 laps are partly a steering-signal problem (saturation, scale), not only geometry. A relaxed bar for F1 2020 (C3-R5 point 3) is consistent with this.
5. C3-R6's per-game steering factor stays an assumption. The only sourced route to a physical scale is `m_frontWheelsAngle`; check whether the f1laps export has it before fitting k_game from medians. Censoring laps with max |steer| >= 0.99 is consistent with the saturation mechanism in 5.2.
6. Hanoi is the weakest track: no curated centre line, OSM relation only, never raced (no real T_ref). Dropping Vietnam from geometry-based features is a defensible option; that is Ibrahim's decision.

## Sources
- Wikipedia: https://en.wikipedia.org/wiki/Circuit_de_Barcelona-Catalunya ; https://en.wikipedia.org/wiki/Yas_Marina_Circuit ; https://en.wikipedia.org/wiki/Albert_Park_Circuit ; https://en.wikipedia.org/wiki/Marina_Bay_Street_Circuit ; https://en.wikipedia.org/wiki/Circuit_Paul_Ricard ; https://en.wikipedia.org/wiki/Sochi_Autodrom ; https://en.wikipedia.org/wiki/Hanoi_Circuit
- Game layout news: https://gamingbolt.com/f1-22-updates-in-game-spanish-australian-and-abu-dhabi-tracks-to-match-real-world-versions ; https://traxion.gg/up-to-date-spanish-and-singapore-grand-prix-layouts-coming-to-f1-23/ ; https://racinggames.gg/f1/f1-23-tracks-full-calendar-new-circuits-alterations-more ; https://www.autosport.com/esports/news/updated-singapore-track-and-ricciardo-now-in-f1-23/10513395/ ; https://www.ea.com/games/f1/f1-23/news/f1-23-patch-notes-v110 (fetched, no relevant text)
- F1 26 / 2026 Season Edition (snippets only): https://www.videogameschronicle.com/news/ea-sports-says-therell-be-no-f1-26-with-f1-25-getting-a-paid-2026-season-expansion-instead ; https://racer.com/2025/11/19/no-f1-26-videogame-ea-sports-says ; https://store.playstation.com/en-fi/product/UP0006-PPSA24662_00-2026SEASONEDITIO
- F1 25 reverse layouts (snippet): https://traxion.gg/f1-25s-laser-scanned-tracks-reverse-layouts-and-improved-customisation-detailed
- bacinger/f1-circuits: https://github.com/bacinger/f1-circuits ; folder https://github.com/bacinger/f1-circuits/tree/master/circuits ; file histories https://github.com/bacinger/f1-circuits/commits/master/circuits/es-1991.geojson (and ae-2009, au-1953, sg-2008) ; commits https://github.com/bacinger/f1-circuits/commit/2ecac6544247c30efae9855935150525211b7d07 , https://github.com/bacinger/f1-circuits/commit/13b16dc , https://github.com/bacinger/f1-circuits/commit/1bfab799d4c8fd25fc6bdc35cb4202793f87788e , https://github.com/bacinger/f1-circuits/commit/1f3f09d69c72e2dbdc8b7a19318ab017a56daee0 ; raw files as listed above
- TUM racetrack-database: https://github.com/TUMFTM/racetrack-database ; commits https://github.com/TUMFTM/racetrack-database/commits/master ; local README and plots under /Users/ibrahimkhaled/Desktop/RESEARCH/ocd_first_lap/vendor/racetrack-database/
- OSM: https://nominatim.openstreetmap.org/search?q=Hanoi+Street+Circuit&format=json ; https://api.openstreetmap.org/api/0.6/way/761985295 ; https://api.openstreetmap.org/api/0.6/way/761985295/relations ; https://api.openstreetmap.org/api/0.6/relation/11782124
- f1laps: https://github.com/f1laps ; https://github.com/f1laps/f1-track-vectors
- UDP specs: https://f1-2020-telemetry.readthedocs.io/en/stable/telemetry-specification.html ; https://forums.codemasters.com/topic/50942-f1-2020-udp-specification/ (not opened) ; https://github.com/MacManley/f1-23-udp
- Steering settings: https://www.ea.com/able/resources/f1-22/steam/calibration ; https://www.briankoponen.com/f1-22-logitech-g29-g920-settings/ ; https://support.feralinteractive.com/en/mac-linux-games/f12012/faqs/advanced_wheel (snippet) ; EA forum threads (snippets, 403) listed in 5.3
