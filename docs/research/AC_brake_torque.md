# Assetto Corsa brakes.ini `MAX_TORQUE`: per wheel, per axle, or per car?

Date of research: 2026-11-27. Question from the lead: is `[DATA] MAX_TORQUE` (F1MODELL: 3900) the torque per wheel, per axle, or for the whole car (split by `FRONT_SHARE`)? Plus real F1 (2017) brake torque and peak deceleration for a sanity check. Context: `docs/handoff/AC_CAR_check.md` §7 and PROJECT_CONTEXT §11.6 (OPEN, Ibrahim decides).

Convention: SAYS = quoted from a source I opened. READING = my interpretation or arithmetic. Quotes pass through the fetch tool's summariser (125-character quote limit), so long passages are shortened.

## 0. Verdict

- **No Kunos/official document answers the question.** I found no Kunos doc, SDK doc, or Kunos staff answer that states what `MAX_TORQUE` is per. The only wording that carries a multiplier is in the Custom Shaders Patch (CSP) brakes wiki, and it is about CSP's "simple" brake system, not the vanilla one.
- **That wording points to a third option, neither "per wheel x 4" nor "whole car".** SAYS (CSP wiki, simple system): `MAX_TORQUE=3000 ; Desired maximum torque possible per side of the car (total system torque = MAX_TORQUE*2)`. READING: "per side" = left side or right side of the car (front and rear wheel together). Then total = 2 x MAX_TORQUE = **7.8 kN·m** for F1MODELL, front wheel = 0.54 x 3900 = 2106 N·m, rear wheel = 0.46 x 3900 = 1794 N·m. This equals the "brake 7.8 kN·m total" row of AC_CAR_check §4 (QSS 85.75 s).
- **Not supported by any source I could open:** the "4 x 3900 = 15.6 kN·m" reading (used by Jad's `accar`, flagged there as "assumed"). The phrase "per wheel" does not occur in any source I opened. Also weakly disfavoured: the "whole car = 3.9 kN·m" reading (CSP wiki says x2; and 3.9 kN·m gives about 1.5 g from the brakes alone, not F1-like).
- **Confidence:** about 55 % for the x2 reading, about 30 % for x4 (per wheel, as Jad assumed), about 15 % for x1 (whole car). Basis: one explicit CSP comment (applies formally only when the `[_EXTENSION]` simple system is on, which F1MODELL's brakes.ini does not have), plus consistency arguments. Only an in-game brake test settles it (§6).

## 1. Local facts (files read, no inference)

`/Users/ibrahimkhaled/Downloads/F1MODELL/brakes.ini`, lines 4-9: `[DATA]`, `MAX_TORQUE=3900`, `FRONT_SHARE=0.54`, `HANDBRAKE_TORQUE=0`, `COCKPIT_ADJUSTABLE=1`, `ADJUST_STEP=0.5`. No `[_EXTENSION]` section, so the vanilla brake system applies (the CSP simple/advanced systems are switched on by `[_EXTENSION] USE_ADVANCED_SYSTEM`, see §2A). No comment in the file says per wheel or per car.

- `setup.ini` lines 732-753: `[FRONT_BIAS]` MIN=52 MAX=68 STEP=1; `[BRAKE_POWER_MULT]` MIN=80 MAX=100 STEP=1.
- `car.ini` line 10: `TOTALMASS=728`. `tyres.ini` line 14: `RADIUS=0.335` (front and rear).
- `drivetrain.ini` line 49 also has a `MAX_TORQUE=1100`: different key (not brakes).
- Jad's `ocd_first_lap-ac/ac_sf70h_car/README.md` line 51 and `REPORT.md` line 81: "3900 N m per wheel at full pedal (15.6 kN m in total)... assumed: I read 3900 as per wheel; if AC means the whole car, the braking in OCD is 4 times too strong".

## 2. What the sources say about `MAX_TORQUE`

### A. CSP wiki "Cars - Brakes" (best available, semi-official; written by the CSP developers)
URL: https://github.com/ac-custom-shaders-patch/acc-extension-config/wiki/Cars-%E2%80%93-Brakes (same text seen in three fetches: the GitHub wiki, the mirror https://github-wiki-see.page/m/ac-custom-shaders-patch/acc-extension-config/wiki/Cars-%E2%80%93-Brakes, and the raw .md). Page current to at least May 2025 ("New in 0.2.8 (05/2025)" ABS section). I could not read the code blocks in full, only the lines below.

- SAYS (simple example, `USE_ADVANCED_SYSTEM=0`, `[DATA]`): `MAX_TORQUE=3000    ; Desired maximum torque possible per side of the car (total system torque = MAX_TORQUE*2)`
- SAYS (advanced example, `USE_ADVANCED_SYSTEM=1`): `MAX_TORQUE=3000 ;Try to use similar values to calculated brake torque as it will still be used by the AI`
- SAYS (both examples): "Note: only supplementary - Kunos parameters also required".
- SAYS (simple example, `[TEMPS_*]` `PERF_CURVE` comment): "for the simple system, it gets normalized (so that MAX_TORQUE is always the absolute max torque the brake system can produce)".
- `FRONT_SHARE` does not appear anywhere on the page. "per wheel" and "per axle" are not used.
- READING: this is the only statement with a multiplier, and the multiplier is 2, which fits "front wheel torque = FRONT_SHARE x MAX_TORQUE, rear wheel torque = (1 - FRONT_SHARE) x MAX_TORQUE" (the four wheels then sum to 2 x MAX_TORQUE for any bias). Limits of this evidence: (1) it documents CSP's extension systems, not vanilla; (2) the note "only supplementary - Kunos parameters also required" suggests the keys keep their Kunos meaning, but the page never says so; (3) "per side" is not defined on the page.

### B. assettocorsamods.net, thread "QUESTION - Where is the brake reversing torque usually applied?"
URL: https://assettocorsamods.net/threads/where-is-the-brake-reversing-torque-usually-applied.3285/ . Tokino_vino (new member), 11 Mar 2024, post #1, no replies on the page.
- SAYS: "MAX_TORQUE in brakes.ini is only defined as torque to the axis."
- READING: ambiguous ("axis" probably means the wheel's rotation axis, as opposed to where the reaction torque goes in the chassis). The post is about the reaction point, not about per wheel vs per car. Several search-engine summaries paraphrased it as "per axle"; the text does not say that. Treat as no evidence.

### C. assettocorsamods.net tutorial "Your FIRST car in Assetto Corsa - Basic Guide", page 18
URL: https://assettocorsamods.net/threads/your-first-car-in-assetto-corsa-basic-guide.1019/page-18 . denis370, 28 Nov 2021, post #343, quoting burnercan.
- SAYS: "MAX_TORQUE = 3200 from here adjust the braking force in NM"; "FRONT_SHARE = 0.75 Percentance of brake torque at front axis"; "HANDBRAKE_TORQUE = 1900 Handbrake torque (at the rear wheels)".
- READING: "braking force in Nm" is a unit statement only. Note the asymmetry: the handbrake line says "(at the rear wheels)", the MAX_TORQUE line names no wheels.

### D. GTPlanet "Assetto Corsa PC Mods General Discussion" (t=307899) and Overtake.gg (search-engine snippets only: both sites returned HTTP 403 to my fetches, so I did not open these pages)
- Overtake.gg, "Cars - Brake Feels Underpowered" https://www.overtake.gg/threads/brake-feels-underpowered.152030/ (Corvette Z06 C7 mod): brakes.ini quoted as `MAX_TORQUE=3900 ; Maximum Brake torque in Nm` and `FRONT_SHARE=0.64 ; Percentance of brake torque at front axis`. Note: the same 3900 as F1MODELL's, for a road car (READING: suggests 3900 may be a template value, not derived from an F1 brake design).
- GTPlanet posts (about 13122555-13122786): `MAX_TORQUE=3500 ; Maximum Brake torque in Nm`; "Set MAX_TORQUE= to 75% of whatever you have calculated to be the max torque" with setup.ini `MAX=133`; "if your Max Torque was 2000 and you wanted 95% Brake power, you will need to change the Max Torque value to 95% of 2000"; "the car will start at 100(%) of the value in MAX_TORQUE"; "in AC brakes is one of the most simplified things ... in the case of a front-disks / rear-drums car, for example, you cannot set a different brake torque for front-rear".
- READING: they establish that `BRAKE_POWER_MULT` scales `MAX_TORQUE` linearly (default 100 %), and that there is one torque number plus one bias. None says per wheel, per axle, or per car.

### E. Not verified
- Scribd "Assetto Corsa Modding Manual 3.0" https://www.scribd.com/document/700457509/Assetto-Corsa-Modding-Manual-3-0-0-27revh : the fetch returned only a landing page (body truncated). A search-engine summary claims its FAQ says "100% brake pedal input will give you this torque value. This is the resistance made by the brakes on the axle" and that tyre friction still limits braking. I could not open the passage, so this is unverified, and "on the axle" is ambiguous anyway. Not a Kunos document (community PDF).
- Gemicaiz/AC_Car_Editor, `assettocorsa_car_data_documentation.md` §4.6 (Italian, third-party tool docs): "coppia frenante massima totale in Nm" ("maximum total braking torque in Nm"). READING: "totale" could mean whole car or just the full-pedal maximum; low authority, no definition.
- note.com guide (masshoshinkei, 30 May 2023) https://note.com/masshoshinkei/n/n7807dd789d84 : "MAX_TORQUE -> Adjustment of brake power"; "(Personally, I think 4000-4500 is the limit.)"; too high gives "white smoke". No per wheel/axle statement.
- Steam thread https://steamcommunity.com/app/244210/discussions/0/1471967615870601426/ , HoffHorn, 25 Sep 2017: "in my case with the ferrari the max torque on the brakes were 3500 and the handbrake was 800 or something" (model not confirmed).
- Downstream project (not evidence about AC): https://github.com/cbu-machine-and-deep-learning-26/formula-fly/pull/50 commit 39c2432: "AC's brakes.ini gives MAX_TORQUE=3900, and the measurement settles what that means" and picks per wheel because whole-car "stops the car at 1.84 g ... 111 m from 300 km/h". The measurement was made in that project's own simulator, not in AC; it is a plausibility argument, not a statement about AC. (AI co-authored student repo.)

### F. Looked for and not found
- Kunos documentation, AC SDK docs, Kunos staff (Stefano Casillo etc.) answers: none surfaced (assettocorsa.net forum not reachable through search).
- Open-source parser or re-implementation of AC's vanilla brake model that uses `MAX_TORQUE`: none found. `AC_Car_Editor` only edits the value. `bruinformula/mk12-assetto-sim` (Lua) computes rear brake torque itself from pedal force, master cylinder, caliper, disc; its README does not say how `MAX_TORQUE` is split (I could not open `brakes.lua`: 404/503).
- CSP Lua SDK `ac_car_cphys.lua` (acc-lua-sdk): only three "brake" lines, all in `ac.overrideCarState` (`'brake'`, `'handbrake'` inputs); no per-wheel brake-torque field to read back.

## 3. The three readings for F1MODELL (READING, arithmetic mine)

m = 769.25 kg (AC_CAR_check §1.2), W = m g = 7546 N, r = 0.335 m (`tyres.ini`). Brake-only deceleration = T_total / (r W) = T_total / 2528 N·m per g. Drag at 300 km/h is about 0.8-0.9 g (see §4, Symonds: ">0.9G" at 200 mph). Tyre grip caps the real value.

| Reading | Total | Front wheel / rear wheel (N·m) | Brake-only decel | + drag at 300 km/h | QSS lap (AC_CAR_check §4) | Source support |
|---|---|---|---|---|---|---|
| x1, whole car | 3.9 kN·m | 1053 / 897 | 1.5 g | about 2.4 g | 90.82 s Catalunya (+5.4 s) | none explicit |
| x2, "per side" | 7.8 kN·m | 2106 / 1794 | 3.1 g | about 3.9 g | 85.75 s (+0.3 s) | CSP wiki, simple system |
| x4, per wheel (Jad) | 15.6 kN·m | 4212 / 3588 | 6.2 g | tyre-limited | 85.41 s (reference) | none explicit; Jad's assumption |

## 4. Real F1 numbers (for the sanity check)

**Brake torque per front disc, 2017: no published per-disc spec found.** What exists:
- McLaren, "Take a brake", Hiroshi Imai (chief race engineer), 8 June 2017, https://www.mclaren.com/racing/latest-news/mclarenracing/article/take-a-brake-1137856/ . SAYS: calipers "having survived high temperatures and front brake torque inputs now far above 3000Nm". The article does not say per caliper, per wheel, or per axle. It also says the 2017 maximum disc width went from 28 to 32 mm.
- Forum estimate, "Per", f1technical.net, 26 Jan 2016, https://www.f1technical.net/forum/viewtopic.php?t=23810 . SAYS: "say a peak deceleration of 5g is achieved, of which 1g comes from aerodynamic drag"; "Assuming a car mass of 700 kg gives you a braking force of about 27.5 kN"; "Multiply by tyre radius (0.33m) to obtain torque of about 9000 Nm for all wheels combined"; "brake balance is perhaps 60/40 so the rear axle would be generating about 3600 Nm". Informal, illustrative, not measured. It gives no per-disc figure.
- Brembo (Mauro Piccoli), pre-season 2017, Motorsport.com (Jonathan Noble, edited 30 Jan 2017), https://www.motorsport.com/f1/news/analysis-teams-split-as-f1-2017-braking-forces-go-up-by-25-percent-869021/ . SAYS: "torque forces predicted to be around 25 percent higher this year than they were in 2016"; "Piccoli expects braking G-forces to exceed 6G this year." No Nm figure.
- 2026 rules (context only, not 2017): The Race (Jon Noble, 24 Aug 2025, upd. 2 Oct 2025) https://www.the-race.com/formula-1/f1-2026-extreme-brake-designs-brembo.md : "2500Nm of torque at each rear wheel without assistance from the power unit or MGU-K" (shortened quote); Autosport (Chris Perkins, upd. 13 Oct 2025) https://www.autosport.com/f1/news/f1-2026-brake-design-challenge/10767315/ : "the FIA mandates a braking torque requirement for the rear axle of at least 2500 Nm". The two outlets disagree on per wheel vs axle.
- READING (derivation): F1MODELL numbers, 5 g at 300 km/h, drag 0.8 g: tyre force = (5 - 0.8) x 7546 = 31.7 kN, torque = 31.7 kN x 0.335 = about 10.6 kN·m total; at 54 % front that is 5.7 kN·m front axle = **about 2.9 kN·m per front disc**; at an ideal 58-60 % front it is about 3.1-3.2 kN·m. This is consistent with the McLaren ">3000 Nm" front figure and with the forum estimate (9 kN·m at 700 kg). Earlier repo work (`docs/research/f1_car_parameters.md` §6) got 14-15 kN·m total at 90 m/s with TUM tyre/downforce numbers; my 10.6 kN·m uses a simple 5 g target, so treat 10-15 kN·m total as the plausible band.

**Peak braking deceleration:**
- Pat Symonds via GP Racing/Autosport, 18 May 2019, https://www.autosport.com/f1/news/explaining-the-magic-of-f1-brakes-5112205/5112205/ . SAYS: "you can understand how an F1 car can decelerate at around 5G."; "when the driver of an F1 car lifts off at 200mph, the aerodynamic drag of the car will decelerate it at over 0.9G."
- Motorsport.com, "Braking power: What's the biggest stop of the Formula 1 season?" (edited 22 Dec 2017; 2017 season), https://www.motorsport.com/f1/news/braking-power-whats-the-biggest-stop-of-the-formula-1-season/3221934/ . SAYS: Monza "sustaining an average deceleration of 5.5g"; "the Parabolica creates a maximum deceleration of 6.6g". (Attribution to Brembo was in a search summary, not in my fetch.)
- Brembo 2017 Spanish GP notes (via conceptcarz repost) https://www.conceptcarz.com/z21302/a30562/info/view/make.aspx : "The average peak deceleration is 4.2G" (3.8G the year before); Turn 1 "4.8 G in deceleration". The repost's speed/distance pair (201 mph to 91 mph, 1.70 s, 55 yards) is internally inconsistent (about 110 m would be expected), so I do not use the distance.
- Brembo 2022 Austrian GP (not 2017) https://www.conceptcarz.com/a47068/view/make.aspx : "312 km/h ... to 139 km/h in just 1.78 seconds", 102 m, 4.7G, 143 kg on the pedal. READING: that stop averages only about 2.7 g (Delta v 48.1 m/s over 1.78 s); the peak (4.7-6.6 g) occurs at the start of the stop, at highest speed and downforce.

## 5. Sanity check (READING)

- Whole car (3.9 kN·m): about 2.4 g at 300 km/h including drag, half of real F1 peaks (5-6.6 g). Clearly not F1-like. Jad's QSS shows +5.4 s.
- x2 (7.8 kN·m): about 3.9 g at 300 km/h; needs 10.6 kN·m for 5 g, so it is about 25 % short at the very top speed, fine below roughly 200 km/h where tyres limit. QSS cost +0.3 s.
- x4 (15.6 kN·m): brake torque exceeds what the tyres can use at every speed (about 150 % of the 5 g requirement), as in real F1 where brakes can lock wheels. Matches the repo's earlier requirement of at least 15 kN·m total (derived), but that requirement is itself a READING.
- So the F1-likeness check rejects x1 only; it cannot separate x2 from x4 (x2 is a bit low, x4 a bit high). The prior evidence that the modder did not design 3900 for an F1 (same value as a Corvette road car in the Overtake thread) weakens "3900 was tuned to give F1 braking".

## 6. What would settle it (in-game, from AC_CAR_check §7)

Full pedal, ABS and TC off, brake from about 300 km/h to a stop (log speed vs time; peak deceleration). Predicted peak, brake-limited (READING, my arithmetic, drag about 0.8 g): x1 about 2.4 g, x2 about 3.9 g, x4 tyre-limited at 5 g or more. A second brake from about 100 km/h separates x1 (about 1.5 g) from x2/x4 (both tyre-limited there). If peak at 300 km/h is clearly below 5 g and near 3.9 g, x2 is confirmed; at 5 g or more, x4 (or any value at least 10.6 kN·m).

## 7. Implications for us (interpretation)

1. Do not treat "4 x 3900" as established. The only sourced multiplier is x2 (CSP wiki, simple system), so the candidates are 7.8 kN·m (x2) and 15.6 kN·m (x4); 3.9 kN·m (x1) is the least plausible. Which one to adopt is OPEN item §11.6 (Ibrahim's call).
2. The QSS cost of being wrong between x2 and x4 is small (+0.3 s Catalunya); being wrong with x1 would cost +5.4 s. The risk is dominated by excluding x1, which the evidence already does weakly.
3. If x2 holds, the setup translation should use `brake_torque_Nm` = 2 x MAX_TORQUE = 7800 and bias applied per wheel as 0.54 x 3900 front, 0.46 x 3900 rear. Also with 7.8 kN·m the 54 % front share is no longer the limiting factor at 288 km/h in the way Jad's README describes for 15.6.
4. The 3-minute in-game brake test (§6) is cheaper than any further literature search; no Kunos/primary text appears to exist online. The measured peak deceleration at about 300 km/h identifies the reading directly.
5. `BRAKE_POWER_MULT` (setup range 80-100 %, default 100 % per community posts) scales `MAX_TORQUE` linearly, so the setup can only lower brake torque; the lowest setup (80 %) of x2 would be 6.2 kN·m.

## Source access log

Opened (via the fetch tool): CSP wiki (three renderings), assettocorsamods.net (two threads), note.com, Steam threads (two), McLaren, Motorsport.com (two), f1technical.net, Autosport (two), The Race, conceptcarz (Brembo reposts), Gemicaiz/AC_Car_Editor, formula-fly PR #50, acc-lua-sdk `ac_car_cphys.lua`, local files. Not opened (403 or no body): GTPlanet, Overtake.gg, Scribd, web.archive.org (blocked), bruinformula `brakes.lua`. Everything attributed to those comes from search-engine snippets and is labelled as such.
