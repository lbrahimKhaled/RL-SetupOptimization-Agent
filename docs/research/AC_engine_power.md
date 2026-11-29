# AC Ferrari SF70H: engine power and turbo controller (ctrl_turbo0.ini)

Date: 2026-11-29. Question: does AC apply the [TURBO_0] section at full boost (about 758 kW crank) or the boost limited by `ctrl_turbo0.ini` (about 531 kW)?

## Answer

**(b), with medium confidence (about 70 %).** The best-supported reading is that the shipped `ctrl_turbo0.ini` shapes the boost, giving about 531 kW crank peak (10000 rpm) plus an MGU-K of about 100-110 kW. The 758 kW figure is what you get only if the controller is ignored. No source I could open documents the exact combination rule, so this is inference from the data files, the car's own in-game behaviour, and community posts.

## 1. The data files (read on this machine)

Folder `/Users/ibrahimkhaled/Downloads/F1MODELL` (121 files). Provenance: `docs/handoff/AC_CAR_check.md` line 8 says it is byte-identical to the tracked `data/F1MODELL`. I did not check it against an AC install myself.

`engine.ini` lines 33-41, 44-48:

```
[TURBO_0]
LAG_DN=0.9986
LAG_UP=0.9984
MAX_BOOST=3.5   ; Maximum boost generated. This value is never exceeded and multiply the torque like T=T*(1.0 + boost) ...
WASTEGATE=3.4   ; Max level of boost before the wastegate does its things. 0 = no wastegate
DISPLAY_MAX_BOOST=3.0  ; Value used by display apps
REFERENCE_RPM=5500  ; The reference rpm where the turbo reaches maximum boost (at max gas pedal).
GAMMA=5.75      ; Turbo pressure sensitivity on accelerator pedal 2
COCKPIT_ADJUSTABLE=0
[DAMAGE]
TURBO_BOOST_THRESHOLD=3.3  ; level of TOTAL boost before the engine starts to take damage
TURBO_DAMAGE_K=5
```

`ctrl_turbo0.ini` (whole file):

```
[CONTROLLER_0]
INPUT=RPMS
COMBINATOR=ADD
LUT=(|0=0.0|4000=0.0|4500=1.5|5500=2.0|6000=2.5|6500=2.7|7000=3.0|8000=3.0|8500=2.9|9000=2.74|9500=2.65|10000=2.47|10500=2.4|11000=2.2|11500=2.1|12000=2.0|)
FILTER=0.99
UP_LIMIT=10000
DOWN_LIMIT=0.0
[CONTROLLER_1]
INPUT=GEAR
COMBINATOR=MULT
LUT=(|0=0.0|1=0.75|2=0.81|3=0.93|4=1|5=1|6=1|7=1|8=1|)
FILTER=0.9997
UP_LIMIT=10000
DOWN_LIMIT=0.0
```

`power.lut` is the engine torque curve (rpm|Nm), before boost: 10000|146, 10500|140, 11000|140, 12000|137, 12500|116, 15000|63, 16000|0. `engine.ini`: LIMITER=15000.

`ers.ini`: `MAX_KJ_PER_LAP=4000`, `DISCHARGE_TIME=33330` (4000 kJ / 33.33 s = 120 kW, the 2017 MGU-K limit). `kers_torque.lut`: 99 Nm at 10000 rpm, 87 Nm at 12000 rpm (about 104 and 109 kW).

## 2. My arithmetic (crank power = power.lut torque x (1 + boost) x omega)

| rpm | (a) boost 3.4 (WASTEGATE) | (b) ctrl_turbo0, gear >= 4 |
|---|---|---|
| 10000 | 146 x 4.4 -> 673 kW | boost 2.47 -> 531 kW |
| 11000 | 709 kW | boost 2.2 -> 516 kW |
| 12000 | 137 x 4.4 -> 758 kW (peak) | boost 2.0 -> 516 kW |

So the repo's 758 kW is boost = WASTEGATE (3.4), not MAX_BOOST (3.5 would give 775 kW at 12000). (b) is a plateau of about 500-531 kW from 8500 to 12000 rpm. With MGU-K: (b) about 635 kW at 10000 rpm; (a) about 867 kW at 12000 rpm. Real 2017 SF70H: "950-1000 hp (708-746 kW)" (Wikipedia, Ferrari SF70H infobox), so the two readings bracket reality about equally; power totals do not discriminate.

## 3. Evidence for (b)

1. **Units.** The controller output (0 to 3.0) is on the same scale as MAX_BOOST 3.5 / WASTEGATE 3.4, not a 0-1 multiplier. `DISPLAY_MAX_BOOST=3.0` equals the controller's own peak (7000-8000 rpm). My reading: the designer treats 3.0 as the nominal max boost.
2. **Engine damage.** `TURBO_BOOST_THRESHOLD=3.3` with damage accrual `TURBO_DAMAGE_K=5`. Boost 3.4 at full throttle (reading a) would exceed it and damage the engine; controller output (max 3.0) never does. My reading, inference only.
3. **In-game behaviour.** The user observes about 305 km/h at full throttle. The repo's QSS (`docs/handoff/AC_CAR_check.md` §1.4, line 96) gives top speed 340 km/h for (a) and 309 km/h for (b). My cube-root check: at about 11000 rpm, power (a) about 815 kW vs (b) about 626 kW incl. MGU-K, ratio^(1/3) = 1.09, so 305 -> about 333 km/h under (a). 305 fits (b). Caveat: drag, wing setting and ERS deployment in the user's test are not controlled.
4. **Community behaviour report (secondhand, could not open the page).** A search-result summary of a Reddit r/assettocorsa thread (20 Jul 2024, `lr.eu.psf.lt/r/assettocorsa/comments/1e7tavw/...`) says commenters state "the sf70 makes its power down low, at higher revs the boost drops" and advise shifting at the blue lights, about 11k rpm, not the limiter. That matches the falling boost table in (b) (3.0 at 8000 -> 2.0 at 12000); under (a) power would peak at 12000 rpm. The page itself failed to load (TLS error), so treat as anecdotal.
5. **Forum note.** An AC forum user could not get the SF70H "well above 300 km/h" with full KERS and DRS (GTPlanet thread "Ferrari 70th Anniversary Pack Arrives October 31 on Consoles", page 3; found via search summary, page returned 403, not read).

## 4. How a ctrl_turbo*.ini interacts with [TURBO_n]

No Kunos documentation of this is publicly available that I could open. What the sources say:

- **Binding.** "ctrl_turbo0.ini means [TURBO_0] will be controlled. ctrl_turbo_1.ini = [TURBO_1]" and "ctrl_turbo.ini is nothing to do with setup" (WKBBB, Steam AC discussion "turbo_0 e turbo_1", 16 Sep 2023). The same user says only the turbo with a controller is driven by it; a turbo without one "works as naturally".
- **Override.** Another poster in that thread (ling.speed, 16 Sep 2023): "the LUT you have there overrides the MAX_BOOST=1, REFERENCE_RPM=4000, GAMMA=2, etc." Anecdotal; both are modders, not Kunos.
- **Same units as boost.** Overtake/RaceDepartment thread "How to limit power in certain gear?" (211333; page returned 403, read only via search summary): a `ctrl_turbo0.ini` with `INPUT=GEAR` and a LUT where "you can define how much boost your car can have in each gear", example 0.7 pressure in 1st, 0.71 in 2nd. Another Steam user: ctrl_turbo0.ini makes the turbo work "at certain gear, speed or RPM", and you still edit max boost and wastegate in engine.ini.
- **Wastegate is a separate controller.** Kunos AC 1.11 changelog (Dec 2016, via bsimracing.com/assetto-corsa-v1-11-changelog-preview): "Added electronic controller cltr_wastegate[X].ini to control wastegate levels on turbos" (sic; spelled ctrl_wastegate elsewhere) and "Porsche 962C Long Tail now has passive wastegate pressure map that permits user controlled overboost as a % of a turbo boost map". So `ctrl_turbo` is not the wastegate controller. My reading: it sets the boost level (target/limit), bounded by MAX_BOOST ("never exceeded") and by the wastegate.
- **CSP wiki** (Extra turbo options): "Generally, gas pedal is used as a multiplier for turbo activation"; EXT_GAS_CURVE remaps it; "Somewhat similar effect could be achieved with controller with INPUT=GAS ... LUT allows to alter value before gamma is applied." My reading: pedal remap happens before GAMMA, the controller after, consistent with the controller acting on the final boost level.
- **Why the two readings (override vs wastegate cap) agree at peak power.** Boost demand at full pedal above REFERENCE_RPM 5500 is about MAX_BOOST (3.5). The controller output there (2.0-3.0) is below both 3.4 and 3.5, so a cap and an override both give the controller value. They differ only below 5500 rpm, which is off the power peak. Only "controller ignored" or "controller is a multiplier clamped at MAX_BOOST" would give 758+ kW; the multiplier reading is unlikely because the table spans 0 to 3.0 and UP_LIMIT=10000.
- **Filters (my reading, unverified).** FILTER=0.99 (rpm) and 0.9997 (gear) look like per-physics-step smoothing; at 333 Hz that is a time constant of about 0.3 s and about 10 s. If so, the gear factor (0.75 / 0.81 / 0.93 in gears 1-3) relaxes very slowly after shifts. Not tested.
- **COCKPIT_ADJUSTABLE=0.** CSP app BoostByGear (github.com/evangarvin/BoostByGear) says apps can only change the wastegate on cockpit-adjustable turbos. This concerns the Lua API, not ctrl files; I found no source saying ctrl_turbo requires an adjustable turbo.

## 5. Published figures

No published in-game power, torque or top-speed figure for the AC SF70H found (Steam / PS store pages and GTPlanet pack article list the car only; ui_car.json not found online). Real car: Wikipedia "950-1000 hp (708-746 kW)", Ferrari 062 1.6 L V6 turbo, 15000 rpm limit; Ultimate Car Page (via search snippet, not opened) lists 740 bhp engine / 901 bhp combined.

## 6. Cheapest decisive test

Log full-throttle acceleration (speed vs time and rpm) in top gear from about 150 km/h and compare with the two replica variants (`rlsetup/assetto/car_probe/replica.py`, variants `jad` / `ctrl_turbo0`); or read `car.turboBoost` (bar, per the BoostByGear source comment) in a CSP Lua app at full throttle at 8000 and 12000 rpm: about 3.0 vs about 2.0 under (b), about 3.4 at both under (a).

## Sources

- Local: F1MODELL files above; `docs/handoff/AC_CAR_check.md` §1.4.
- Steam "turbo_0 e turbo_1": https://steamcommunity.com/app/244210/discussions/0/5291222404433571994/ (read)
- AC 1.11 changelog: https://bsimracing.com/assetto-corsa-v1-11-changelog-preview (read) and https://www.bsimracing.com/?p=67293 (read)
- CSP Extra turbo options: https://github.com/ac-custom-shaders-patch/acc-extension-config/wiki/Cars-%E2%80%93-Powertrain (via https://github-wiki-see.page/m/ac-custom-shaders-patch/acc-extension-config/wiki/Cars-%E2%80%93-Powertrain, read); https://cup.acstuff.club/docs/csp/cars/extra-turbo-options (read)
- BoostByGear: https://github.com/evangarvin/BoostByGear (README and BoostByGear.lua read)
- Wikipedia Ferrari SF70H: https://en.wikipedia.org/wiki/Ferrari_SF70H (read)
- Not opened (403 / TLS / unsupported), summaries came from search results only: https://www.overtake.gg/threads/how-to-limit-power-in-certain-gear.211333/ ; https://www.overtake.gg/threads/engine-ini-turbo-configuration.174373/ ; https://gtplanet.net/forum/threads/assetto-corsa-ferrari-70th-anniversary-pack-arrives-october-31-on-consoles.364223/page-3 ; https://lr.eu.psf.lt/r/assettocorsa/comments/1e7tavw/i_recently_bought_the_ferrari_car_pack_for_ac_and ; https://www.gtplanet.net/forum/threads/assetto-corsa-news-and-general-discussion.236693/page-245
