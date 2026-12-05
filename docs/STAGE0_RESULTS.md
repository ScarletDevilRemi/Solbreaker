# Stage 0 results

Measured on 1 December 2026 (sections 1-6) and 2 December 2026 (section 7, follow-ups) on the development Mac (Apple M4 Pro, 12 cores = 8 performance + 4
efficiency, 24 GB), Python from `../rat/.venv`, native physics libraries built from the same Rust
sources as `feat/player-view-learning`. Spec: [STAGE0.md](STAGE0.md). No training was run.

**The machine was not idle.** Other jobs of the owner's (scope evaluation workers, a single-seat check,
an overnight neural-room run) kept the 1-minute load average between about 4.5 and 12 during every
measurement below. Each table gives the load average at the start of the run. All throughput numbers
are therefore lower bounds for an idle machine, and the scaling curve is flattened by that contention.

## Summary against the acceptance gate

| # | Gate | Status |
|---|------|--------|
| 1 | Env runs through the client input path, client-equivalent observation, parity test passes | **Pass** (`tests/test_rl_env.py`, `tests/test_rl_client_view.py`) |
| 2 | Same seed gives the same game | **Pass**: identical event and final-state hashes for full games across processes and hash seeds |
| 3 | Battles/hour and decisions/hour recorded | **Done** (tables below) |
| 4 | Shading implemented, timed, compared with client screenshots | Implemented and timed; 48x48 raster version matches the ray-cast reference pixel for pixel on 99.9 % of 1.04 M pixels (section 7.2). First client comparison done on one replay frame (section 7.13): 7 of 7 measured hull-side cells agree; the turret top (cupola outside the armour model) and a wall differ. The wall is indestructible map geometry in our collision, not a prop-rule problem (props now follow ballistics exactly, 7.8). More frames needed |
| 5 | Replay aim record confirmed or refuted | **Partly confirmed, partly refuted**: aim point, camera yaw, turret/gun angles confirmed; the "zoom distance" field is refuted (it is camera pitch). Private-server confirmation replay not done (none exists) |

## 1. Headless arena (`solbreaker/rl/arena_factory.py`)

- `build_arena(game, map_key, seed, lineup=None, policy_seats=())` builds a 7v7 Encounter arena with
  no client. Lineup default: a seeded, mirrored Tier X lineup per team (2 mediums, 2 heavies, 1 TD,
  1 light, 1 more medium), each with the stock top modules, the XML default shell portion, the three
  stock consumables (`berserk`, `largeRepairkit`, `largeRecoverkit`) and, since 2 December, standard
  competitive equipment and provisions (section 7.5), all resolved through the game's own loadout code.
- Stock seats are `TrainingBot`s driven by `BotDirector`, as in `run_match`/`run_game` (ported, not
  imported). Policy seats are arena *accounts* (`Player` objects), readied through RPC 135 like a client.
- Limitations found:
  - Accounts take a team's first slots, so policy seats must be a per-team prefix (`(t, 0..k-1)`).
    Any set of seats is possible by reordering the lineup.
  - ~~Stock bots run with the internal module fields disabled; internal module damage not simulated.~~
    Superseded on 2 December: internal modules and crew are on for every seat (section 7.1).
- Setup cost: map resources (terrain, collision scene) 3.3 s once per map per process; each further
  arena 4-6 s (vehicle collision shapes and armor models), see the tables.

### A server bug found on the way

`pybullet.rayTestBatch(..., numThreads=2)` for batches of 128 rays or more **kills the process with
exit status 255** on this Mac (no Python traceback). The arena's world uses that threaded path for
large visibility batches; a random-policy game hit it at step 1124. Reproduced in isolation: 127 rays
fine, 144 rays crash. The factory sets `arena.world._ray_threads = 1`, and shading splits its rays
into chunks of 96. The live server presumably has the same latent crash on macOS.

### Maps

A load sweep built a seeded arena on every key in `map_catalog._SUPPORTED` and ran 600 ticks:
**53 of 57 load and run.** Not loading: `rudniki_01` and `rudniki_02` (fewer than seven spawns per
team), `user_map` and `solbreaker_proving_ground` (private-lab maps, not in the installed catalog).

## 2. Environment (`solbreaker/rl/env.py`)

- `reset(seed, map_key, lineup=None, policy_seats=())` and `step({seat: action})` with 6 ticks
  (10 Hz) per step. Every action is turned into the client RPC bytes and passed through
  `battle.dispatch_input` (control 145, aim point 149, fire 138, select shell 147, consumable 20).
  A test spies on `dispatch_input` and checks that each action head produces its RPC; another checks
  the turret traverses at its own rate after a look action.
- Action heads: drive 9, target 8 (none + 7 enemy slots, masked to currently visible enemies),
  cell 144 (12x12 grid), sub 16 (4x4 inside the cell, added 2 December: the aim point is the centre
  of one pixel of the 48x48 shading), lead 45 (9 forward x 5 sideways bins in the target's hull frame, in m/s,
  multiplied by the shell flight time), look 48 (16 yaws x 3 pitches), fire 2, shell 4, consumable 4.
- Rewards per component (extended 2 December, section 7.4): `damage_dealt`, `damage_received`,
  `kills`, `tracking_assist`, `spotting_assist`, `damage_blocked`, `capture_points`,
  `defense_points`, `win` (+1/-1; a timeout is -1 for both teams). Spotting assist uses a new
  `arena.last_spotters` map (credit only, no gameplay effect).
- `privileged_state()` returns full state for critics; it is a separate call and never part of an
  observation (tested).

## 3. Client-equivalent observation (`solbreaker/rl/client_view.py`)

Implementation (b): reads arena state through the client visibility rules. The parity test
(`tests/test_rl_client_view.py`) formats, for every policy seat and every tick, the exact bytes
`battle.py` would send (`event_messages` per tick, `world_motion_messages` per 30 Hz motion frame),
decodes them, and compares with the view after every step: visible set, positions (1 mm), yaw, time
last seen, health and alive as told to that client, and time each vehicle last fired.

Run: 6 policy seats (3 per side), random actions, 1500 steps (150 s of battle). **No mismatch.**
Coverage: 36 855 hidden-enemy seat-steps, 26 145 visible-enemy seat-steps, 57 re-spot events,
4 deaths, 14 vehicles that fired. One real mismatch was found and fixed while building it: the view
had stamped `fired_at` with the shot's simulation time instead of the tick at which the client
receives it.

## 4. Sniper-view shading (`solbreaker/rl/shading.py`)

*Stage 0 version, kept as the reference. The env now uses the 48x48 raster shader of section 7.2.*

- 12x12 grid on a plane through the target centre, perpendicular to the gun's line of sight, sized
  to the projection of the target's hull and turret collision boxes. Per cell: the server armor model
  (`ArmorModel.intersections`) and `resolve_shell` with nominal (midpoint) rolls for the selected
  shell. Classes: penetrable, HE splash only (`ArmorModel.blast` damage > 0), not penetrable,
  occluded (terrain/props via the world's ray test, or another vehicle's armor), plus a fifth class
  **miss** for cells outside the silhouette (a box grid always has empty corners).
- Tyler's clarification (1 Dec): his own client setting is the "basic" one (penetrable = normal,
  not penetrable = red, HE splash = yellow); the alternative "green" setting marks penetrable areas
  green and shows spaced armor differently. The grid's classes are the same information as the basic
  setting, so both are covered; how spaced armor without a hit box behind it appears is a client
  rendering question the server model does not settle.
- Cache: per (shooter, target), reused while the line of sight in the target's frame and its turret/gun
  angles move under 1.5 degrees and range changes under 2 %.

Cost (random policy, 7 seats, 1200 steps, rudniki):

| Measure | Value |
|---|---|
| Grids computed / reused from cache | 2305 / 2063 |
| Mean cost per computed grid | ~54 ms |
| AP/APCR grid | ~10-30 ms |
| HE grid (after per-plate blast memo; ~160-240 ms before) | ~60-90 ms |
| Share of env wall time | 125.8 s of 141.5 s = **89 %** |

The random policy is the worst case (it picks a new target and cell almost every step, which defeats
the cache). It nonetheless dominates the env's cost; see section 6.

**Not done: comparison with client screenshots.** The screenshot Tyler sent is from a replay (FV215b
behind a wall). Reproducing it needs the exact shooter gun position and target pose; those are in
the replay (0x0A poses and 0x27 aim), so it is feasible as a stage 1 task: place the two vehicles
from the replay records in a headless arena and render the grid over the same view. It was not done
here.

## 5. Replay aim records (`solbreaker/rl/replay_records.py`)

All parsing is in memory from the ZIP archives; the replays were only read.

- **535 / 535 replays parse** (384 version 11.22.0, 151 version 11.22.0_apple). Every one has 0x27
  records, median 59.9 Hz (p10 58.3, p90 88.4).
- Recorder's own vehicle id identified in all 535 (from the Avatar cell snapshot); in 532 it is also
  the shooter whose shells best follow the 0x27 point.
- Hypothesis `(camera angle, zoom distance, aim x, aim y, aim z, angle a, angle b)`:

| Field | Hypothesis | Measured meaning | Evidence |
|---|---|---|---|
| 0 | camera angle | **camera yaw, world, degrees** | vs bearing hull→aim point: median 0.38°, p90 1.23° |
| 1 | zoom distance | **refuted: camera pitch, degrees, down positive** | continuous -18..44, smooth; ≥ gun-sight depression in 99.8 % of samples and within 1° in 26 %; correlation with log aim distance -0.58; 15.0 before battle |
| 2-4 | aim point | **confirmed: aim world point** | own shells leave toward it: per-shot median 0.214°, p90 1.63° (6696 own shots); other vehicles' shells median 54.8° |
| 5 | angle a | **turret yaw relative to hull, radians** | median 0.21° from the shot's yaw at fire |
| 6 | angle b | **gun pitch relative to hull, radians, negative up** | median 0.91° from the shot's pitch after adding hull pitch |

Per replay, the own launch error median is 0.226° (p90 0.564°, max 4.8°; 3 replays above 2°).

What is recoverable for imitation data, per own shot:

| Quantity | Recoverable? | Accuracy |
|---|---|---|
| Fire time | Yes | exact (projectile tracer, avatar method 29) |
| Aim point | Yes | within dispersion (above) |
| Target | Mostly | aim point within 10 m of a known vehicle for 91.7 % of own shots (6142 / 6696) |
| Aim point on the target hull | Yes, where the target is found | offset (right, up, forward) median [-0.02, 1.25, 1.06] m; abs p50 [0.9, 1.26, 1.82] m. Limited by 10 Hz target poses |
| Lead | **No, not reliably** | forward offset vs target speed x flight time: correlation -0.40, slope -0.93; sideways ~0. The 10 Hz pose records and 60 Hz aim records are not time-aligned well enough |
| Zoom state | **No** | not recorded; field 1 is camera pitch. Tyler agrees zoom does not matter for a bot |

**Not done: confirmation with a private-server replay with known actions.** Tyler is not aware of any
such replay.

## 6. Measurements

Methods: `python -m solbreaker.rl.benchmark` (in the repo). Each game is a separate subprocess
(`SOLBREAKER_SIM_WORKERS=0`, `PYTHONHASHSEED=0`); `multiprocessing` could not be used because the
system's POSIX semaphores were exhausted by other jobs (`ENOSPC` on `Lock()`). Wall time is the
outer wall clock for all games of a row; ticks/s per process excludes setup. Memory is each
process's peak RSS (`ru_maxrss`). Map: rudniki. A battle is 7 minutes = 25 200 ticks.

### (i) All-stock games (full games)

Seeds 100+i, one full game per worker, all workers started together.

| Workers | Load at start | Wall (s) | Games | Aggregate ticks/s | Ticks/s per process | Setup (s) | Peak RSS (MB) | **Battles/hour** |
|---|---|---|---|---|---|---|---|---|
| 1 | 4.9 | 42.3 | 1 | 596 | 724 | 4.0 | 721 | **85** |
| 4 | 4.5 | 49.8 | 4 | 2025 | 647 | 4.5 | 642 | **289** |
| 8 | 6.1 | 65.0 | 8 | 3021 | 500 | 6.3 | 430 | **443** |
| 10 | 11.9 | 65.1 | 10 | 3706 | 496 | 6.2 | 409 | **553** |

Battles/hour = games / wall x 3600 (setup included). One process runs a 7-minute battle about
8-12x faster than real time. Peak RSS falls at 8-10 workers because macOS compresses memory under
pressure; ~720 MB is the uncompressed size of one process.

**Stock bots mostly do not finish games.** 13 of the 15 distinct seeds above ended at the 7-minute
timeout (draw); 2 ended by elimination (team 1 both times). Earlier, seed 1 on rudniki also timed out.


### (ii) Seven random-policy seats through the env (shading on)

Seeds 200+i, team 1 = 7 policy seats with uniformly random legal actions, team 2 = stock bots;
each game capped at **6000 ticks (100 s of battle, 1000 env steps)** to keep the run bounded, so
battles/hour is extrapolated to a full 25 200-tick battle (a lower bound on battles/hour, since real
games can end earlier).

| Workers | Load at start | Wall (s) | Aggregate ticks/s | Ticks/s per process | Setup (s) | Peak RSS (MB) | Battles/hour (extrapolated) | **Decisions/hour** |
|---|---|---|---|---|---|---|---|---|
| 1 | 9.3 | 55.7 | 108 | 124 | 6.9 | 733 | 15 | **0.45 M** |
| 4 | 6.1 | 63.6 | 378 | 123 | 6.9 | 780 | 54 | **1.59 M** |
| 8 | 6.1 | 76.9 | 624 | 104 | 8.8 | 484 | 89 | **2.62 M** |
| 10 | 9.2 | 83.4 | 719 | 94 | 9.9 | 411 | 103 | **3.02 M** |

Decisions/hour = aggregate ticks/s / 6 x 7 seats x 3600 (one decision per seat per step).

Where an env step's time goes (single worker, seed 200, 1000 steps, 48.4 s): arena ticks 10.0 s
(21 %), observation 38.0 s (79 %), of which shading **36.8 s (76 % of the step)**: 2077 grids computed
(17.7 ms each on average), 1498 reused from cache. A later-game run (1200 steps from the start of a
120 s battle with more contact) measured ~54 ms per computed grid and 89 % of the step.

Without shading the env would run at roughly the arena's own speed (~500-700 ticks/s per process),
about 4-5x faster. Options for stage 1: shade only when the policy actually changes target or the
cache misses (already done), coarsen the grid for distant targets, or move `_classify` to the native
armor library.


### Determinism

- Same seed, same game: seed 7, 3600 ticks, identical event-log and final-state hashes twice in one
  process and in two processes with `PYTHONHASHSEED` 1 and 999.
- Full games: in the stock scaling run seeds 100-109 were each played in 1-4 different processes
  (different worker counts and load); every seed gave one event hash and one state hash.
- Env with policy seats: in the random-policy run seeds 200-209 (1000 steps each, random actions drawn
  from a seeded generator) were each played in 1-4 processes; again one event and one state hash per seed.
- The event hash covers every arena event (tick, kind, actor, target, data, rendered without memory
  addresses); the state hash covers every vehicle's pose, health, ammo and reload, and the capture state.

### Fairness (stock vs stock)

Method: `benchmark fairness --workers 10 --games 400 --budget 1500`, maps rotated rudniki, fort,
desert_train, himmelsdorf, seeds 5000+. Both teams are stock bots with the **same mirrored lineup**,
so the only asymmetry between team 1 and team 2 is the spawn side; swapping sides with identical
lineups and bots is the same game, so no separate swapped replay was run.

**400 games did not fit in the time bound.** In 25 minutes (1500 s, 10 workers, machine load rising
from ~9 to ~114 because the owner's other jobs started more workers) **159 games finished**; the
remaining 241 were not run. Median 84 s per game including setup, median 321 ticks/s per process.
At the stock rate measured above (553 battles/hour at 10 workers on a less loaded machine) the full
400 would take about 45 minutes.

| Map | Games | Team 1 wins | Team 2 wins | Draws (timeout) |
|---|---|---|---|---|
| rudniki | 40 | 4 | 1 | 35 |
| fort | 40 | 5 | 17 | 18 |
| desert_train | 40 | 3 (capture) | 0 | 37 |
| himmelsdorf | 39 | 1 | 6 | 32 |
| **All** | **159** | **13** | **24** | **122** |

- Team 1 share of decided games: 13 / 37 = **35 %** (two-sided binomial p ≈ 0.10, not significant).
- Without fort: 8 / 15 = 53 %. **Fort favours team 2's spawn**: 17 / 22 decided games (p ≈ 0.02).
- **77 % of stock-vs-stock games are 7-minute timeout draws.** Stock bots rarely finish a game. Since a
  timeout is scored as a loss for both teams, the win/loss signal against stock bots will be sparse;
  damage and capture components carry most of the signal early in training.


### Mechanics spot checks

Comparison with the client was **not possible** here (no client-controlled scenario). What the server
code does, checked by reading it:

| Mechanic | Server behaviour |
|---|---|
| Spotting linger | 10 s (`SPOT_RETENTION`); proximity spotting 50 m; shot concealment lost for 5 s |
| 445 m cap | applied in `_update_mad_spotting` |
| Ricochet / overmatch | shell ricochet angle from the shell table; overmatch if caliber > 3 x thickness; normalization bonus x1.4·caliber/(2·thickness) when caliber > 2 x thickness |
| Capture reset on damage | `_reset_base_capture` on damage and module hits |
| Module damage/repair | external modules only in these arenas (see section 1) |

These need a client-side test (for example a scripted private-server session with the client) to be
"checked against the client".

## 7. Follow-ups (2 December 2026)

Done after the stage 0 review. The machine was again shared: load average 3-33 during these
runs (stated per measurement where it matters).

### 7.1 Internal module and crew damage on every seat (`solbreaker/rl/module_volumes.py`)

- The server already had the code (engines, ammo racks, fuel tanks, crews, fires; shells traced
  10 calibres past the penetration point through `PreparedInternalGeometry.volume_segment`). It
  needs internal geometry, and **the installed game has none**: the collision scenes contain only
  hull, turret and gun meshes. The vehicle XML has the rest (module HP, e.g. IS-7 ammo bay 210 HP,
  fire chances, `minFireStartingDamage` 21, crew lists, repair values).
- Chosen option (b): `AuthoredVolumes` builds boxes by layout convention (engine rear, fuel tanks
  beside it, ammunition under the turret ring, driver front left, turret crew around the gun) from
  the hull/turret bounds. Every manifest is a `local_authored` document whose provenance carries
  the notice "APPROXIMATION, not game data". HP, chances, crew and repair are the real XML values.
  `ManifestVolumes` loads externally prepared manifests (for example viewer data) through the
  server's own loader, so better geometry drops in without code changes. Chance-only damage (c) was
  not built.
- Also local approximations, labelled in code: the fire burn curve (not in the game data; 8 s,
  2 % HP/s decaying), and the commander rule (an injured commander halves view range). The radio
  operator cannot be damaged: the game data gives that crew member no hit material.
- On for every seat, stock bots included. Fort seed 5001, one stock game: 64 shells traced into
  modules, ammo rack hit 2, fuel 1, engine 1, crew hit 2, tracking assist events present.
- Client side: module and crew state reach the view exactly as on the wire (properties 7/8/9 to
  every observer, own crew injuries via Avatar method 16). **Possible mismatch to check against
  the live client:** `battle.py` sends module/fire state of *unspotted* enemies to every client.

### 7.2 48x48 raster shading (`solbreaker/rl/shading_raster.py`)

Method: every shading ray starts at the shooter's gun, so a pixel hits a triangle exactly when the
pixel centre lies inside the triangle's perspective projection. Front-facing armour triangles (the
same set `ArmorModel.intersections` reports) are projected once, each pixel's surface stack is
sorted by distance, and a vectorised copy of `resolve_ap` / `resolve_heat` / `resolve_he` (nominal
rolls, external parts counted once per part *name*, as in the resolvers) runs over all pixels at
once. Occlusion: terrain and map geometry by world ray test (adaptive: even pixels first, odd
pixels cast only where their neighbours disagree); other vehicles and wrecks by rasterizing them
too. HE splash is `ArmorModel.blast` once per (target type, shell, struck plate), remembered per
process. Cache per (shooter, target, resolution): reused while relative geometry moves less than
1 degree at 48x48 (4 degrees at 12x12) and range less than 2 %.

**Agreement with the ray-cast shader at the same 48x48 pixel centres** (3 maps, 6 times per
game, 25 random shooter/target pairs each = 450 grids; random shell of the shooter; turret yaw
randomised in half the cases; 186 of the 450 had visible armour):

| | Value |
|---|---|
| Pixels compared | 1 036 800 |
| Identical | **99.86 %** (1427 differ); 372 of 450 grids identical |
| AP / APCR / HEAT agreement | 99.97 % / 99.98 % / 99.99 % |
| HE agreement | 99.64 %: 1115 pixels HE-splash vs not-penetrable, from remembering splash per plate across grids (the ray-cast shader remembers it per grid) |
| Occlusion | 307 pixels, from the adaptive occlusion sampling (with `adaptive=False` the unit-test grids are identical); 5 other pixels |

One real difference found during the check was fixed: duplicate part names (two
`chassis_track_L` meshes on the Maus) must count as one external part, as the resolvers do.

**Smallest weak spot preserved.** Heavy targets near 400 m, turret facing the shooter, occlusion off
(geometry only), all shells of the shooter, 48x48 compared with 12x12:

| Target, shooter, shell, range | Pixel | Penetrable at 48x48 | 12x12 sees it? |
|---|---|---|---|
| Maus, E-100 HEAT 334 mm, 400 m | 12 cm | turret strips 0.73 x 0.07 m (6 px) and 0.85 x 0.07 m (7 px); lower hull 107 px | turret strips **no**, hull yes |
| E-100, Maus AP 250 mm, 401 m | 10 cm | hull spots 0.21 x 0.10 m (3 px), 1.24 x 0.05 m (12 px, hull/turret seam) | **no** |
| E-100, Maus APCR 311 mm, 401 m | 10 cm | turret band 2.4 x 0.15 m (57 px) | yes |
| E-100, Maus AP, 398 m | 13 cm | hull spot 0.27 x 0.05 m (2 px) | **no** |

So 2-3 pixel weak spots (about 20 x 10 cm) survive at 400 m; on the 450-grid sample, 171 of 387
penetrable regions were not seen at all by the 12x12 grid. Raster and ray-cast agreed on every one
of these grids (100 %).

**Cost per computed grid** (verification run, load ~3-10): AP 4.5 ms median (p90 12.6), APCR 5.1,
HEAT 4.4, versus 16.6-17.8 ms for the old 12x12 ray-cast and 264-297 ms for ray-casting 48x48. HE
53 ms median while the splash memo is cold (each new plate costs one 10-15 ms `blast`); it falls to
the AP cost once the plates of a lineup are known.

**Share of step time** (single env, 7 random-policy seats, rudniki seed 200, 1000 steps, load 3-7):

| Configuration | Wall | Arena ticks | Shading (target) | Per-enemy shading | **Shading share** |
|---|---|---|---|---|---|
| Stage 0, 12x12 ray-cast | 48.4 s | 10.0 s | 36.8 s | - | 76 % |
| 48x48 raster, first game in a process | 23.8 s | 11.1 s | 7.3 s | 3.1 s | 44 % |
| 48x48 raster, splash memo warm | 20.7 s | 11.0 s | 5.6 s | 1.9 s | **36 %** |
| same, target held for 20 steps | 21.7 s | 11.3 s | 5.2 s | 2.8 s | 37 % |
| same, fine shading reused for 3 steps, target held | 18.3 s | 11.3 s | 2.4 s | 2.2 s | 25 % |
| no shading | 15.0 s | 12.5 s | - | - | 0 % |

**The 15 % target is not met.** The rasterizer gives 16x the pixels for about a fifth of the cost
per step, but every grid still costs ~2 ms of numpy and ray-test overhead, and random targets and
moving turrets defeat the 1-degree cache. Remaining options: a native (Rust) port of the raster and
resolver, which already exists for single rays in `armor_native`; reusing a grid for 2-3 steps
(`env.FINE_SHADING_PERIOD`, default 1 = always fresh, measured above); or a looser cache.

### 7.3 Aim precision and target switching (`solbreaker/rl/env.py`)

- New action head `sub` (16): a 4x4 sub-cell inside the 12x12 `cell`. The aim point is the centre of
  one pixel of the same 48x48 grid the policy observes in `obs['shading']` (5 x 48 x 48), so the
  policy can aim at every pixel it can see. Tested: the 16 sub-cell points average to the cell centre.
- Target switching: `obs['enemy_shading']` (7 x 5 x 12 x 12) gives a coarse shading of every visible
  enemy, refreshed every 5 steps (immediately for a newly visible enemy). Cost: 1.9-3.1 s of the
  20.7-23.8 s above (9-13 % of step time); refreshing every step instead cost about 23 %. Without it,
  switching target costs one step before the new target's fine shading is observed.

### 7.4 Reward components (`solbreaker/rl/env.py`)

Per tank and step, as deltas of the server's own battle tally: `damage_dealt` (tally `damage`),
`damage_received`, `kills`, `tracking_assist` (`assisted_damage`: damage to a target while its
track is broken by me), `damage_blocked`, `capture_points`, `defense_points`, plus
`spotting_assist` (damage to an enemy I was spotting, from `arena.last_spotters`; the server has no
spotting assist of its own) and `win`. `info['tally']` has the cumulative tally for all 14 tanks.
Tested: over 1500 random steps (7 seats, seed 41) the summed components equal the tally (damage
10 089 dealt = received, 4 kills, 731 tracking assist, 645 blocked, 7 068 spotting assist).
Capture points appear in a stock desert_train game (99), defense points in fort (88.4).

### 7.5 Tier X equipment and provisions (`solbreaker/rl/arena_factory.py`)

All lineup tanks share the game's 9-slot equipment preset. Every seat gets the standard competitive
choice per slot: rammer, improved battle compartment, coated optics (camouflage net for TDs),
enhanced aim drives, high-quality assembly, improved controls, aiming stabilizer, toolbox, perfect
equipment; provisions: the nation's food, improved fuel, safety set (its effect is not modelled by
the server). Applied through the game's own `apply_definition` / `resolve_loadout`. Example: IS-7
HP 2550 -> 2678, reload 12.4 -> 10.8 s.

### 7.6 Map layers in the local terrain view (`solbreaker/rl/map_raster.py`)

From the client's own map files, 2 m cells: terrain height, hard cover height above terrain
(buildings, rocks, walls, intact destructibles), foliage, water depth, and blocked (outside the map,
water deeper than 1.2 m, slope over 35 degrees, cover over 1 m). The egocentric local terrain is now
5 x 32 x 32 and the coarse map 10 channels. Build time per map 0.1-0.22 s; rudniki: 23.6 % blocked,
7.3 % with cover over 1.5 m. Destroyed props are not removed from the layers yet.

### 7.7 Enemy gun direction and ally reload

- Each visible enemy's gun direction relative to the line to me (sin, cos), from the gun angle in the
  motion property the client receives (property 2), checked against the wire in the parity test.
- **Where ally reload appears in the client:** `battle.allied_reload_message` sends
  `UpdateArena` 15 (RELOAD_TIME, rows of vehicle id, state, time left, clip left), which the team panel
  and the vehicle markers display. Allies only (`_can_view_reload`); enemy reload is sent only in
  Uprising mode with the ENEMY_RELOAD ability. Tested: changing an enemy's reload leaves the
  observation bit-identical; changing an ally's changes it.

### 7.8 Wrecks and destructible props (`tests/test_rl_obstacles.py`)

Live rules (confirmed by the owner): a wreck's armour, spaced armour and gun absorb any shell; AP and
APCR pass through destructible props and destroy them, HE and HEAT detonate on them. Tested by
firing exact, dispersion-free shells through the server path.

- Before the fix, a shell through a wreck's hull or turret already stopped there, but a wreck's gun,
  tracks and spaced armour acted as on a live tank: APCR through a wreck's gun went on and hit a live
  tank 27 m out. **Fixed** in `ballistics.advance` (`WRECKS_ABSORB_SHELLS`): any contact with a wreck
  ends the shell there, not penetrated, no module or crew hits. HE still detonates there and splashes
  live tanks nearby (`Arena.WRECK_HE_SPLASH`; live rule confirmed by the owner, rare in practice).
  Tested: M48A1 HE on a wreck 15 m out damages a Leopard 1 parked beside the wreck; with the switch
  off the same shot does nothing to it.
- Props already matched: APCR through 8 cars and walls on himmelsdorf destroyed each and hit the tank
  10 m behind (keeping 95 % penetration per prop); HE and HEAT detonated on the prop.
- Shading follows the same rules: wrecks block, AP/APCR see through props with the 95 % factor, HE and
  HEAT are blocked by them. Simplification: a live tank's gun or tracks in front of the target also
  block in the shading (the simulator lets AP through them).
- **Shading uses the props' current state and no longer caps the count** (2 December, overnight).
  `shading.static_occlusion` now (a) counts distinct props, not collision bodies: a prop is several
  bodies and the first contact destroys all of them in `ballistics.advance`, so the old count
  inflated multi-body walls; (b) has no "more than six props = blocked" rule (ballistics has none;
  each prop just costs 5 % penetration); (c) relies on `World.destroy` removing a broken prop's
  bodies, so a broken prop stops nothing for any shell. New test
  `PropTests.test_shading_uses_the_current_broken_state_of_props`: on a single-prop line HE is
  blocked while the prop stands; after `world.destroy` AP and HE both see through with 0 props
  counted.

### 7.9 Determinism and parity after these changes

- Stock fort seed 5001 (18 994 ticks, capture) in two processes with `PYTHONHASHSEED` 1 and 999:
  identical event (06a8ede2df6dae08) and state hashes; random-policy rudniki seed 200 (6000 ticks):
  identical (6b6cfb507d9a7819). Before the wreck fix, stock fort seed 7 (25 200 ticks) was also
  identical across the two hash seeds.
- Parity test (6 seats, 1500 steps, now also decoding module, crew, fire and gun fields): no
  mismatch. Coverage 37 854 hidden-enemy and 25 146 visible-enemy seat-steps, 45 re-spots, 4 deaths,
  14 vehicles fired, 24 390 module-state checks; crew injury is covered by its own test.

### 7.10 Fairness with modules and equipment

`benchmark fairness --workers 10`, maps rotated rudniki, fort, desert_train, himmelsdorf, seeds
9000+; two batches, 1750 s + 1250 s (about 50 minutes, approved). **217 of 400 games finished**:
the machine's load was 15-33 from other jobs, median 117 s per game, 234 ticks/s per process.

| Map | Games | Team 1 | Team 2 | Draws |
|---|---|---|---|---|
| rudniki | 55 | 4 | 0 | 51 |
| fort | 54 | 15 | 17 | 22 |
| desert_train | 54 | 9 | 3 | 42 |
| himmelsdorf | 54 | 6 | 3 | 45 |
| **All** | **217** | **34** | **23** | **160** |

- Team 1 share of decided games: 34 / 57 = **60 %** (two-sided binomial p = 0.19, not significant).
  No map is significant on its own; fort, 5-17 for team 2 before (p = 0.02), is now 15-17.
- Endings: 160 timeouts (74 %), 47 eliminations, 10 captures. Stock bots still mostly draw.
- **Done.** The owner accepted the 217 games as sufficient to show there is no side bias
  (2 December 2026); the remaining 183 of the planned 400 will not be run.

### 7.11 Damage to a hidden enemy stays hidden

Live rule (owner): a player does not learn that they damaged an enemy they cannot see. `battle.py`
already hid the HP change and the hit feedback for an enemy concealed from the receiving team; module,
crew and fire state (Vehicle properties 7-9) still went to every client, so a blind hit that set an
unseen tank on fire or broke its tracks showed on that enemy's card. Changed:

- `Arena.emit` tags `module_state` and `state_modifiers` events with `hidden_from_team` at emit time
  (as for `health` and `feedback`); `battle.py` does not send them to the clients of that team. The
  owner still gets their own module, crew and fire messages.
- The shooter's cumulative damage-dealt and assisted-damage counters (Avatar properties 10 and 12)
  are not updated for a non-lethal hit on a hidden enemy; the next visible update carries the total.
  A lethal hit is public (kill feed) and is reported as before.
- When the enemy is spotted again, the `mad_cloak` reveal event carries a fresh module and modifier
  snapshot next to the HP refresh it already had, so the client catches up.
- `ClientView` applies the same rules. New parity test
  (`test_hidden_enemy_module_damage_and_fire_change_nothing_until_revealed`): an unspotted enemy's
  engine is destroyed and it catches fire; the whole observation is unchanged and the view equals the
  decoded wire; on reveal both show the destroyed engine and the fire; after that a visible change
  (fire out) reaches both. The test fails on the previous code.
- Checked and unchanged: `module_hit` events are not sent to any client; the incoming-hit message
  only goes to the victim.
- Determinism after the change: stock fort 5001 and random rudniki 200 are identical across
  `PYTHONHASHSEED` 1 and 999. The state hashes are unchanged from 7.9 (a418bc5170fa4594,
  178996500a7be53a), so game outcomes are unaffected; the event hashes changed (1c6e3d421db6960d,
  b580ec892247f7dc) only because events now carry the new `hidden_from_team` tags and reveal
  snapshots.
- Still open: a reconnect or practice respawn snapshot sends live HP and module
  state of every vehicle, concealed ones included (not used by the RL path).

### 7.12 Throughput under an 80 % CPU cap

Every launcher in `solbreaker.rl.benchmark` (and later training) now takes `--cpu-fraction`
(default 0.8): at most floor(0.8 x 12 logical cores) = **9 worker processes**, each limited to one
compute thread (`OMP`/`MKL`/`OpenBLAS`/`vecLib`/`numexpr` threads = 1, torch intra/inter-op threads
= 1, the server's simulation helper threads off) and started at `nice` 10 so interactive apps win.
A requested worker count above the cap is reduced, with a note on stderr. The GPU is not used yet. The plan for when a learner uses it: the
same fraction applies, with one learner process counted as one of the 9 CPU slots and its batches
sized so it does not hold the GPU continuously (macOS has no hard GPU quota, so this is enforced by
pacing, and measured the same way). The command below, which runs
whenever wanted, reports battles/hour, decisions/hour, the step-time split and the CPU actually
used:

```
python -m solbreaker.rl.benchmark throughput --game "$G" --minutes 12 [--output run.json]
```

It runs the full env (7 random-policy seats against 7 stock bots, internal modules, Tier X
equipment and provisions, 48x48 shading and enemy shading at the defaults) on rudniki, fort,
desert_train and himmelsdorf in rotation; each worker plays whole battles back to back until the
deadline. Run on 2 December 2026, machine otherwise quiet (load 3.0 at start):

| Quantity | Value |
|---|---|
| Workers / wall time | 9 / 733 s |
| Games (47 finished, 9 cut at the deadline) | 56 |
| Aggregate ticks/s (per worker 95-280, median ~150) | **1083** |
| Battles/hour (full 7-minute equivalents; real games often end sooner: 47 finished in 12 min) | **155** |
| Decisions/hour (7 seats, 10 Hz) | **4.55 M** |
| Step time: arena ticks / observation (of which shading / enemy shading) / input | 53 % / 45 % (24 % / 10 %) / 1.5 % |
| CPU used by the benchmark processes, mean over the run | **71.5 %** of all cores |
| Whole-machine CPU, sampled every 10 s: mean / max | 78 % / 91 % |
| Peak resident memory per worker | 0.7-2.1 GB, growing over successive games |

- The cap held: the benchmark itself used 71.5 % of the machine. The whole-machine samples include
  my own single-process replay rebuild (section 7.13), which ran during part of the run, and other
  apps; the 91 % peak was one 10-s sample.
- Shading is now 34 % of the step (24 % own + 10 % enemy), down from 76 % in section 6 but still above
  the 15 % target.
- **Memory grows per worker** across games; the 9 workers' peaks add up to 11.5 GB. On a 24 GB
  machine that is too much for "still usable for light work" in long runs.

**Memory fix and rerun.** Profiling one himmelsdorf game showed two parts: building the map raster
allocated ~800 MB of temporaries at once (`MapRaster._cover` over all triangles), and a process keeps
~0.3 GB more after each game (allocator retention; a second game in the same process peaks ~1.3 GB
instead of ~1.05 GB). Fixes: `_cover` now works in chunks of 20 000 triangles (identical layers,
checked on himmelsdorf), and the throughput pool starts a fresh process per game
(`--games-per-worker`, default 1), sampling total and per-process memory every 10 s. Rerun of the
same 12-minute command, 2 December 02:40-02:52:

| Quantity | First run | Recycled workers |
|---|---|---|
| Workers / processes started | 9 / 9 | 9 / 49 |
| Games (finished in the window) | 56 (47) | 49 (43) |
| Aggregate ticks/s | 1083 | 968 |
| Battles/hour | 155 | 138 |
| Decisions/hour | 4.55 M | **4.07 M** |
| Benchmark CPU / whole machine mean / max | 71.5 % / 78 % / 91 % | 70.6 % / 78 % / 89 % |
| Peak memory per worker | 0.7-2.1 GB | **1.26 GB** |
| Total memory of all workers, mean / max | (11.5 GB sum of peaks) | 3.9 GB / **5.1 GB** |

Total memory stays under ~5 GB. The cost is ~11 % of throughput: about 15 s of arena build per
process that was previously amortized (map resources are no longer shared across games in one
process), plus my own unit tests running for ~20 s during the window. Step split unchanged (ticks
52 %, observation 46 %, of which shading 25 % and enemy shading 11 %).

### 7.13 Shading against the client's armour highlight (first pass, no screen control)

The client frames are the ones GPT captured from the stock 11.22 Mac client
(`../rat/runtime/tank-aware/replay-palette-pair/`, `basic.jpg` and `green-06.jpg`): replay
`a2296c10…wotbreplay` (savanna), recorder T-22 SR, playback 1:23, 147 m.

- **The target is a 121B, not the FV215b.** The red-outlined tank behind the wall carries the
  nameplate "121B / A13R, 1850/1850" (above the building). The "FV215b 183 Starburst / Roger_342"
  plate lower down belongs to a tank 320 m away on almost the same line of sight. The replay agrees:
  at record time 88.4-89.4 s (playback 1:23 = record time - 5.36 s) the 121B (entity 136610780) is
  parked 147-148 m from the recorder and the recorded aim point is on it; the FV215b is 320-330 m
  away and driving.
- **Rebuild** (`python -m solbreaker.rl.replay_scene`, new): both hulls at their 0x0A position and
  yaw/pitch/roll, the T-22 SR's turret and gun at the 0x27 angles, the 121B's turret from its packed
  property-2 angles, standard AP (HUD slot 1), 48x48 raster shading. The rebuilt gun points at the
  recorded aim point within 0.02°, range 147.5 m (client shows 147 m).
- **Projection into the client frame:** pinhole camera at the gun looking at the aim point; one
  fitted parameter (focal length 18 100 px, i.e. an 8.1° horizontal field of view at 2560 px) from
  the width of the client's red outline. The residual offset is 0.26° horizontally and 0.07°
  vertically at t = 88.9 s (0.10°/0.05° at 88.6 s).
- **Agreement:** of the 8 cells where the client's "Shoot at green" tint was measured as reliably
  green, **7 of 7 on the hull side are penetrable in our shading**, at all three rebuilt times (88.6,
  88.9, 89.2 s). The eighth, on the turret top, falls outside our silhouette: the client's outline
  rises about 0.9 m above our armour model's top there (probably the commander's cupola and machine gun, which are
  in the visual model, not in the armour model). The visible turret face is red in the client's
  Basic view and 54 of the 58 visible turret pixels are not penetrable in ours.
- **Disagreement:** the brick wall. Ours marks the whole left half of the tank occluded, including
  the turret's left side, which the client shows above the wall. The first write-up blamed the
  destructible pieces and the six-prop rule; that was wrong. Rerun after the prop fix (section 7.8),
  with the wall as it is in our map and with every destructible prop on the line of fire broken
  first (`replay_scene --break-props-on-line`; the replay does not say which props were broken): only
  **3 destructible props** cross the target's grid, and breaking them changes 2-3 pixels, not the
  occlusion (564 of 2304 pixels at 88.9 s either way). The occluding surface is indestructible map
  geometry (439 pixels) and terrain (125 pixels) about 133 m out, 14 m in front of the 121B. So the
  difference is in the static collision geometry (our map mesh there is higher or wider than what
  the client draws), not in the prop rules. Not resolved tonight; next step is to locate the mesh
  piece and compare it with the client's model of that wall.
- Not tested yet: HE, the colorblind/other legends, chase view, other ranges and tanks. One frame of
  one encounter is evidence for the geometry and the hull-side call, not a validation of the whole
  shading.

Figure: [docs/images/stage0-shading-vs-client.png](images/stage0-shading-vs-client.png) (client Basic,
client Shoot at green, our shading projected into the same frame, our grid). Full outputs (per-time
overlays, grids, JSON) are written to `runtime/replay-scene/` by:

```
python -m solbreaker.rl.replay_scene --game "$G" \
  --replay ~/Downloads/'training replays'/a2296c10314808e43a1087a57865abc3.wotbreplay \
  --time 88.6 88.9 89.2 --shooter ussr/R120_T22SR --target china/Ch25_121_mod_1971B \
  --target-entity 136610780 --map savanna \
  --screenshot ../rat/runtime/tank-aware/replay-palette-pair/basic.jpg --outline-region 500 515 1500 950 \
  --reference-cells ../rat/runtime/tank-aware/replay-palette-pair/reference.json \
  --out runtime/replay-scene/t22-121b-savanna
```

## Tests

```
PYTHONPATH=. SOLBREAKER_GAME='/Applications/World of Tanks Blitz.app/Contents/Resources' \
  ../rat/.venv/bin/python -m unittest tests.test_rl_arena_factory tests.test_rl_env \
  tests.test_rl_client_view tests.test_rl_rewards tests.test_rl_modules tests.test_rl_obstacles \
  tests.test_rl_replay_records tests.test_static_visibility tests.test_rl_policy
```

After the prop-shading change (7.8) and the memory fix (7.12), 2 December overnight, with
`tests.test_rl_policy` added to the list: all 65 pass (359 s, machine busy); parity coverage
unchanged (36 633 hidden-enemy and 26 367 visible-enemy seat-steps, 45 re-spots, no mismatch).

Earlier: after the hidden-damage change (7.11) and the wreck splash test: all 55 pass (RL suites plus
`test_static_visibility`, 209 s); parity coverage 36 633 hidden-enemy and 26 367 visible-enemy
seat-steps, 45 re-spots, no mismatch. `test_mad_games`, `test_sandbox` and `test_uprising`, which also
use these `battle.py` paths, pass (119 tests).

Earlier runs:

All 32 pass (534 s under load, 2 December, after the wreck fix); the env, client view and reward
tests were run again after the last env change (14 tests, OK). The ballistics-related repo tests
(`test_ballistics`, `test_missiles`, `test_sandbox`, `test_mad_games`, `test_uprising`,
`test_static_visibility`, `test_proving_ground_rules`) pass. `tests.test_time_stop` exits the process
with status 255 both before and after this change (the threaded pybullet ray crash of section 1, not
investigated further).
