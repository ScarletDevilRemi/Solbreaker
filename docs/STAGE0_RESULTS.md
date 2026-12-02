# Stage 0 results

Measured on 1 December 2026 on the development Mac (Apple M4 Pro, 12 cores = 8 performance + 4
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
| 4 | Shading implemented, timed, compared with client screenshots | Implemented and timed. **Screenshot comparison not done**: needs headless-reproducible client shots (see section 4) |
| 5 | Replay aim record confirmed or refuted | **Partly confirmed, partly refuted**: aim point, camera yaw, turret/gun angles confirmed; the "zoom distance" field is refuted (it is camera pitch). Private-server confirmation replay not done (none exists) |

## 1. Headless arena (`solbreaker/rl/arena_factory.py`)

- `build_arena(game, map_key, seed, lineup=None, policy_seats=())` builds a 7v7 Encounter arena with
  no client. Lineup default: a seeded, mirrored Tier X lineup per team (2 mediums, 2 heavies, 1 TD,
  1 light, 1 more medium), each with the stock top modules, the XML default shell portion, no
  equipment or provisions, and the three stock consumables (`berserk`, `largeRepairkit`,
  `largeRecoverkit`) resolved through the game's own loadout code.
- Stock seats are `TrainingBot`s driven by `BotDirector`, as in `run_match`/`run_game` (ported, not
  imported). Policy seats are arena *accounts* (`Player` objects), readied through RPC 135 like a client.
- Limitations found:
  - Accounts take a team's first slots, so policy seats must be a per-team prefix (`(t, 0..k-1)`).
    Any set of seats is possible by reordering the lineup.
  - Stock bots run with the internal module fields (engine, ammo rack, crew...) disabled
    (`BOT_SCENE_FIELDS = None`), as `run_match` does; the factory does the same for every seat so the
    two sides are equal. **Internal module damage is therefore not simulated** in these arenas
    (external modules - tracks, gun, turret ring - are).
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
  cell 144 (12x12 shading grid), lead 45 (9 forward x 5 sideways bins in the target's hull frame, in m/s,
  multiplied by the shell flight time), look 48 (16 yaws x 3 pitches), fire 2, shell 4, consumable 4.
- Rewards per component: `damage_dealt`, `damage_received`, `kills`, `spotting_damage`,
  `capture_points`, `win` (+1/-1; a timeout is -1 for both teams). Spotting damage uses a new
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

## Tests

```
PYTHONPATH=. SOLBREAKER_GAME='/Applications/World of Tanks Blitz.app/Contents/Resources' \
  ../rat/.venv/bin/python -m unittest tests.test_rl_arena_factory tests.test_rl_env \
  tests.test_rl_client_view tests.test_rl_replay_records
```

All pass: 16 tests in 93 s (last run 1 December, after the measurements).
