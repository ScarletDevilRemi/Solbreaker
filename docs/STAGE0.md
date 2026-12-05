# Stage 0: client-equivalent environment and measurements

Stage 0 builds and measures the environment that later training will use. It runs **no training**.
The design it implements is the proposal "Solbreaker superhuman bot: design and training proposal"
(Claude Doc, December 2026). The sections below are the working spec.

## Ground rules

- **I/O parity.** A policy seat may receive only what a game client connected to the live server would
  receive, and may send only what such a client can send. Client-local computations from installed data
  (map geometry, armor models, tank statistics, sniper-view shading) are allowed. Enemy reload timers,
  unspotted positions and hidden equipment are never in the actor's observation.
- **The critic may see everything.** Expose a separate `privileged_state()` for training-time critics.
  Keep it physically separate from the actor observation so it cannot leak.
- **Scope.** Tier X tanks only, Encounter, all maps that load. No reaction delay or aim noise. No zoom
  modelling. No team communication yet.
- **No long runs.** Benchmarks are bounded (minutes, not hours). No training of any kind.

## Deliverables

### 1. Headless arena construction (`solbreaker/rl/arena_factory.py`)

Build a 7v7 Encounter arena with no game client, using the installed game resources, and step it
faster than real time.

- `feat/player-view-learning` has a working pattern in `bot_policy_evaluation.run_match` and
  `bot_elo_matches.run_game`. Port **only** the minimum needed, and re-verify each step. Do not import
  from that branch.
- Inputs: map key, seed, lineup (14 Tier X vehicles with stock equipment, shells and consumables), and
  which seats are policy-controlled. All other seats use the stock `TrainingBot`/`BotDirector`.
- Requirement: identical inputs give identical games (same events, same final state).

### 2. Multi-agent environment (`solbreaker/rl/env.py`)

- `reset(seed, map_key, lineup, policy_seats) -> {seat: obs}`
- `step({seat: action}) -> obs, rewards, terminated, truncated, info`, advancing **6 ticks (10 Hz)** per step.
- Actions go through the **same input path a client uses** (`battle.dispatch_input` or the arena methods it
  calls: `control`, `aim_point`/`aim_angles`, `fire`, `select_shell`, `use_consumable`). Never move a
  tank or turret directly.
- Action heads (see the proposal): drive (9), target pointer (none or one of 7 spotted enemies), aim cell on
  the target's 12x12 shading grid, lead offset (about 9 forward/back x 5 sideways bins in the target's frame,
  scaled by shell flight time), look direction when there is no target (16 x 3), fire, shell switch,
  consumable slot. The env converts target + cell + lead into the world aim point a client would send.
  The turret then traverses at its real speed (dispersion bloom stays physical).
- Rewards are returned per component (damage dealt, damage received, kills, spotting damage, capture
  points, win/loss) so weighting can be decided later. Timeout counts as a loss for both teams.

### 3. Client-equivalent observation (`solbreaker/rl/client_view.py`)

- Source of truth: the per-player stream `battle.py` builds for a real client (`spawn_messages`,
  `motion_messages`, `event_messages`, reload/ammo/consumable messages). Two acceptable implementations:
  (a) decode that byte stream, or (b) read arena state through the same visibility rules
  (`spotted`, `allies_only`, `hidden_from_team`, `_can_view_reload`, ...). If (b), a test must prove that
  for every tick the set of visible enemies and every observed field matches what (a) would deliver.
- Contents per the proposal: own state, vehicle cards, ally and enemy tokens (time since seen, last-known
  pose, last 2 s of motion, time since that enemy last fired), local terrain raster, whole-map raster.

### 4. Headless sniper-view shading (`solbreaker/rl/shading.py`)

- Reproduce the client's **green setting**: for each cell of a 12x12 grid over the target's silhouette as
  seen from the shooter's gun, classify penetrable / HE splash only / not penetrable for the selected shell.
  Rays blocked by terrain or other vehicles are marked occluded.
- Use `armor.ArmorModel.intersections` and the shell resolution functions; prefer `armor_native`.
- Compute only for each tank's current target; cache while relative geometry changes by under ~1-2 degrees.
- Validate against client screenshots in sniper view with the green setting (Tyler can supply them).
- Report cost per grid (ms) and its share of a step.

### 5. Replay aim-record decoding (`solbreaker/rl/replay_records.py`)

- All 535 replays in `~/Downloads/training replays` parse. Record type `0x0A` (49 bytes, `<III9fB>`) is
  a vehicle pose for every vehicle the recorder's client knew about (~10 Hz). Record type `0x27`
  (28 bytes, `<7f>`, 60 Hz) is hypothesised to be: camera angle, zoom distance (about 11-16 in arcade, near 0
  in sniper view), aim world point (x, y, z), and two angles.
- Test the hypothesis: correlate the 0x27 point with the recorder's turret/gun direction and with shot
  events (shells should leave toward the point). Then confirm with one replay recorded on the private
  server where the actions are known.
- Do not build training data yet; report what is reliably recoverable (target, aim point on hull, lead,
  zoom state, fire time) and at what accuracy.

### 6. Measurements (write `docs/STAGE0_RESULTS.md`)

- Throughput on the Mac: ticks/s per process, full 7v7 battles/hour at 1, 4, 8, 10 worker processes,
  for (i) all-stock and (ii) 7 random-policy seats through the env, including observation and shading cost.
  Memory per process.
- Determinism: two runs with the same seed produce identical event logs.
- Fairness check: stock vs stock, side-swapped, at least 400 games (may run in the background within a
  bounded time; report how long it took), expecting about 50%.
- Mechanics spot checks against the client where possible: ricochet/overmatch angles, spotting linger and
  445 m cap, capture reset on damage, module damage and repair.
- Each number with how it was measured.

## Acceptance (gate for stage 1)

1. The env runs through the client input path with client-equivalent observations, and the parity test passes.
2. Same seed gives the same game.
3. Measured battles/hour and agent decisions/hour are recorded.
4. Shading is implemented, timed, and compared with at least a few client screenshots.
5. The replay aim record's meaning is confirmed or refuted.
