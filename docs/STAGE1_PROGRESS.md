# Stage 1 progress log

Overnight run, 2-3 December 2026. Rules in force: at most 80 % of CPU (9 niced single-thread
workers) and GPU (paced to an 80 % duty cycle), worker processes recycled so total memory stays
around 5 GB, `~/Documents/ChatGPT/rat` untouched, replays read only, **no training on replay data**.

## 1a. Teacher

**Choice of teacher.** The brief asked to port the Codex "Win-seeking" bot if it is clearly stronger
than stock over at least 200 side-swapped games, and to use stock otherwise. Reading the ChatGPT
branches (read only, nothing imported):

- `win-seeking-pilot` (`bot_win_seeking.py`, commit b6e8ece) is a 49-line clock/scoreboard rule on
  top of `bot_match_strategy.MatchStrategy` (331 lines) plus the corridor, objective-route,
  objective-access, team-focus and supply modules and about 330 changed lines in `bot_ai.py` and
  `bot_navigation.py`.
- The "existing Win-seeking" controller that the ChatGPT docs evaluate (`docs/NEURAL_PILOT.md`,
  `docs/BLITZ_BOT_IO.md`) also loads a **position policy** and capture-route model.
  `train_bot_position.py` fits that position policy "by human imitation", i.e. from replay data.
  Using that controller as our teacher would put replay-derived behaviour into our training data,
  which the rules forbid, so only the scripted part is a candidate.
- Their published strength evidence is thin: 3/7/2 W/D/L against stock in 12 games (Elo 262, 95 %
  interval -721 to 1072), and 5/3/0 on eight archived assignments.

So I am measuring the scripted part alone (`--candidate-strategy win-seeking-pilot`, no position,
opening or capture-route model) against stock with the ChatGPT branch's own `bot_elo_series`, run
from a read-only export in my scratch directory: 52 opening blocks x 4 games = 208 games, both
lineups and both spawn sides per block, 8 training maps, 7 workers. Until it is shown clearly
stronger, **the teacher is the stock bot**, and the pipeline below is built for it.

Result (ChatGPT engine, their `bot_elo_series`, 208 games, 52 blocks): **116 W / 59 D / 33 L, score
0.70, Elo 247 (95 % interval 210-284, bootstrap over blocks; stock = 100)**. Clearly stronger by
the brief's test. Strongly side-dependent: 84/15/5 (Elo 446) when spawning on side 1 but only
32/44/28 (Elo 113, interval 63-164) on side 2, so most of the gain comes from one spawn side. Before
switching the teacher I am re-measuring it in our engine (`evaluate --strategy win-seeking-pilot`,
120 side-swapped games over the 8 training and 4 evaluation maps), since it was ported, not shared.

**Recording teacher data** (`solbreaker/rl/teacher.py`). All 14 seats are stock bots. Each seat gets a
`ClientView` (what a client in that seat would receive: same concealment rules as a policy seat; a
seat without an account uses a stand-in observer with only its team), observed exactly as
`BlitzEnv` observes a policy seat. What the stock bot does in the following 6-tick step becomes the
label for each head (control flags -> `drive`; its target if visible to the view -> `target`; its
gun aim point intersected with the target grid -> `cell`/`sub`; zero `lead` (it aims at the
position); `look` from the aim direction when it has no target; `fire` from its shot events; shell
and consumable from their events). Data is stored as 64-step windows every 192 steps per seat
(phase-shifted across seats) for sequence training, compact (float16 entity features, uint8 shading
classes and dynamic map channels, static map channels once per game). Only seats in a window are
observed, so recording costs about a third of a full 14-seat observation.

**DAgger hooks.** `TeacherRecorder.reset(..., learner_seats=...)`: the stock bot keeps deciding for
the learner's tanks at its normal decision ticks; its control flags and aim point are recorded as
the label and then replaced by the learner's action every tick; its fire decisions are intercepted
and recorded instead of fired, and the learner's own fire goes through the server's fire path.
Shell and consumable selection are not driven for learner tanks (stock never uses them).

## 1b. Policy network (`solbreaker/rl/policy.py`)

2 984 098 parameters. Own/ally/enemy entity tokens (enemy tokens include a small CNN over that
enemy's 12x12 coarse shading) -> 2-layer transformer (d = 128, 4 heads); CNNs over the local terrain
(5x32x32), the whole-map raster (10x32x32) and the target's 48x48 fine shading (kept as a 12x12
feature map); fused to 512 -> GRU(512). Heads: drive, fire, shell, consumable, look from the GRU
state; target = "none" plus a score per enemy token, masked to visible living enemies; cell = 1x1
conv over the shading feature map conditioned on the chosen target; sub conditioned on target and
cell; lead conditioned on target. `forward` rejects any input key outside the actor observation.
Tests: `tests/test_rl_policy.py` (shapes and size, masking of hidden enemies, rejection of
non-actor inputs, recurrent state carry-over, conditioning, and teacher label geometry).

## Log

- 02:52 Stage 0 memory fix measured (STAGE0_RESULTS 7.12): 5.1 GB total peak, 4.07 M decisions/h.
- 02:58 Prop shading fix; 121B frame rerun: the wall disagreement is static map geometry, not props.

## C. Replay pipeline

Analysis only; nothing is trained on replays. Full write-up for review: `docs/REPLAY_LABEL_QA.md`.

- `solbreaker/rl/replay_decode.py` decodes all 535 replays (0 errors, 2 niced processes, ~2 min) into
  per-battle tables under `runtime/replay-tables/` with `index.json`: poses, camera/aim, tracers,
  creates, property and method records, small records, and the roster (Avatar method 48 protobuf:
  entity, descriptor, nickname, team; 534/535 replays).
- `solbreaker/rl/replay_qa.py` (`alignment`, `records`, `labels`).
- Alignment: all 30 maps line up with ours under the identity transform and the same team
  numbering (median height error 0.005-0.018 m, recorded spawns exactly on our spawn points).
- Records: shell selection confirmed (Avatar 7 setting 0 = fired shell on 99.8 % of 6 661 shots);
  consumable activation = Avatar 17 kind 11 state 2 (same message our server sends; 1 496 uses);
  **sniper view: strong candidate misc kind 23 (0 = sniper)**, holding 77 % of shots in 23 % of the
  time, with camera pitch 0.7° vs 9.4° median; needs a playback check. Zoom (kind 31) and a lock
  target (kind 4) are candidates.
- Label coverage at 10 Hz (1.34 M recorder steps): drive 96 %, aim point 98 %, target 41 % in
  sniper / 8 % in arcade, look otherwise; fire 6 696 shots; 3 823 shell switches; 1 496
  consumable uses. `lead` is not identifiable from a single aim point; `sub` needs pose
  interpolation before it is trustworthy.
- 03:20 Win-seeking (scripted part only) vs stock, interim after 51 of 208 games: 29 W / 16 D / 6 L
  (score 0.73). Looks clearly stronger so far; the series continues to 208 before deciding. A port of
  the scripted strategy into our tree (inactive by default, no learned models, determinism of stock
  games checked) has started in a separate worktree so it is ready if the series confirms it.
- 03:20 Stock-teacher data: 17 games recorded; second collector added (seeds 600000+, 2 workers).
- 04:05 Win-seeking scripted strategy ported (commits db26228, 2cf3062, 9b43a14): `build_arena(...,
  strategies={1: 'win-seeking-pilot'})` or `bot_director.set_match_strategy(...)`. Off by default;
  all-stock fort 5001 still gives event hash 1c6e3d42... and state hash a418bc51... (checked on the
  final code). No learned model is loaded anywhere (position, opening, capture-route, movement and
  target policies left out). `tests/test_bot_win_seeking.py` (6) passes. Not yet compared with the
  ChatGPT-branch series: that one runs on their engine; ours will be checked in our arena.
- 04:20 BC run 1 stopped at step 1845 (val: drive 63.6 %, target 80.1 %, look 80.6 %, but cell 3.7 %,
  below the 11 % majority class, and fire recall 0). Cause of the cell result: the cell head was a 1x1
  conv over shading features with no absolute position, so it cannot learn where the teacher aims
  when the features are uniform (no target shaded yet). Added a learned 144-cell prior. Fire: raised
  the positive weight from 10 to 30. Run 2 restarted from scratch.
- 04:20 Win-seeking vs stock (ChatGPT engine), 150 of 208 games: 85 W / 43 D / 22 L (score 0.71).
- 04:25 Win-seeking vs stock (ChatGPT engine), final 208 games: 116 W / 59 D / 33 L, Elo 247
  [210, 284]; side 1 Elo 446, side 2 Elo 113. Our-engine check started (120 games, 5 workers).
- 04:55 BC run 2 finished (55 min, 5 863 steps of 32 x 32-step windows, 40 stock games, held-out
  games split by game). Held-out, teacher-forced: drive 68.2 %, target 84.9 %, look 81.1 %; cell
  top-1 11.0 %, **top-3 31.4 %, distance from the predicted cell centre to the teacher's aim pixel
  mean 6.9 / median 5.7 px on the 48-px target grid**; sub 9.8 %. Fire (139 held-out teacher shots,
  0.37 % of steps): average precision 0.094; at the stored threshold 0.6 (best +-1-step F1):
  recall 37 % (37 % within +-1 step), precision 9.5 % (17.8 % within +-1 step), balanced accuracy
  0.68, fire rate 1.45 %. At 0.3: recall 68 %, precision 12.6 % (+-1). Extra fire commands while
  the gun is reloading are no-ops in the game, so low step precision overstates the closed-loop cost.
- 04:55 Coordinator asks for training-side imbalance handling, not only a threshold: run 2 already
  used class weight 30 on fire; a focal variant (`--fire-loss focal`) is added for the next run.
- 04:55 Win-seeking side split: in the all-stock teacher games, team 1 also wins by capture 11 times
  vs team 2 once (101 games; eliminations 14 vs 12), and team 1's spawn is not generally nearer
  the circle (-45..+49 m by map). So the engine itself seems to favour team 1 at capture, and
  Win-seeking, which presses capture, gains most there. Root cause being traced.
- 05:03 Side asymmetry traced: **map spawn data, not code**. Team 1 always gets the map's "allies"
  first-wave spawns and team 2 the "enemies" ones (`map_catalog._spawn_points`). By driving distance
  on the bots' own navigation graph (nearest tank to the circle) the allies side is much closer on
  most training maps: desert_train 234 vs 342 m, faust 248 vs 400, lumber 194 vs 264, skit 204 vs
  278, canyon 226 vs 252, fort 238 vs 238; on rudniki and pliego the circle is not reachable on the
  ordinary graph from either side. Stock captures follow this (team 1: lumber 5, skit 4, canyon 2).
  Swap test (16 games, spawn sets exchanged between teams): Win-seeking as team 2 on the allies
  spawns won 4/4; as team 1 on the enemies spawns scored 0.5; moving the host seat changed nothing.
  Side-swapped evaluation already averages the two spawn sides, so its Elo stays fair; the
  per-side numbers should be read as per spawn set. Quirk noticed: `TrainingBot.random =
  Random(entity_id)` gives each seat the same aim-noise stream in every game regardless of seed
  (not changed: it is part of stock determinism).
- 05:12 **Win-seeking re-measured in our engine** (ported scripted strategy, 120 side-swapped games,
  60 pairs over the 8 training and 4 evaluation maps): **69 W / 38 D / 13 L, score 0.73, Elo 276
  (95 % interval 227-328)**. On the allies spawns (team 1) Elo 425 [341, 536]; on the enemies spawns
  (team 2) Elo 170 [106, 240], so it is better than stock from both spawn sets, not only where the
  circle is close. By map (10 games each) the score is 0.6-1.0 everywhere except fort (0.5: 4 W
  2 D 4 L). Weakest map-side cells: lumber team 2 0.2, skit team 2 0.4, fort team 2 0.4. By the
  brief's test (clearly stronger, side-averaged, on our engine) **the teacher becomes Win-seeking**
  (scripted part only, both teams). Recording started: 80 games, seeds 700000+, 4 workers
  (`teacher --strategy win-seeking-pilot`). The stock data and BC v2 are kept as a pre-training
  stage and a baseline.
- 05:40 Coordinator follow-ups implemented (`build_arena(..., swap_spawns=, seeded_noise=)`):
  - **Spawn sets randomised per game.** `swap_spawns='seeded'` gives team 1 the map's second
    ("enemies") spawn set with probability 1/2, from a hash of (map, seed); deterministic for a
    seed. `BlitzEnv`, the teacher recorder (and so DAgger) and the evaluator use it; the match and
    each evaluation row record `spawns_swapped`. Evaluation pairs play both teams on the same seed,
    so every pair still covers both spawn sets for the policy.
  - **Aim noise varies per game.** Stock bots seed `random`/`finisher_random` from the entity id
    only, so every game had the same noise. `seeded_noise=True` reseeds each bot from (map, seed,
    entity id). On by default in the env, teacher and evaluator; off by default in `build_arena`, so
    the stock determinism hashes are unchanged (tests: `test_rl_arena_factory`, 9 pass, plus env,
    teacher, client view, rewards and Win-seeking, 24 pass).
  - Consequences: the 7 Win-seeking games recorded before the change are set aside
    (`runtime/teacher/ws-v0-fixed-spawns`) and recording restarted (`ws-v1`, 80 games). The BC v2
    closed-loop evaluation was restarted under the new settings (2 games done before were set
    aside). The stock teacher data (131 games, 1.44 M rows, `ds-v2`) predates the change: all of it
    has team 1 on the allies spawns. It is used only for pre-training (BC v3, from v2, focal fire
    loss, 40 min, running); the Win-seeking fine-tune and DAgger data have both assignments.
- 05:55 BC v3 (stock pre-training continued from v2 on all 131 stock games, 112 train / 19 held
  out, focal fire loss with class weight 30, 40 min, to step 9 887). Held-out, teacher-forced:
  drive 75.0 %, target 93.3 %, look 93.3 %, cell top-1 10.1 % / top-3 29.8 % / median 6.0 px,
  sub 10.1 %. Fire (187 held-out shots, 0.51 % of steps): average precision 0.113; at the stored
  threshold 0.6, recall 36 %, precision 13.9 % (27.2 % within +-1 step); at 0.5, recall 70 %,
  precision 7 % (13.8 % within +-1). Focal loss squeezes p(fire) below 0.7, so thresholds above
  that never fire. (Held-out games differ from v2's, so the two runs are not directly comparable.)
  The consolidated stock set (25 GB) was deleted to make room; the per-game files are kept.
- 06:12 Win-seeking teacher data `ws-v1`: 78 of 80 games recorded (703 k decisions, 12 GB
  consolidated as `ds-ws1`), with randomised spawn sets and per-game aim noise. Outcomes: 44 captures
  (26 by team 2, 18 by team 1, so the swap spreads capture wins across both teams), 15
  eliminations, 19 timeouts. Compared with stock, there are more non-zero shell (0.03 %) and
  consumable (0.12 %) labels. Two games failed with `ValueError: Track clock cannot go backwards`
  (`modules.py:147`; canyon 700003, skit 700054). This engine error is not yet diagnosed.
- 06:12 BC v4: fine-tune of v3 on `ds-ws1` (66 train / 12 held-out games, focal fire, 45 min)
  running. DAgger round 1 collection started in parallel with v3 as the learner (40 games, seeds
  800000+, learner team alternating, Win-seeking expert labels the learner's seats).
- 13:20 (after a restart of this machine's session) Replay label decisions from Tyler recorded in
  `docs/REPLAY_LABEL_QA.md`: lead is left to RL; a new aim-point label (raw aim at every trigger
  pull, and throughout as an anticipation signal) replaces forcing aim into cell/lead; still
  steps stay as `stop` labels. The playback-check replay (`cac5d363...`, neptune, GSOR) is open in
  the stock app. Its kind 23 flips and consumable times are listed in the QA doc. In it, kind 23 = 1
  coincides with shots, so the kind 23 meaning is in doubt.
- 13:20 State after the restart: BC v4 had finished (step 16 039); DAgger round 1 had finished (40
  games); BC v2 and v3 closed-loop evaluations had finished; nothing was half-written. The track
  clock regression test passes. Free disk: 51 GB after deleting the consolidated Win-seeking set
  (training now reads per-game files).
- **Closed loop, side-swapped, randomised spawns and noise, 24 pairs on the 4 evaluation maps,
  greedy actions, fire by threshold:**
  - BC v2 (stock teacher): **Elo -63 [-132, 4]**, 0 W / 27 D / 21 L; damage dealt 6.8 k vs 12.0 k
    received per game.
  - BC v3 (stock, focal): **Elo -222 [-342, -132]**, 0 W / 13 D / 35 L; 4.9 k vs 13.5 k.
  - **Degenerate behaviour found:** in the 10 v3 games with behaviour logging, tanks were
    standing still on **93 %** of their steps (831 m driven per game across 7 tanks; 62 fire
    commands per game). Cause: greedy decoding of `drive` picks "stop", the teacher's single most
    common class (about 45 %), nearly every step. `PolicyActor(sample_heads=('drive',))` /
    `evaluate --sample-heads drive` samples the drive head and keeps the others greedy.
  - BC v4 (Win-seeking fine-tune) held-out: drive 75.7 %, target 94.0 %, look 89.0 %, cell top-1
    14.2 % / top-3 39.7 % / median 4.7 px, fire average precision 0.144 (threshold 0.6 stored).
    Two closed-loop runs in progress: greedy, and greedy with sampled drive.
  - BC v5 (DAgger round 1: v4 retrained on Win-seeking + DAgger-1 games, 101 train / 17 held-out
    files, 45 min) in progress.
- 17:20 Replay view mode **confirmed** by the playback check: kind 23, 0 = sniper, 1 = arcade (24 of
  25 frames agree, recording time = playback + 7.4 s). Consumable slot order still unchecked.
- 17:20 **BC v4 closed loop** (48 games, side-swapped, randomised spawns and noise):
  - greedy: Elo -81 [-143, -20], 0 W / 25 D / 23 L; damage 5.9 k dealt vs 12.1 k received per game;
    still 95.8 % of tank steps; 420 m driven per game (7 tanks); 65 fire commands.
  - drive sampled: Elo -81 [-180, -4], 1 W / 23 D / 24 L; 6.1 k vs 12.7 k; still 80.8 %; 1.8 km
    driven; 72 fire commands.
- 17:20 BC v5 (DAgger round 1 retrain, step 19 774). Its held-out set mixes Win-seeking and
  DAgger games, so its numbers are not comparable with v4's: drive 36 %, target 83 %, cell top-3
  38 % / median 5.0 px, fire average precision 0.38 (teacher fires on 4.2 % of DAgger steps).
- 17:20 **Diagnosis of the poor closed-loop play** (scripts in the session scratchpad; v5 on fort,
  team 1 driven by the learner, Win-seeking labelling the learner's states):
  - Inference matches training. Stepwise GRU inference (T = 1, state carried) equals the
    full-sequence forward to 3e-5 with identical argmax. The actor builds its inputs with the
    recorder's own `_compact`. The aim round trip (`pixel_point` -> `aim_pixel`) is tested. An
    observation at step t is labelled with the teacher's action over the following 6 ticks, and
    the actor's action is applied over the same 6 ticks.
  - Aiming and firing work in closed loop: 27-47 shots per game with 58-85 % of shots hitting an
    enemy (first v5 games with shot counting).
  - The failure is driving. On its own states the learner chooses "stop" 39 % (sampled) to 70 %
    (greedy) of the time, but the teacher on those same states chooses stop only 10 % and mostly
    pivots (left/right 55 %). Per-step drive agreement with the teacher is 14-18 %, against 49 %
    teacher-forced on recorded DAgger windows and 75 % on Win-seeking windows. Tanks stand still
    85-92 % of steps, against 28-42 % for the Win-seeking team in the same game.
  - Resetting the GRU every 32 steps changes little (still 71 %). A sampling temperature of 0.25
    or 0.5 does not help either (still 87-88 %).
  - Reading: classic compounding error in the drive head. In states the teacher never visits
    (standing, mis-oriented), the learner falls back to the most common class. This is what DAgger
    corrects, so round 2 is running with v5 as the learner (60 games, greedy with drive sampled,
    as evaluated).
- 17:20 Replay labels (analysis only): `solbreaker/rl/replay_labels.py` writes the aim point at
  every trigger pull and at 10 Hz (hull-relative yaw, pitch, range bin, turret and gun angles, and
  the offset in the nearest enemy's hull frame within 6 m) plus drive from hull motion with `stop`
  kept. Left/right follow the engine's measured steering: LEFT lowers yaw (-0.068 rad per step),
  RIGHT raises it, and reversing inverts. On the check replay, 22 of 22 shots are within 6 m of an
  enemy hull; median offset (forward, right, up) = (0.54, -0.47, 1.22) m.
- 17:30 Replay consumable slot order checked against the client (one replay): the first Avatar 17
  kind 11 listing at battle start is in HUD order R, F, V (top to bottom); the second listing is
  not. Recorded in `REPLAY_LABEL_QA.md`.
- 2 Dec, evening. Closed loop for BC v5, greedy with drive sampled (`evaluate --sample-heads drive`,
  same 24 side-swapped pairs). Elo -45.5 [-121.1, 18.9]; 2 W / 25 D / 21 L. By side: team 1 -20.4
  [-90.8, 41.5], team 2 -72.0 [-207.1, 26.5]. Per game the policy team deals 7,665 damage and
  receives 12,916. Tanks stand still 80.3 % of steps and drive 1,560 m in total. There are 131 fire
  commands per game: about 41.8 shots and 30.2 hits on enemies (hit rate 72 %; counted in 43 of 48
  games). This is the best so far (v4 with drive sampled: -81 [-180, -4]), but it is still below
  stock. Aiming and firing work; driving is the gap (see the diagnosis above).
- DAgger round 2 (v5 learner, greedy with drive sampled, Win-seeking teacher, seeds 810000-810059):
  60 games. One game (desert_train 810034) crashed with `Fire clock cannot go backwards`. Like
  the track clock bug, a repair kit at its input time had already put the fire out later than an
  earlier impact in the same step that killed the tank. `_stop_fire` now stops at the fire's latest
  time (`tests/test_fire_clock.py`, which fails without the fix). I re-collected the game after
  the fix.
- Disk: 23 GB free, below the 50 GB floor. Of my own files, runtime/ uses about 6 GB; the rest of
  the drop is outside this worktree.
- Replay labels over all 535 replays (analysis only, nothing trained; `runtime/replay-labels/`,
  27 MB, 44 s on one niced core). 1.34 M steps at 10 Hz:
  - Drive is known on 92.5 % of steps. Class shares: stop 30.9 %, F 33.6 %, B 10.1 %, L 1.1 %,
    R 1.1 %, FL 8.8 %, FR 8.8 %, BL 2.9 %, BR 2.7 %. Players turn while moving and almost never
    pivot in place, unlike the Win-seeking teacher, which pivots on most of the learner's states.
  - The aim point is known on 97.9 % of steps and lies within 6 m of an enemy hull on 16.1 %.
  - 6,696 own shots: 90.1 % within 6 m of an enemy hull, and 92.2 % in sniper view 0.3 s before the
    tracer. Median aim offset in the target's hull frame (forward, right, up) = (1.08, -0.02, 1.26) m.
  - Kind 23 records: 33 of about 20,800 (12 replays) set bit 31 as well as the 0/1 mode bit, in
    short mid-battle runs. The view uses the low bit; `step_view_flag` keeps the flag. Its meaning
    is not yet checked in playback.
- BC v6: v5 fine-tuned for 45 min (fresh optimiser, focal fire loss) on ws-v1 + dagger-1 +
  dagger-2 (151 training games, 26 held out). Held-out (now including DAgger windows): drive 34.7 %,
  target 78.6 %, cell top-3 37.3 % (median 4.95 px), fire AP 0.40, balanced accuracy 0.71. The
  fire threshold is 0.4.
- Closed loop for v6, greedy with drive sampled (same 24 pairs): Elo **-4.4 [-63.0, 49.0]**; 0 W /
  34 D / 14 L. By side: team 1 11.3 [-54.1, 71.0], team 2 -20.4 [-110.7, 41.5]. Per game it deals
  8,667 damage and receives 10,823. Tanks stand still 81.9 % of steps and drive 1,332 m. There are
  234 fire commands per game: 65.1 shots and 40.0 hits (hit rate 62 %). Compared with v5 (-45.5),
  it trades better (receives 16 % less damage, deals 13 % more) and loses less often (14 against 21).
  It still never wins, so it is not above stock: it mostly holds for a timeout draw.
- 3 Dec, 02:20Z. Disk survey (read-only). Free space recovered from 16 GB to about 115 GB during
  the check, as ~/.cache/uv shrank from 115 to 65 GB (cleaned outside this work). Largest items:
  ~/.cache/uv (115 GB, archive-v0), ~/Documents 103 GB (of which ChatGPT/rat/runtime is 45 GB,
  almost all `wargaming-11.21.220` at 42 GB), ~/Downloads 45 GB, Application Support 22 GB,
  ~/Projects 19 GB, ~/Library/Caches 13 GB, ~/.hermes 9.5 GB, the user temp folder 6.4 GB, and
  this worktree's runtime 6.3 GB (teacher data 5.4 GB). Deleted-but-open files hold 2.3 GB, none
  of it by our workers. There are no local snapshots.
- PPO fine-tuning (`solbreaker/rl/ppo.py`, `tests/test_rl_ppo.py`):
  - Recurrent PPO from BC v6, with KL to v6 (0.1), entropy 0.001, clip 0.2 and lr 1e-5.
  - A separate privileged critic (MLP on the true state of all 14 tanks, never an actor input)
    trains alone for the first 2 iterations.
  - Reward per tank, per 1,000 HP: damage dealt +1, received -0.5, tracking/spotting assist +0.5.
    Kills +0.2, capture/defence points +0.01. Outcome +/-3, where a timeout is a loss for both
    sides; it is credited at a dead tank's last step, discounted.
  - Every head is sampled, including fire.
  - Per iteration: 8 games, each map/seed played from both sides against stock or Win-seeking in
    turn, then 2 epochs over half of the 64-step chunks.
  - Guards: workers are fresh niced processes, rollouts are deleted after each update, and only
    the latest 3 checkpoints plus best.pt are kept. The run stops cleanly below 10 GB free or
    when rollouts keep failing, and resumes from the latest checkpoint.
  - A 10-minute dry run of the full loop on 1-minute games found three bugs: room minutes must be
    an int, the loop spun when every rollout failed, and a None Elo broke the best comparison.
- 03:02Z: 3-hour bug-finding run started (`runtime/ppo/run1`). Quick 24-game Elo (every head
  sampled) every 30 minutes; the first one is v6 itself under full sampling, as the baseline.
  It ends with a 48-game side-swapped Elo.
- 3 Dec, 06:04Z. PPO run 1 (3 h, bug-finding) finished cleanly: 28 iterations, 3.8 M agent-steps,
  224 rollout games and 120 evaluation games. There were no crashes, NaNs or rollout errors.
  Iterations took 3.6 min of rollouts plus 0.5 min of update. Peak memory was 5.6 GB for all
  processes, and free disk never fell below 99 GB.
  - Elo vs stock, every head sampled: iteration 0 (v6) -37 [-111, 27]; iteration 7 -37; iteration
    14 -54; iteration 22 +26.5 [-91, 115]. The final 48-game Elo at iteration 28 was
    **-20.4 [-81.3, 34.1]**, 0 W / 32 D / 16 L. No change beyond noise.
  - The policy barely moved. KL to v6 reached only 0.013, and per-head KL on held-out states was
    at most 0.004 (drive). Per-update approx-KL was about 0.0015 with 1 % of ratios clipped
    (lr 1e-5). Per-head entropy did not change: drive 0.91, cell 2.8, sub 2.3, look 0.28 and fire
    0.015 nats.
  - The critic learned quickly: explained variance rose from 0.03 to 0.96-0.98 by iteration 10.
  - Reward shares (mean absolute weighted return per tank): outcome 58 %, damage dealt 21 %,
    damage received 12 %, spotting assist 7 %, kills 2 %, tracking assist 0.2 %, capture 0 %.
    The outcome was -3 in 222 of 224 games (2 wins), so its share is a constant that carries
    no signal towards winning. At gamma 0.995 it was also invisible more than about 20 s before
    the end. The policy never captured.
  - Standing still did not fall: 0.808 in the first half, 0.818 in the second.
  - Against the Win-seeking opponent: 0 wins in 112 games, mostly losses. Against stock: 3 W,
    mostly draws.
  - The coordinator's concern about the dead-seat outcome discount is valid: dying early shrinks
    the discounted -3. The fix is to keep the discount consistent but make the outcome reachable
    (gamma 0.999) and add a dense signal (capture shaping); there is no per-step time penalty,
    because dead tanks receive none and dying would then pay.
- Fixes (commit aa91630, 15 tests):
  - The policy learning rate starts at 3e-5 and adapts towards a per-update KL of 0.01 (k3
    estimator).
  - Gamma is 0.999.
  - Every seat gets team capture shaping: 2 x the change in (own - enemy) capture progress.
  - Damage received is -0.25 per 1,000 HP.
  - Per-head entropy is logged.
  - The run can end at a fixed UTC time, start from another run's policy, and append evaluations
    here. SIGTERM/SIGHUP clean up the rollouts.
  - A dry run killed mid-iteration resumed from the latest checkpoint with its evaluation cadence
    kept.
- 07:00Z: PPO run 2 started (`runtime/ppo/run2.sh`, resumable; re-running the script continues
  it). It starts from run 1's best policy (iteration 22), with KL to v6. It ends by 20:00Z
  (12:00 Vancouver), leaving 25 minutes for the final 48-game Elo. A 24-game Elo every hour is
  appended below.
- 07:11Z PPO `run2` iteration 0: 24-game Elo vs stock 26.5 [-90.8, 114.5] (2 W / 15 D / 7 L), still None over the last 0 iterations.
- 08:23Z PPO `run2` iteration 16: 24-game Elo vs stock 11.3 [-90.8, 100.0] (1 W / 16 D / 7 L), still 0.82 over the last 4 iterations.
- 09:35Z PPO `run2` iteration 32: 24-game Elo vs stock 56.3 [-4.4, 114.5] (1 W / 19 D / 4 L), still 0.812 over the last 4 iterations.
- 10:46Z PPO `run2` iteration 48: 24-game Elo vs stock 41.5 [-20.4, 100.0] (2 W / 16 D / 6 L), still 0.799 over the last 4 iterations.
- 11:57Z PPO `run2` iteration 64: 24-game Elo vs stock -4.4 [-90.8, 71.0] (1 W / 15 D / 8 L), still 0.812 over the last 4 iterations.
- 13:08Z PPO `run2` iteration 79: 24-game Elo vs stock 56.3 [11.3, 100.0] (1 W / 19 D / 4 L), still 0.82 over the last 4 iterations.
- 14:20Z PPO `run2` iteration 95: 24-game Elo vs stock 11.3 [-72.0, 85.5] (1 W / 16 D / 7 L), still 0.804 over the last 4 iterations.
- 15:31Z PPO `run2` iteration 111: 24-game Elo vs stock 26.5 [-37.0, 100.0] (1 W / 17 D / 6 L), still 0.812 over the last 4 iterations.
- 16:45Z PPO `run2` iteration 127: 24-game Elo vs stock 11.3 [-110.7, 114.5] (3 W / 12 D / 9 L), still 0.81 over the last 4 iterations.
- 17:58Z PPO `run2` iteration 143: 24-game Elo vs stock 56.3 [-20.4, 114.5] (1 W / 19 D / 4 L), still 0.795 over the last 4 iterations.
- 19:10Z PPO `run2` iteration 159: 24-game Elo vs stock 41.5 [-4.4, 85.5] (0 W / 20 D / 4 L), still 0.789 over the last 4 iterations.
- 19:36Z: I stopped PPO run 2 with SIGTERM after 165 iterations (1,304 training games, 21 won).
  My mistake: I had taken noon Vancouver as 20:00Z, but it is 19:00Z (UTC-7). The run exited
  cleanly. The best checkpoint (iteration 32) is copied to `runtime/ppo/run2/best-iter0032.pt`,
  and the latest is `iter0165.pt`. The final evaluations ran by hand afterwards, and the 80 %
  load was released at 20:18Z.

### PPO run 2: final results and diagnosis

- **Final 48-game side-swapped Elo** (sampled heads, stock = 100, EVAL_MAPS, seeds 910000-910023):

  | Checkpoint | Elo | 95% CI | W / D / L | Note |
  |---|---|---|---|---|
  | Best (iteration 32) | 49.0 | [11, 93] | 2 / 37 / 9 | |
  | Best, held-out half only | 41.5 | — | 1 / 18 / 5 (24 games) | |
  | Latest (iteration 165) | -28.6 | [-81, 19] | 0 / 31 / 17 | |

  - Games are deterministic. The hourly 24-game quick evals all replay the same 24 games, and
    the final 48 re-ran those 24 bit for bit. Best's 49.0 is therefore selection-biased; its
    held-out 24 give 41.5.
  - Neither checkpoint is clearly better than the start of the run (iteration 0: 26.5 on the
    same 24 games). The latest is worse.
- **Hourly trend** (same 24 games each time): 26.5, 11.3, 56.3, 41.5, -4.4, 56.3, 11.3, 26.5,
  11.3, 56.3, 41.5. This is noise around about 30, with no trend.
- **Standing still** (displacement under 0.05 m per 0.1 s step, so turning in place counts as
  still), mean of each 16-iteration block in training:

  | Iterations | 2-15 | 16-31 | 32-47 | 48-63 | 64-79 | 80-95 | 96-111 | 112-127 | 128-143 | 144-159 | 160-164 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | Still fraction | .821 | .809 | .809 | .803 | .822 | .802 | .806 | .808 | .803 | .797 | .769 |

  - Against stock it was .83; against Win-seeking .78. In the final evals it was .79 for both
    checkpoints, at about 1,700 m driven per game.
- **KL to v6 and drive entropy, on-policy, per 16-iteration block**:
  - KL to v6 (all heads): .023, .042, .056, .065, .070, .081, .084, .090, .092, .098, .096.
    It rose steadily and had not plateaued.
  - Drive entropy: .64, .60, .60, .62, .57, .60, .62, .58, .60, .61, .58. Flat.
  - Cell entropy stayed at 2.73, sub 1.90 to 1.92, look .19, fire .045.
  - The per-update approx KL was .006-.009, and the learning rate settled at 4.5e-5.
- **Per-head comparison on 8 DAgger-2 teacher games** (entropy for v6 / best / latest; KL of
  each checkpoint against v6):

  | Head | Entropy (v6 / best / latest) | KL best vs v6 | KL latest vs v6 |
  |---|---|---|---|
  | drive | 0.907 / 0.920 / 0.947 | .015 | .036 |
  | sub | 2.30 / 2.34 / 2.33 | .024 | .076 |
  | look | — | .003 | .007 |
  | cell | — | .0005 | .001 |
  | others | — | about 0 | about 0 |

  - Drive class probabilities, latest checkpoint vs v6:
    - none .21 vs .21
    - turning in place (L/R) .40 vs .40
    - forward family .25 vs .24
    - reverse family .13 vs .14
  - The drive distribution has essentially not moved. Most of the change is in the aim sub-cell.
- **Reward shares** (mean absolute per-seat return, all iterations): outcome 54 %, damage dealt
  21 %, capture shaping 11 %, spotting 6 %, damage received 6 %, kills 2 %, defence 0.1 %,
  tracking 0.2 %, own capture 0 %.
  - The outcome was -3 in 98 % of games; draws are timeouts and count as losses.
- **Capture shaping**: it was non-zero in all 165 iterations and never positive. The per-seat
  return ranged from -0.93 to -0.18, mean -0.57. It fired only on the enemy capturing. Own
  capture progress peaked at 0.018 per seat in a single iteration, so the policy never sampled
  a capture worth reinforcing.
- **Diagnosis: why driving has not changed.**
  1. **The reward, mainly.** Nothing in the reward separates moving from not moving:
     - The outcome is a near-constant -3. In 98 % of games it is a loss or a timeout counted as
       a loss, so it has almost no variance to learn from.
     - Capture shaping only ever penalises the enemy capturing. The policy never got a positive
       capture example.
     - Damage dealt and received are earned at least as well standing and shooting.
     - Standing and shooting is a stable local optimum, and the sub-cell aim head is where the
       gradient went.
  2. **Credit assignment at 10 Hz.** The drive head re-samples every 100 ms. With v6's mix
     (40 % turning in place, 21 % no input, 25 % forward, 14 % reverse) the tank jitters.
     Getting somewhere needs a consistent drive choice for many seconds, so the per-step
     drive log-prob gradient has very low signal-to-noise. Drive KL moved half as much as sub,
     despite drive being the head we wanted to change.
  3. **The KL anchor is not the binding limit.** kl_coef × KL is about 0.01 of the loss, and
     the KL grew linearly without levelling off. The real cap is the per-update trust region
     (approx KL ≈ target 0.01).
  4. **Drive entropy is not the problem.** It is not collapsed (0.6 on-policy, 0.95 on
     teacher states). There is per-step randomness, just no coherent exploration.
- **What I'd change next** (proposals, not started):
  - A temporally extended drive action: hold the sampled drive class for about 1 s, or use a
    move-to-cell macro.
  - Score a draw as 0 rather than a loss.
  - Positive capture or advance shaping that a jittering policy can actually reach, for
    example potential-based shaping on distance to the enemy base or on useful firing
    positions.
  - Fresh evaluation seeds for checkpoint selection, so "best" is not chosen on the test games.

### Goal-head driving (engineering only, no training) and outcome-mix study: paused 21:10Z

Tyler chose to pause for review. Everything was stopped at about 21:10Z, and nothing of ours
is running.

**Goal driving** (commit 42137a3, 19 new tests; the 46 existing RL tests still pass):
- **New module `solbreaker/rl/goal.py`.**
  - Goals are the 1,024 cells of the 32x32 map raster the policy already observes, plus
    "hold" and "free drive". Free drive uses the old per-step `drive` head.
  - `GoalPlanner` plans on `MapRaster.blocked` only (client-local map data), on a 4 m grid,
    with no corner cutting.
  - `GoalDriver` keeps a decision for 10 steps (1 s) unless the tank arrives, gets stuck,
    can't reach the goal, or takes damage. It turns the goal into forward/left/right keys and
    reverses with a local detour when stuck.
- **Environment.** The optional `goal` action key goes through the same control RPC
  (`dispatch_input`). Observations carry `goal_due` and `goal_current`. Without `goal`,
  behaviour is unchanged.
- **Controller check.** Fixed goals 60–250 m away on himmelsdorf, canyon, lagoon and
  erlenberg, with stock bots around: 156 of 165 goals reached by tanks that survived (95 %),
  in about 15 s for about 165 m. Himmelsdorf (urban) is the weakest map, with 6 of 35 goals
  timing out.
- **Policy.** New `goal` head: convolutional scores over the map raster plus coordinate
  channels, modulated by the GRU state.
  - Checkpoints saved before it load with the head untrained (`goal_trained` False).
  - The actor emits goals only from a trained head.
  - BC can train the head with `--goal-labels` (per-game input).
- **Teacher labels** in `runtime/goal-labels`: the cell of the teacher's position 1.5 s
  later, pushed out to at least 24 m along its motion, or "hold" if it moved under 2 m.

  | Dataset | Games | Rows | Hold | Cell | No label |
  |---|---|---|---|---|---|
  | stock-v1 | 131 | 1.44M | 54 % | 30 % | 16 % |
  | ws-v1 | 78 | 0.70M | 50 % | 34 % | 16 % |
  | dagger-2 | 60 | 0.30M | — | — | all |

  DAgger files record only learner seats, so their motion is the learner's and they get no
  goal labels. Cell labels are always 1–2 cells from the current cell.
- **Not done:** PPO support for the goal head (log-prob of `goal` only on due steps, `drive`
  only under free drive), a BC run, and an evaluation.

**Stock vs stock outcome mix** (WIP tool `tools/capture_study_wip.py`; data in
`runtime/capture-study/stock-vs-stock.jsonl`):
- **Setup:** current engine, the same as the RL evaluation (`BlitzEnv`, 7-minute Encounter,
  seeded spawn swap and aim noise). 12 maps (4 eval + 8 train) x seeds 920001-920003.
- **36 of the planned 48 games finished.** The 4th seed was stopped mid-batch and the 48
  Win-seeking vs Win-seeking games never started.
- **Outcomes:** 21 timeouts (58 %), 13 eliminations (36 %), 2 captures (6 %). Team 1 won 5,
  team 2 won 10.
  - Timeouts per map, out of 3: himmelsdorf 3, rudniki 3, the rest 1–2.
  - At a timeout both teams usually still have tanks: median 3 v 2 alive.
- **Timeouts are still the majority.** That is fewer than the stage 0 fairness run (74 %),
  but on more maps, so not directly comparable. The coordinator's claim stands roughly:
  stock vs stock mostly times out.
- **Capture dynamics:**
  - In 42 of 72 team-games the team never entered the circle.
  - Only 5 team-games reached 50 points.
  - Uncontested presence in the circle averaged 88 s per game (both teams together), yet
    captures were rare. Progress is lost to damage resets (263 resets, 1,549 points in total)
    and to tanks leaving the circle (166 departures, 1,578 points). Contested time was only
    about 3 s per game.
- **Rules in the simulator:**
  - Any HP or module damage, from any source including team damage, ramming and fall damage
    to tracks, sets that tank's own capture points to 0.
  - A tank leaving the circle loses its points.
  - Contested time freezes progress.
  - The rate is 1 point/s × n^(1/3), capped at 3.2, plus a 3 s confirmation.
- **The client's own tips say:**
  - "When a tank or its modules get damaged, the number of base capture points is reduced"
  - "If tanks of both teams are in the base circle, no capture points are earned"
  - They do not say whether the reduction is a full reset, or what happens when a tank leaves.
  - So the "too eager reset" question is not settled. The leave rule matters as much as
    damage here and is the main suspect.

### Replay → client-view observation rebuild (3 Dec, 21:40–22:20Z; nothing trained on it)

Asked for by the coordinator's relay (Tyler's 21:24Z message, as the coordinator read it, approves
replay drive labels under the same rules; I have asked Tyler to confirm directly). Code:
`solbreaker/rl/replay_view.py`, tests `tests/test_rl_replay_view.py`. Replays are only read.

**What it does.** `ReplayView` subclasses `ClientView` and fills the same `Known` table from a
replay's own records, so `ClientView.observation()` runs unchanged and every feature keeps its
meaning. Sources, all from what the server sent the recorder's client:
- **Who is visible:** kind 5 (entity create) = the vehicle enters the client's area of interest;
  kind 4 (u32 entity) = it leaves. Poses (0x0A) arrive only in between: over all 530 rebuilt
  replays, **0 of 3.73 M enemy pose records fall outside an enter/leave window**. (REPLAY_LABEL_QA
  had kind 4 as a candidate lock target; it is the leave record.)
- **Each vehicle:** pose, health (property 3, and the create's own property block), alive (1),
  packed turret/gun angles (2), modules and fire (7, 8, 9), max HP (13), shots (Vehicle method 0).
- **Own tank:** reload (Avatar 12: state 3 full reload, 7 autoloader interval, 4 time change,
  0 ready), shell selection (Avatar 7), ammo rows and clip (Avatar 17 kind 10), consumable slots
  (Avatar 17 kind 11, slot order = first listing), turret/gun angles (0x27).
- **Team reload timers:** UpdateArena op 15 (Avatar 48), present for allies in every replay.
- **Mode and capture:** the arena type id's gameplay word (Avatar base create): 0 = Encounter
  (UpdateArena op 8 BasePoints on every such replay), 1 = Supremacy (op 12/13 points instead).
  For Encounter, capture totals come from op 8. Our Encounter circle is checked against the
  replays: every recorded capture-point gain of the recorder's team had an attacker within our
  circle (median nearest attacker 9–24 m; radius 20–25 m; 15 maps).
- **Static cards:** the roster's vehicles at top configuration with the simulator's stock
  equipment (so cards mean the same as in the sim); a vehicle our data can't build gets an empty
  card with its recorded HP.
- **Aim circle:** not recorded; computed with the simulator's own model (`GunAim.update_dispersion`)
  from the recorded hull poses, turret/gun angles and own shots.
- **Shading:** `ReplayShading` builds a headless arena with the battle's 14 vehicles (any tier,
  new `arena_factory.any_loadout`), places every vehicle the client can see at its recorded hull
  pose (with pitch and roll) and gun angles each step, parks the rest, and runs `RasterShader`:
  48×48 for the previous step's target (the replay label: enemy nearest the aim point), 12×12 for
  each visible enemy every 5 steps, as in the env.

**Validation against the simulator** (`python -m solbreaker.rl.replay_view validate --shading`):
`SimRecorder` writes a stock game, from any seat, as the records a replay of that client holds
(enter/leave on visibility changes, 10 Hz poses, property changes, shots, Avatar messages in the
replay encodings, UpdateArena 8 and 15), built from the `ClientView` table (which the parity test
checks against the decoded wire stream every tick) and the seat's private state. `ReplayView`
then rebuilds the observations, which are compared with the env's, field by field:
- mountain, seed 3, 60 s, all 14 seats (8,400 seat-steps): every own, ally, enemy, terrain and
  map feature agrees within 0.01 on ≥ 99 % of steps, except:
  - own speed: from poses, not the engine; within 0.01 on 62 %, mean error 0.012 (0.24 m/s);
  - aim circle: mean error 0.008 (feature units), max 0.085;
  - ally and enemy velocities, enemy position history: 10 Hz poses vs 30 Hz frames, max error
    0.03.
- Fine shading (48×48, 3,094 steps): within 1 % of pixels on 96.8 % of steps, mean 0.2 % of
  pixels differ (the target's gun angles are the packed ones, as the client gets them). Enemy
  12×12 shading: within 1 % on ≥ 99 %.
- The test runs two seats for 40 s and asserts the same tolerances.

**Coverage, all 535 replays** (`qa`, 3 niced workers, 12 min; `runtime/replay-view/summary.json`):

| | |
|---|---|
| Rebuilt | 530 (1 error: no roster entry for the recorder; 4 skipped: the recorder's vehicle, Charioteer or Titan Strife, is not in our data) |
| Mode | 257 Encounter, 273 Supremacy |
| Steps (10 Hz, recorder alive, in battle) | 1.19 M (33.1 h): Encounter 0.59 M, Supremacy 0.60 M |
| Other vehicles we can't build | 23 vehicles in 23 replays (empty card, recorded HP) |
| Own shots with a reload message within 0.5 s | 6,243 of 6,328 (98.7 %) |
| Consumable slots listed | 3 in 529 replays, 2 in 1 |
| Visible enemies per step | 2.19 (sim teacher data 2.39) |

Shading spot check (6 random replays, 1 Hz, 1,260 steps): the previous step's target is set
on 189 steps and shaded on 174 (the rest: target left view); 3 ms per shaded step.

**Not recoverable, or different from the simulator** (feature means: replay vs sim teacher data):
- **Crew injuries:** Avatar method 16 has another layout in 11.22 replays (10 bytes, no vehicle
  id). Set to 0 (the sim sets one in about 0.2 % of steps).
- **Supremacy:** no Encounter circle, capture totals 0. Training on these would teach
  capture-point play the sim doesn't have; see the decision below.
- **Real distribution shift, not decoding errors:** players carry more premium/HE shells
  (ammo slot 1 0.30 vs 0.11) and select them more (shell 1 selected 32 % vs 13 %); they use
  consumables differently per slot (the slots hold different consumables); HP is lower (0.77 vs
  0.87); the gun is depressed more (pitch 0.051 vs 0.010 rad); speed is higher (0.16 vs 0.12);
  enemy cards span all tiers (the sim is Tier X only); own module damage almost never appears
  (track breaks 0 vs 0.5 % in the sim; real own tracks are probably sent another way, not found).

**Decisions needed before any training on replays:**
1. Confirm replay training is allowed (the coordinator's reading of the 21:24Z message).
2. Encounter only (0.59 M steps, matches the sim), or Supremacy too with a mode input?
3. Split by recorder as agreed: the roster gives nicknames, so recorders can be held out whole.

### Event-key BC (k1): 48-game check vs stock (3 Dec, finished 22:48Z)

k1 = v6 + 40 min BC with the W/A/S/D press/release heads (teacher `ws-v1` + DAgger 1-2; fire
threshold 0.2). 24 side-swapped pairs on holland/lagoon/erlenberg/himmelsdorf, key heads
sampled, everything else greedy (`runtime/eval/keys-k1.jsonl`). v6's earlier 48 games
(`bc-v6-sampledrive.jsonl`, same seeds, drive head sampled) for comparison:

| | k1 (keys) | v6 (drive classes) |
|---|---|---|
| Wins / draws / losses | 0 / 35 / 13 | 0 / 34 / 14 |
| Score counting draws as losses | 0 | 0 |
| Damage dealt / received | 0.80 | 0.80 |
| Standing-still fraction | 0.76 | 0.82 |
| Metres driven per tank-minute | 56.7 | 42.8 |
| First contact, median | 47 s | not recorded |
| Shots / hit rate | 3,914 / 0.57 | 3,124 / 0.62 |
| Presses per minute | 31.1 | — |
| Hold median W / A / S / D (s) | 0.6 / 0.2 / 0.9 / 0.2 | — |
| Hold mean W / A / S / D (s) | 1.18 / 0.67 / 1.15 / 0.78 | — |
| A/D wiggles per minute | 3.9 | — |

Keys drive about a third more than the drive head and shoot more, but the result is the
same: no wins, mostly timeouts. Taps are short (A/D 0.2 s median), as in the teacher labels.
The v6 key check and the queued PPO run 3 from k1 were cancelled for the replay plan below.

### Replay actions and k2 (3 Dec, from 22:35Z)

Tyler's decision (22:34Z, relayed): train on all rebuilt replays, Encounter and Supremacy,
with a mode input, weighted toward Encounter, split by recorder with a per-recorder cap,
mixed with teacher data by per-head weights; lead stays masked; crew injuries 0.

**Labels** (`replay_view.ReplayActions`, for the decision step (t, t+0.1] after the
observation at t, like the teacher's):
- drive: hull-motion class, smoothed; key press/release events follow from it.
- fire: an own shot in the step. shell: a switch to another shell (slot in sorted ammo
  rows, as the env numbers them). consumable: activation, slot in first-listing (HUD) order.
- aim, from the last 0x27 record in the step: target = visible enemy whose interpolated
  hull origin is nearest the aim point within 6 m; cell = aim pixel on its grid (target
  motion between pose and aim time removed; no label when off the grid); look when no
  target; new auxiliary `aim` head = 16 yaw x 16 log-range bins in the own-hull frame,
  every step. sub and lead are not labelled.
- A bug in the first build: drive labels were matched to the floor label step, which missed
  every step on replays whose 10 Hz grids differ in phase by > 0.06 s. Fixed (nearest step);
  files already written are repaired before training (`repair_drive`).

**Check against the simulator** (`validate_actions`: a stock game recorded as a replay, 4
seats, 150 s; labels vs the teacher's own for the same steps): fire 20/20 shots, no false
ones; target agrees on 99.8 % of 3,150 steps; cell exact on 95.6 %, within one cell on 100 %;
look 85 % (yaw bin 88 %). The stock bots used no shell or consumable in that game; the
consumable slot order comes from the playback check (`REPLAY_LABEL_QA.md`). A one-replay
spot check reproduces the playback: activations at 54.8 s (slot F), 67.8 s (V), 148.4 s (F).

**Training changes** (`bc`):
- `mode` input (1 = Supremacy) through a zero-initialised projection without bias: the sim
  and older checkpoints are Encounter (0) unchanged.
- No "replay" source flag in the observation. Each head is masked where a file has no
  label, observations match the sim within the stated tolerances, and a flag would have to
  be set to one value when acting anyway. A `source` row label scales the losses instead.
- Batches are half teacher, half replay. Replay loss scales: drive and keys 1, fire 1,
  target/cell/look 0.5, aim 0.5, shell 0.5, consumable 0.25; aim heads x5 at a shot.
- Split by recorder (95 recorders): test about 10 % of steps, validation 10 %, the rest
  train; a recorder with > 5 % of all steps always trains. Training weights: Encounter x2,
  each recorder capped at 8 % of the weighted training rows. The split is written to
  `runtime/bc/k2/replay_split.json`.
- Unsupported opponent vehicles in the shading scene: replays with a vehicle we can't
  build in either team fail the demo build (listed in `runtime/replay-demos/*.jsonl`).

k2 = k1 + 60 min of this mix; then fire threshold, 48 games vs stock, and 48 head-to-head
games vs k1 (`evaluate --opponent`).

**k2 results** (4 Dec 2026, 00:49Z). Training: 57,592 steps in 60 min from k1, lr 1e-4,
focal fire loss. Fire threshold 0.4 (recall 0.75, precision 0.32 on teacher validation).

| Teacher validation | k1 | k2 |
|---|---|---|
| drive | 0.590 | 0.714 |
| target | 0.800 | 0.792 |
| cell top-1 / median px | 0.138 / 4.95 | 0.142 / 4.74 |
| look | 0.813 | 0.817 |
| fire recall / precision (0.5) | 0.47 / 0.39 | 0.58 / 0.35 |

Replay validation (45 files from recorders held out of training): drive 0.84, target 0.94,
look 0.30, aim bin 0.11, fire recall 0.51 at precision 0.10 (player shots are rarer than
the teacher's); key-event recall W 0.25, A 0.07, S 0.34, D 0.04.

48 games each (side-swapped, sampled drive, EVAL_MAPS). Elo has stock = 100, draws count half.

| | k1 vs stock | k2 vs stock | k2 vs k1 |
|---|---|---|---|
| Elo [95% CI] | 3.5 [-54, 56] | 11.3 [-46, 71] | 92.8 [78, 100] (k1 = 100) |
| W / D / L | 0 / 35 / 13 | 4 / 28 / 16 | 0 / 47 / 1 |
| damage ratio | 0.80 | 0.89 | 1.02 |
| standing still | 0.76 | 0.77 | 0.80 |
| metres per tank-minute | 56.7 | 54.9 | 52.7 |
| first contact (median) | 47 s | 56 s | 105 s; none in 27 games |
| hit rate | 0.57 | 0.64 | 0.48 |
| presses per minute | 31.1 | 24.2 | 19.9 |
| hold median W/A/S/D (s) | 0.6/0.2/0.9/0.2 | 0.55/0.2/0.9/0.2 | 0.7/0.3/1.1/0.2 |
| A/D wiggles per minute | 3.9 | 2.6 | 1.9 |

Reading: k2 is a small, not significant, step up on k1 against stock (first wins, damage
ratio 0.89, hit rate 0.64, fewer wiggles), and level with it head to head: both stay put
(about 0.8 of the time) and in 27 of 48 games never meet, so 47 are timed-out draws. The
replay data did not make the policy drive more. k2 goes to the short PPO check (run4).
- 01:05Z PPO `run4` iteration 0: 24-game Elo vs stock 11.3 [-37.0, 56.3] (1 W / 16 D / 7 L), still None over the last 0 iterations.
- 02:03Z PPO `run4` iteration 13: 24-game Elo vs stock -20.4 [-131.9, 71.0] (1 W / 14 D / 9 L), still 0.778 over the last 4 iterations.
- 03:04Z PPO `run4` iteration 24: 24-game Elo vs stock -4.4 [-72.0, 56.3] (1 W / 15 D / 8 L), still 0.774 over the last 4 iterations.
- 03:28Z PPO `run4` iteration 24: 48-game Elo vs stock -12.3 [-72.0, 34.1] (1 W / 31 D / 16 L), still 0.774 over the last 4 iterations.

**PPO run4 result** (from k2, 01:05Z-03:28Z, 24 iterations, key heads). The PPO evaluations
sample every head, fire included, so their hit rates are not comparable with the
threshold-fire BC checks above.

| PPO protocol | iteration 0 (= k2), 24 games | iteration 24, 48 games |
|---|---|---|
| Elo [95% CI] | 11.3 [-37, 56] | -12.3 [-72, 34] |
| W / D / L | 1 / 16 / 7 | 1 / 31 / 16 |
| damage ratio | 0.73 | 0.74 |
| standing still | 0.77 | 0.76 |
| metres per tank-minute | 60.8 | 66.3 |
| first contact (median) | 56 s | 48 s |
| hit rate (sampled fire) | 0.32 | 0.35 |
| presses per minute | 25.9 | 26.5 |

No measurable change in 2.4 h: Elo within noise, slightly more driving. Like run2/run3, too
short and too sparse a signal to move the policy. Next: k3 (key events up-weighted).

**k3: key press/release events up-weighted** (4 Dec, 03:30Z-05:56Z). k2 + 60 min BC, key
events x5 against "keep" in each key head (`--key-event-weight 5`). Other heads unchanged
(teacher validation drive 0.70, target 0.79, look 0.82, cell median 4.95 px).

Per-key event metrics (`bc key-threshold`; +-1 step; "event when p(event) >= t", t chosen by
the mean +-1 F1 of held-out teacher games and replay-validation recorders):

| key | model | t | teacher P / R | replay P / R | sampled rate vs labels, teacher / replay |
|---|---|---|---|---|---|
| W | k2 | 0.15 | 0.36 / 0.57 | 0.39 / 0.64 | 0.041 vs 0.037 / 0.031 vs 0.025 |
| W | k3 | 0.6 | 0.37 / 0.52 | 0.40 / 0.59 | 0.112 vs 0.037 / 0.087 vs 0.025 |
| A | k2 | 0.15 | 0.51 / 0.89 | 0.36 / 0.61 | 0.050 vs 0.045 / 0.053 vs 0.040 |
| A | k3 | 0.6 | 0.54 / 0.86 | 0.34 / 0.43 | 0.133 vs 0.045 / 0.167 vs 0.040 |
| S | k2 | 0.1 | 0.29 / 0.33 | 0.36 / 0.72 | 0.007 vs 0.008 / 0.032 vs 0.023 |
| S | k3 | 0.5 | 0.32 / 0.31 | 0.39 / 0.71 | 0.025 vs 0.008 / 0.086 vs 0.023 |
| D | k2 | 0.15 | 0.51 / 0.89 | 0.35 / 0.46 | 0.055 vs 0.052 / 0.046 vs 0.039 |
| D | k3 | 0.6 | 0.54 / 0.86 | 0.31 / 0.35 | 0.149 vs 0.052 / 0.179 vs 0.039 |

The weighting did not make events easier to detect: at each model's best threshold the
+-1-step precision and recall are the same (worse for A/D on replays). It only scaled the
event probabilities up about 3x, so k3 *sampled* presses 3x too often. The low A/D recall
reported for k2 was the argmax rule (argmax is almost always "keep"); k2's sampled event rates
already match the labels and its thresholded recall is 0.57-0.89 on teacher games.

24-game screen of the act-time rules (k3, vs stock, sampled drive):

| rule | Elo [95% CI] | W / D / L | still | m per tank-min | first contact | presses/min | A/D wiggles/min | damage ratio |
|---|---|---|---|---|---|---|---|---|
| sample | 41.5 [-4, 86] | 0 / 20 / 4 | 0.74 | 44 | 51 s | 125 | 23.5 | 1.16 |
| threshold | 71.0 [-4, 129] | 1 / 20 / 3 | 0.91 | 26 | 60 s | 8 | 0.4 | 1.02 |
| state (drive head) | -110.7 [-207, -37] | 1 / 9 / 14 | 0.81 | 47 | 60 s | 20 | 2.2 | 0.71 |

Chosen by Elo: threshold. 48 games: vs stock Elo 85.5 [41, 129], 3 / 40 / 5, still 0.92,
26 m per tank-minute, 7.5 presses/min; vs k2 92.8 [78, 100] (k2 = 100), 0 / 47 / 1, still 0.97,
no contact in 40 of 48 games.

Reading: the best Elo comes from barely moving. Draws count half, and 40 of 48 games are timed-out
draws, so a frozen policy that loses little scores well; by wins (draws = losses) nothing here is
better than k2 (4 of 48). The threshold rule is also not what PPO plays (PPO samples the key
heads), and sampled k3 jitters (125 presses and 23 A/D wiggles a minute). So the long PPO run
(run5) starts from k2, not k3: it was started from k3 at 05:55Z by the scripted pick and
restarted from k2 at 05:57Z (the k3 attempt is kept as `runtime/ppo/run5-k3-aborted`, logs only).
- 06:07Z PPO `run5` iteration 0: held-out 24-game Elo vs stock -72.0 [-131.9, -20.4] (0 W / 13 D / 11 L), still 0.74, presses/min 27.9, first contact 54.0 s; KL to BC None, update KL None, lr None, key entropy [None, None, None, None].
- 06:18Z PPO `run5` iteration 0: 24-game Elo vs stock 11.3 [-37.0, 56.3] (1 W / 16 D / 7 L), still None over the last 0 iterations.
- 07:21Z PPO `run5` iteration 11: held-out 24-game Elo vs stock 56.3 [-20.4, 114.5] (1 W / 19 D / 4 L), still 0.777, presses/min 26.1, first contact 59.5 s; KL to BC 0.01835, update KL 0.00827, lr 4e-05, key entropy [0.0886, 0.0738, 0.0324, 0.0617].
- 08:37Z PPO `run5` iteration 24: held-out 24-game Elo vs stock 26.5 [-54.1, 100.0] (1 W / 17 D / 6 L), still 0.747, presses/min 27.8, first contact 55.1 s; KL to BC 0.03624, update KL 0.00943, lr 5e-05, key entropy [0.0855, 0.0706, 0.034, 0.0596].
- 09:50Z PPO `run5` iteration 37: held-out 24-game Elo vs stock 41.5 [-37.4, 114.5] (3 W / 14 D / 7 L), still 0.788, presses/min 24.4, first contact 54.7 s; KL to BC 0.04975, update KL 0.00953, lr 5e-05, key entropy [0.0835, 0.0704, 0.0335, 0.0589].
- 11:06Z PPO `run5` iteration 50: held-out 24-game Elo vs stock 41.5 [-37.0, 114.5] (1 W / 18 D / 5 L), still 0.78, presses/min 24.4, first contact 52.4 s; KL to BC 0.05591, update KL 0.00996, lr 5e-05, key entropy [0.0785, 0.0653, 0.0318, 0.0573].
- 12:21Z PPO `run5` iteration 63: held-out 24-game Elo vs stock 26.5 [-72.0, 114.5] (1 W / 17 D / 6 L), still 0.78, presses/min 22.5, first contact 55.9 s; KL to BC 0.06553, update KL 0.0094, lr 5e-05, key entropy [0.0877, 0.0677, 0.0291, 0.0563].
- 12:33Z PPO `run5` iteration 63: 24-game Elo vs stock 26.5 [-54.1, 100.0] (1 W / 17 D / 6 L), still 0.764 over the last 4 iterations.
- 13:35Z PPO `run5` iteration 74: held-out 24-game Elo vs stock 85.5 [-37.0, 188.7] (5 W / 13 D / 6 L), still 0.781, presses/min 25.0, first contact 55.9 s; KL to BC 0.0656, update KL 0.00917, lr 5e-05, key entropy [0.0804, 0.0679, 0.0276, 0.0583].
- 14:46Z PPO `run5` iteration 88: held-out 24-game Elo vs stock 41.5 [-20.4, 114.5] (2 W / 16 D / 6 L), still 0.777, presses/min 23.5, first contact 55.0 s; KL to BC 0.06806, update KL 0.00998, lr 5e-05, key entropy [0.0771, 0.0647, 0.0301, 0.0606].
- 15:59Z PPO `run5` iteration 102: held-out 24-game Elo vs stock -72.0 [-207.1, 26.5] (1 W / 11 D / 12 L), still 0.774, presses/min 23.4, first contact 47.7 s; KL to BC 0.07849, update KL 0.0101, lr 5e-05, key entropy [0.0821, 0.0715, 0.03, 0.0659].
- 17:09Z PPO `run5` iteration 116: held-out 24-game Elo vs stock 26.5 [-54.1, 100.0] (2 W / 15 D / 7 L), still 0.744, presses/min 27.0, first contact 47.3 s; KL to BC 0.07303, update KL 0.00832, lr 5e-05, key entropy [0.076, 0.0653, 0.027, 0.0592].
- 18:19Z PPO `run5` iteration 127: 48-game check vs stock: Elo 34.1 [-20.4, 85.5] (4 W / 31 D / 13 L), still 0.776, no contact in 0.
- 18:45Z PPO `run5` iteration 127: 48-game check vs the run start: Elo 107.2 [100.0, 121.7] (1 W / 47 D / 0 L), still 0.791, no contact in 26.
- 18:55Z PPO `run5` iteration 127: held-out 24-game Elo vs stock 26.5 [-72.0, 114.5] (2 W / 15 D / 7 L), still 0.776, presses/min 25.6, first contact 56.8 s; KL to BC 0.07564, update KL 0.00923, lr 5e-05, key entropy [0.0798, 0.0727, 0.0293, 0.0622].
- 19:06Z PPO `run5` iteration 127: 24-game Elo vs stock 26.5 [-90.8, 129.0] (4 W / 11 D / 9 L), still 0.795 over the last 4 iterations.
- 20:10Z PPO `run5` iteration 139: held-out 24-game Elo vs stock 26.5 [-54.1, 85.5] (3 W / 13 D / 8 L), still 0.759, presses/min 24.8, first contact 58.6 s; KL to BC 0.08146, update KL 0.00974, lr 5e-05, key entropy [0.0812, 0.0691, 0.0291, 0.0621].
- 21:26Z PPO `run5` iteration 151: held-out 24-game Elo vs stock 26.5 [-54.1, 100.0] (2 W / 15 D / 7 L), still 0.782, presses/min 23.1, first contact 52.6 s; KL to BC 0.08638, update KL 0.00963, lr 5e-05, key entropy [0.0714, 0.0697, 0.0268, 0.0622].
- 22:38Z PPO `run5` iteration 163: held-out 24-game Elo vs stock -54.1 [-131.9, 26.5] (1 W / 12 D / 11 L), still 0.766, presses/min 23.9, first contact 57.7 s; KL to BC 0.08477, update KL 0.0098, lr 5e-05, key entropy [0.0739, 0.0671, 0.0291, 0.0594].
- 23:46Z PPO `run5` iteration 178: held-out 24-game Elo vs stock 100.0 [41.5, 158.5] (3 W / 18 D / 3 L), still 0.782, presses/min 22.1, first contact 58.6 s; KL to BC 0.08716, update KL 0.00929, lr 5e-05, key entropy [0.0754, 0.0707, 0.0256, 0.064].
- 00:54Z PPO `run5` iteration 196: held-out 24-game Elo vs stock -20.4 [-90.8, 41.5] (0 W / 16 D / 8 L), still 0.769, presses/min 24.4, first contact 54.2 s; KL to BC 0.09022, update KL 0.00962, lr 5e-05, key entropy [0.0781, 0.0718, 0.0272, 0.0631].
- 01:13Z PPO `run5` iteration 200: 24-game Elo vs stock 71.0 [11.3, 129.0] (1 W / 20 D / 3 L), still 0.795 over the last 4 iterations.
- 02:00Z PPO `run5` iteration 213: held-out 24-game Elo vs stock 26.5 [-54.1, 100.0] (2 W / 15 D / 7 L), still 0.758, presses/min 25.1, first contact 45.3 s; KL to BC 0.08919, update KL 0.00871, lr 5e-05, key entropy [0.0798, 0.0705, 0.0261, 0.062].
- 03:07Z PPO `run5` iteration 232: held-out 24-game Elo vs stock -54.1 [-90.8, -4.4] (0 W / 14 D / 10 L), still 0.79, presses/min 21.5, first contact 49.9 s; KL to BC 0.09479, update KL 0.00902, lr 5e-05, key entropy [0.0721, 0.0702, 0.0265, 0.0594].
- 04:18Z PPO `run5` iteration 245: held-out 24-game Elo vs stock -90.8 [-207.1, -4.4] (0 W / 12 D / 12 L), still 0.749, presses/min 26.3, first contact 50.9 s; KL to BC 0.10538, update KL 0.00915, lr 5e-05, key entropy [0.0777, 0.0722, 0.0244, 0.0644].
- 05:31Z PPO `run5` iteration 257: held-out 24-game Elo vs stock 41.5 [-37.0, 114.5] (1 W / 18 D / 5 L), still 0.747, presses/min 24.3, first contact 49.3 s; KL to BC 0.10538, update KL 0.01012, lr 5e-05, key entropy [0.0769, 0.0723, 0.0246, 0.0661].
- 06:24Z PPO `run5` iteration 263: 48-game check vs stock: Elo 56.3 [11.3, 100.0] (3 W / 36 D / 9 L), still 0.76, no contact in 0.
- 06:53Z PPO `run5` iteration 263: 48-game check vs the run start: Elo 107.2 [100.0, 121.7] (1 W / 47 D / 0 L), still 0.777, no contact in 17.
- 07:05Z PPO `run5` iteration 263: held-out 24-game Elo vs stock 41.5 [-72.0, 143.7] (3 W / 14 D / 7 L), still 0.725, presses/min 27.8, first contact 52.1 s; KL to BC 0.10161, update KL 0.00862, lr 5e-05, key entropy [0.0763, 0.0697, 0.0261, 0.0657].
- 07:29Z PPO `run5` iteration 265: 24-game Elo vs stock 11.3 [-72.0, 85.5] (1 W / 16 D / 7 L), still 0.772 over the last 4 iterations.
- 08:17Z PPO `run5` iteration 273: held-out 24-game Elo vs stock 11.3 [-72.0, 85.5] (2 W / 14 D / 8 L), still 0.737, presses/min 27.2, first contact 47.2 s; KL to BC 0.10702, update KL 0.00908, lr 5e-05, key entropy [0.0705, 0.0684, 0.0227, 0.0634].
- 09:28Z PPO `run5` iteration 286: held-out 24-game Elo vs stock -37.0 [-131.9, 41.5] (1 W / 13 D / 10 L), still 0.742, presses/min 24.4, first contact 51.8 s; KL to BC 0.11903, update KL 0.00936, lr 5e-05, key entropy [0.0675, 0.0693, 0.0212, 0.0669].
- 10:42Z PPO `run5` iteration 300: held-out 24-game Elo vs stock -20.4 [-90.8, 41.5] (1 W / 14 D / 9 L), still 0.748, presses/min 25.2, first contact 48.8 s; KL to BC 0.10678, update KL 0.00925, lr 5e-05, key entropy [0.0742, 0.0733, 0.0258, 0.0678].
- 11:54Z PPO `run5` iteration 314: held-out 24-game Elo vs stock -4.4 [-110.7, 100.0] (2 W / 13 D / 9 L), still 0.753, presses/min 26.9, first contact 47.3 s; KL to BC 0.11045, update KL 0.00928, lr 5e-05, key entropy [0.072, 0.0714, 0.0237, 0.0637].
- 13:04Z PPO `run5` iteration 327: held-out 24-game Elo vs stock -20.4 [-131.9, 71.0] (1 W / 14 D / 9 L), still 0.764, presses/min 22.5, first contact 46.8 s; KL to BC 0.10661, update KL 0.00904, lr 5e-05, key entropy [0.0777, 0.0723, 0.0239, 0.064].
- 13:41Z PPO `run5` iteration 333: 24-game Elo vs stock -4.4 [-90.8, 71.0] (0 W / 17 D / 7 L), still 0.796 over the last 4 iterations.
- 14:14Z PPO `run5` iteration 338: held-out 24-game Elo vs stock 26.5 [-37.0, 85.5] (1 W / 17 D / 6 L), still 0.755, presses/min 25.6, first contact 46.3 s; KL to BC 0.10972, update KL 0.00935, lr 5e-05, key entropy [0.0682, 0.069, 0.0203, 0.0626].
- 15:28Z PPO `run5` iteration 352: held-out 24-game Elo vs stock -20.4 [-90.8, 41.5] (0 W / 16 D / 8 L), still 0.775, presses/min 23.9, first contact 46.7 s; KL to BC 0.11214, update KL 0.00942, lr 5e-05, key entropy [0.0729, 0.0743, 0.0225, 0.0662].
- 16:39Z PPO `run5` iteration 365: held-out 24-game Elo vs stock 11.3 [-72.0, 85.5] (2 W / 14 D / 8 L), still 0.759, presses/min 25.8, first contact 51.4 s; KL to BC 0.11376, update KL 0.00915, lr 5e-05, key entropy [0.0744, 0.0697, 0.0236, 0.0649].
- 17:50Z PPO `run5` iteration 378: held-out 24-game Elo vs stock -20.4 [-131.9, 71.0] (3 W / 10 D / 11 L), still 0.739, presses/min 25.6, first contact 39.2 s; KL to BC 0.11382, update KL 0.00954, lr 5e-05, key entropy [0.0759, 0.0754, 0.025, 0.066].
- 18:22Z PPO `run5` iteration 381: 48-game check vs stock: Elo 18.9 [-20.4, 56.3] (1 W / 35 D / 12 L), still 0.732, no contact in 0.
- 18:47Z PPO `run5` iteration 381: 48-game check vs the run start: Elo 121.7 [100.0, 143.7] (3 W / 45 D / 0 L), still 0.752, no contact in 20.
- 19:01Z PPO `run5` iteration 382: held-out 24-game Elo vs stock 11.3 [-37.0, 56.3] (0 W / 18 D / 6 L), still 0.743, presses/min 25.4, first contact 49.5 s; KL to BC 0.11002, update KL 0.009, lr 5e-05, key entropy [0.0728, 0.0747, 0.027, 0.0669].
- 19:53Z PPO `run5` iteration 391: 24-game Elo vs stock 11.3 [-37.0, 56.3] (1 W / 16 D / 7 L), still 0.791 over the last 4 iterations.
- 20:12Z PPO `run5` iteration 393: held-out 24-game Elo vs stock -4.4 [-72.0, 56.3] (0 W / 17 D / 7 L), still 0.751, presses/min 24.8, first contact 48.6 s; KL to BC 0.11506, update KL 0.00895, lr 5e-05, key entropy [0.072, 0.0722, 0.026, 0.0627].
- 21:27Z PPO `run5` iteration 407: held-out 24-game Elo vs stock 56.3 [11.3, 100.0] (0 W / 21 D / 3 L), still 0.768, presses/min 23.0, first contact 43.0 s; KL to BC 0.11827, update KL 0.01081, lr 5e-05, key entropy [0.0706, 0.0732, 0.0233, 0.0612].
- 22:38Z PPO `run5` iteration 420: held-out 24-game Elo vs stock 11.3 [-72.0, 71.0] (1 W / 16 D / 7 L), still 0.765, presses/min 23.4, first contact 44.8 s; KL to BC 0.10956, update KL 0.00922, lr 5e-05, key entropy [0.0703, 0.066, 0.0228, 0.0565].
- 23:51Z PPO `run5` iteration 433: held-out 24-game Elo vs stock -4.4 [-90.8, 71.0] (1 W / 15 D / 8 L), still 0.767, presses/min 23.3, first contact 49.6 s; KL to BC 0.12171, update KL 0.00936, lr 5e-05, key entropy [0.0738, 0.0723, 0.0225, 0.0608].
- 01:01Z PPO `run5` iteration 446: held-out 24-game Elo vs stock 26.5 [-37.0, 85.5] (2 W / 15 D / 7 L), still 0.786, presses/min 23.0, first contact 49.4 s; KL to BC 0.12338, update KL 0.00989, lr 5e-05, key entropy [0.078, 0.0735, 0.023, 0.0658].
- 02:08Z PPO `run5` iteration 458: 24-game Elo vs stock -4.4 [-90.8, 71.0] (1 W / 15 D / 8 L), still 0.792 over the last 4 iterations.
- 02:18Z PPO `run5` iteration 458: held-out 24-game Elo vs stock -20.4 [-131.9, 71.0] (1 W / 14 D / 9 L), still 0.764, presses/min 24.9, first contact 42.5 s; KL to BC 0.11661, update KL 0.00922, lr 5e-05, key entropy [0.0723, 0.0666, 0.0221, 0.0648].
- 03:33Z PPO `run5` iteration 471: held-out 24-game Elo vs stock -20.4 [-90.8, 41.5] (1 W / 14 D / 9 L), still 0.774, presses/min 21.7, first contact 54.0 s; KL to BC 0.12623, update KL 0.00997, lr 5e-05, key entropy [0.0716, 0.0706, 0.0221, 0.0626].
- 04:47Z PPO `run5` iteration 483: held-out 24-game Elo vs stock -54.1 [-131.9, 11.3] (0 W / 14 D / 10 L), still 0.75, presses/min 26.5, first contact 51.2 s; KL to BC 0.12207, update KL 0.00917, lr 5e-05, key entropy [0.0698, 0.0689, 0.0212, 0.061].
- 06:01Z PPO `run5` iteration 495: held-out 24-game Elo vs stock 41.5 [-37.0, 114.5] (1 W / 18 D / 5 L), still 0.745, presses/min 24.7, first contact 47.1 s; KL to BC 0.12546, update KL 0.00921, lr 5e-05, key entropy [0.0726, 0.0715, 0.0229, 0.0657].
- 06:20Z PPO `run5` iteration 495: 48-game Elo vs stock -20.4 [-81.3, 26.5] (1 W / 30 D / 17 L), still 0.784 over the last 4 iterations.

**run5 final check** (6 Dec). run5 stopped on its time budget at 06:01Z after 495 iterations
(48 h); its closing 48-game evaluation (seeds 910000) gave Elo -20.4 [-81, 27], 1 / 30 / 17.
Same protocol as the 12/24/36-hour checks: 48 games, 24 side-swapped pairs, seeds 960000-960023,
EVAL_MAPS, every head sampled; Elo with the opponent = 100, draws half.

| | final (iter 495) vs stock | k2 (start) vs stock, same seeds | final vs k2 |
|---|---|---|---|
| Elo [95% CI] | -4.4 [-54, 42] | -37.0 [-111, 27] | 121.7 [100, 144] |
| W / D / L | 2 / 30 / 16 | 2 / 26 / 20 | 3 / 45 / 0 |
| standing still | 0.73 | 0.76 | 0.75 |
| metres per tank-minute | 86 | 59 | 89 |
| no contact | 0 / 48 | 0 / 48 | 11 / 48 |
| first contact (median) | 48 s | 55 s | 94 s |
| damage ratio | 0.73 | 0.70 | 0.81 |

(k2 fires at its stored BC threshold, so its hit rate, 0.59, is not comparable with the PPO
checkpoint's sampled fire, 0.37.)

Reading: 48 h of PPO gave a small improvement. Head to head the final policy beats its start
3-0 with 45 draws (CI above 100). Against stock it is +33 Elo over k2 on the same seeds, within
noise (4 fewer losses, same wins). It drives about 45 % further than k2 (86 vs 59 m per
tank-minute) and stands still a little less (0.73 vs 0.76), without dealing more damage than it
takes. Most games are still timed-out draws, so the outcome reward carries little signal.

**PPO run6** (Tyler's choice, 6 Dec: "Score timeouts + more Win-seeking"). Started 08:42Z,
ends 08:42Z on 7 Dec (24 h, final checks included), from `run5-final.pt` with the KL anchor on
BC k2 and otherwise run 5's settings. Changes: a timeout earns -1 + 2 clip(dHP / 0.3, -1, 1)
(weighted; dHP = own team's remaining HP fraction - the enemy's) instead of a flat -3, and the
opponents are Win-seeking 50 %, stock 35 %, self-play pool 15 %. 48-game checks vs stock,
Win-seeking and run5-final (seeds 960000) at 12 h and at the end; hourly held-out Elo as before.
Smoke test (9 iterations of 1-minute games, all timeouts): outcome rewards -2.24 to +0.15, e.g.
even HP -1.0, own 0.926 vs enemy 0.754 -> +0.15, own 0.788 vs 0.974 -> -2.24.
- 08:53Z PPO `run6` iteration 0: held-out 24-game Elo vs stock 41.5 [-37.0, 114.5] (1 W / 18 D / 5 L), still 0.745, presses/min 24.7, first contact 47.1 s; KL to BC None, update KL None, lr None, key entropy [None, None, None, None].
- 09:03Z PPO `run6` iteration 0: 24-game Elo vs stock 11.3 [-72.0, 71.0] (1 W / 16 D / 7 L), still None over the last 0 iterations.
- 10:07Z PPO `run6` iteration 13: held-out 24-game Elo vs stock -20.4 [-131.9, 56.3] (0 W / 16 D / 8 L), still 0.774, presses/min 21.7, first contact 50.7 s; KL to BC 0.13106, update KL 0.00848, lr 4e-05, key entropy [0.0746, 0.073, 0.027, 0.0641].
- 11:21Z PPO `run6` iteration 28: held-out 24-game Elo vs stock 71.0 [11.3, 129.0] (2 W / 18 D / 4 L), still 0.772, presses/min 23.8, first contact 54.6 s; KL to BC 0.12159, update KL 0.00923, lr 5e-05, key entropy [0.0685, 0.0698, 0.0275, 0.0599].
- 12:32Z PPO `run6` iteration 43: held-out 24-game Elo vs stock -20.4 [-72.0, 26.5] (1 W / 14 D / 9 L), still 0.814, presses/min 19.4, first contact 52.0 s; KL to BC 0.12186, update KL 0.00958, lr 5e-05, key entropy [0.0771, 0.0742, 0.027, 0.0657].
- 13:44Z PPO `run6` iteration 58: held-out 24-game Elo vs stock 26.5 [-37.0, 100.0] (2 W / 15 D / 7 L), still 0.755, presses/min 25.3, first contact 57.0 s; KL to BC 0.11987, update KL 0.00945, lr 5e-05, key entropy [0.0787, 0.0698, 0.0283, 0.0604].
- 14:56Z PPO `run6` iteration 73: held-out 24-game Elo vs stock -37.0 [-131.9, 56.3] (1 W / 13 D / 10 L), still 0.732, presses/min 26.7, first contact 52.0 s; KL to BC 0.12126, update KL 0.00926, lr 5e-05, key entropy [0.0788, 0.0766, 0.0285, 0.0665].
- 15:13Z PPO `run6` iteration 75: 24-game Elo vs stock -90.8 [-154.7, -37.0] (0 W / 12 D / 12 L), still 0.771 over the last 4 iterations.
- 16:09Z PPO `run6` iteration 86: held-out 24-game Elo vs stock -4.4 [-72.5, 56.3] (1 W / 15 D / 8 L), still 0.745, presses/min 25.2, first contact 54.5 s; KL to BC 0.13164, update KL 0.00977, lr 5e-05, key entropy [0.0745, 0.0749, 0.029, 0.0663].
- 17:24Z PPO `run6` iteration 101: held-out 24-game Elo vs stock -20.4 [-131.9, 71.0] (2 W / 12 D / 10 L), still 0.754, presses/min 25.4, first contact 43.9 s; KL to BC 0.12875, update KL 0.00967, lr 5e-05, key entropy [0.0832, 0.079, 0.0313, 0.071].
- 18:38Z PPO `run6` iteration 116: held-out 24-game Elo vs stock -20.4 [-110.7, 56.3] (0 W / 16 D / 8 L), still 0.751, presses/min 24.8, first contact 55.0 s; KL to BC 0.13242, update KL 0.00931, lr 5e-05, key entropy [0.0744, 0.0699, 0.0279, 0.0683].
- 19:51Z PPO `run6` iteration 131: held-out 24-game Elo vs stock 71.0 [11.3, 129.0] (2 W / 18 D / 4 L), still 0.742, presses/min 25.6, first contact 50.6 s; KL to BC 0.13045, update KL 0.00919, lr 5e-05, key entropy [0.0768, 0.0675, 0.0258, 0.0629].
- 21:04Z PPO `run6` iteration 143: 48-game check vs stock: Elo 34.1 [-12.3, 71.0] (2 W / 35 D / 11 L), still 0.776, no contact in 0.
- 21:19Z PPO `run6` iteration 143: 48-game check vs win-seeking-pilot: Elo -568.8 [-691.1, -404.0] (0 W / 2 D / 46 L), still 0.738, no contact in 0.
- 21:48Z PPO `run6` iteration 143: 48-game check vs the run start: Elo 100.0 [71.0, 129.0] (2 W / 44 D / 2 L), still 0.778, no contact in 10.
- 21:58Z PPO `run6` iteration 143: held-out 24-game Elo vs stock 41.5 [-20.4, 100.0] (1 W / 18 D / 5 L), still 0.751, presses/min 25.6, first contact 51.1 s; KL to BC 0.14076, update KL 0.00936, lr 5e-05, key entropy [0.078, 0.0705, 0.0281, 0.0607].
- 22:08Z PPO `run6` iteration 143: 24-game Elo vs stock -20.4 [-131.9, 71.0] (1 W / 14 D / 9 L), still 0.794 over the last 4 iterations.
- 23:09Z PPO `run6` iteration 155: held-out 24-game Elo vs stock 41.5 [-54.1, 129.0] (3 W / 14 D / 7 L), still 0.778, presses/min 22.3, first contact 52.9 s; KL to BC 0.13312, update KL 0.00962, lr 5e-05, key entropy [0.0752, 0.067, 0.0272, 0.0587].
- 00:23Z PPO `run6` iteration 170: held-out 24-game Elo vs stock 26.5 [-37.0, 100.0] (3 W / 13 D / 8 L), still 0.752, presses/min 24.8, first contact 50.6 s; KL to BC 0.13308, update KL 0.00912, lr 5e-05, key entropy [0.0688, 0.0679, 0.0261, 0.061].
- 01:33Z PPO `run6` iteration 184: held-out 24-game Elo vs stock -4.4 [-110.7, 85.5] (3 W / 11 D / 10 L), still 0.74, presses/min 27.3, first contact 43.4 s; KL to BC 0.13135, update KL 0.00924, lr 5e-05, key entropy [0.0744, 0.0736, 0.0265, 0.0631].
- 04:07Z PPO `run6` iteration 197: held-out 24-game Elo vs stock 56.3 [11.3, 100.0] (2 W / 17 D / 5 L), still 0.761, presses/min 23.9, first contact 50.1 s; KL to BC 0.13922, update KL 0.00978, lr 5e-05, key entropy [0.0737, 0.0731, 0.0278, 0.0641].
- 04:28Z PPO `run6` iteration 198: 24-game Elo vs stock 26.5 [-37.4, 85.5] (1 W / 17 D / 6 L), still 0.776 over the last 4 iterations.
- 05:18Z PPO `run6` iteration 208: held-out 24-game Elo vs stock 56.3 [-4.4, 114.5] (1 W / 19 D / 4 L), still 0.758, presses/min 24.8, first contact 45.8 s; KL to BC 0.1407, update KL 0.0093, lr 5e-05, key entropy [0.0799, 0.0778, 0.0287, 0.0651].
- 06:29Z PPO `run6` iteration 223: held-out 24-game Elo vs stock -37.0 [-110.7, 26.5] (0 W / 15 D / 9 L), still 0.747, presses/min 25.2, first contact 46.4 s; KL to BC 0.13724, update KL 0.00913, lr 5e-05, key entropy [0.0746, 0.0774, 0.0307, 0.0686].
- 07:13Z PPO `run6` iteration 229: 48-game Elo vs stock 41.5 [-12.3, 85.5] (4 W / 32 D / 12 L), still 0.766 over the last 4 iterations.
- 07:32Z PPO `run6` iteration 229: 48-game check vs stock: Elo -20.4 [-81.3, 34.1] (0 W / 32 D / 16 L), still 0.725, no contact in 0.
- 07:47Z PPO `run6` iteration 229: 48-game check vs win-seeking-pilot: Elo -341.7 [-568.8, -238.0] (1 W / 5 D / 42 L), still 0.707, no contact in 0.
- 08:17Z PPO `run6` iteration 229: 48-game check vs the run start: Elo 85.5 [63.7, 100.0] (0 W / 46 D / 2 L), still 0.779, no contact in 15.
