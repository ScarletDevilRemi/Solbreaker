# End-to-end Blitz policy

## Current training objective

The [Blitz client I/O inventory](BLITZ_BOT_IO.md) covers how each player gets observations, which controls reach the game, and how to represent the shell-specific highlight for supervised learning.

One shared policy must play seven tanks, each from its own player-visible observations, vehicle profile and 192-value recurrent memory. The deployed policy must decide all of the following.

1. Where and how to drive, position the hull relative to opponents and cover, steer, or hold position.
2. Which visible opponent to engage, how to turn the turret and elevate the gun, when to enter sniper view, where to aim using the game's shell-specific weakpoint highlights, and when to fire.
3. Which equipped ammunition to select and when to activate each installed consumable.

Game physics, collision, reload limits and input handlers execute the chosen actions. Scripted bots provide demonstrations and opponents. The direct student owns its controls in evaluation. Its visual input may come from its own rendered HUD or a headless equivalent verified against the game's displayed cues. The current actor has 264,334 parameters and the separate design critic has 43,489. A larger model is a later comparison.

**Checkpoint lineage.** The 535 Hall of Fame archives contain 535 distinct battles. The current decoder accepts 232 for movement learning; it supplies no verified human weakpoint-aim or target-nomination labels. The direct student descends from the replay-trained fit-010 actor, then a native driving-imitation fit using the damage-dealing Win-seeking teacher. The December 1 warm start adds a real-display shading fit, native control labels and a validation-calibrated trigger. The 2,120-game combat run trained a separate target-choice model with stock aiming. The separate 24-hour movement run was paused at 1,000 games and 125 updates. Both remain available as baselines.

**What has reached the game.** The direct student sends drive, turn, turret yaw, gun pitch, trigger, ammo-slot and consumable-slot commands. The headless evaluation masks missing camera pixels and zoom. A shooting outcome in those games measures the student's direct controls under that limitation. Shading pretraining correctly classified 10 annotated points in one held-out replay frame; the annotations capture displayed shading and contain zero aim or fire commands. A bounded attempt to bind a live owner's view produced zero applied controls. The next milestone is a frozen actor receiving the current owner's scope cue, issuing its own aim and trigger decisions, and changing the subsequent native action and observation. An overnight end-to-end RL run follows that check. The longer-term 400 stock-anchored Elo target requires fresh paired games.

### Repeat the supervised warm start and native evaluation

From the project root on the Mac, use the local game resources, saved teacher and reviewed replay frames. The first fit teaches the actor's detail encoder from displayed shading. The damage-dealing teacher then supplies actual game controls on separate training, validation and test maps. Use a fresh output directory for each experiment.

```sh
py="$PWD/.venv/bin/python"
game='/Applications/World of Tanks Blitz.app'
archive="$PWD/runtime/neural-self-play/pilot"
tanks="$PWD/runtime/tank-aware"
initial="$tanks/teacher-pilot/imitation/student.npz"
run=$(mktemp -d "$tanks/direct-repeat-XXXXXXXX")
scope="$PWD/runtime/neural-end-to-end/player-view/shading.json"
held_scope="$tanks/end-to-end-20261201/scope-audit/held-out-shading.json"

"$py" -m solbreaker.neural_display_shading --policy-kind tank --initial "$initial" \
  --manifest "$scope" --validation "$held_scope" --epochs 60 --device cpu \
  --output "$run/display.npz" --report "$run/display.json"
```

The interval recorder takes each tank's observation before the teacher acts. At 10 Hz it labels drive and traverse from the decision tick, then tracks the next six 60 Hz ticks for trigger and item use. A firing example requires a personally visible opponent, ammunition and an inactive reload timer at the decision. The recorder masks inaccessible, conflicting and incomplete labels. Both fits use the same 12 training games. Two Canyon games select the checkpoint and trigger threshold. The holdout commands score the exported weights on two Faust games.

```sh
"$py" -m solbreaker.neural_tank_control_demos --action-interval --game "$game" \
  --baselines-from "$archive" --training-maps desert_train pliego lumber \
  --validation-maps canyon --test-maps faust --seed 2026120331 --workers 2 \
  --output "$run/intervals"
for step in fit holdout; do
  "$py" -m solbreaker.neural_tank_control_fit "$step" --initial "$run/display.npz" \
    --demos "$run/intervals" --epochs 12 --steps 32 --output "$run/controls"
done
for step in fit holdout; do
  "$py" -m solbreaker.neural_tank_trigger_fit "$step" --initial "$run/controls/student.npz" \
    --demos "$run/intervals" --output "$run/calibrated"
done
"$py" -m solbreaker.neural_tank_rooms --game "$game" --maps rudniki fort \
  --model parent "$initial" --model direct "$run/controls/student.npz" \
  --model interval "$run/calibrated/student.npz" --seed 2026120158 \
  --workers 2 --output "$run/rooms"
```

The December 1 corrected direct-control checkpoint is `5336948e…`. Its trigger-calibrated descendant is `c87c7d5e…`. In the 12 training games the teacher scored 104,193 damage. The student received 298 usable fire presses, 231 ammo selections and 171 consumable activations. Each seat received opponent HP only at its own sightings. The fix changed 281 HP observations across 16 teacher games. Every game result and button label reproduced.

On 34,190 held-out decisions on Faust, the direct checkpoint matched 65 of the 86 labeled trigger presses and made 12,369 false presses. The calibrated checkpoint matched 15 and made 813 false presses. Discrete press counts use the exported actor's decisions. Probability metrics use the fitted probability before the validation-selected operating threshold is folded into the actor for play. The native test uses two Tier X lineups on Mines and Fort Despair, from both spawn sides against stock. The corrected checkpoints and receipts are under `runtime/tank-aware/end-to-end-20261201/verified-obs/`.

| Eight games against stock | Wins | Draws | Losses | Shots | Hits | Total team damage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Driving-imitation parent with its own combat outputs | 0 | 4 | 4 | 991 | 0 | 0 |
| Direct control after supervised training | 0 | 3 | 5 | 830 | 4 | 1,550 |
| Same policy after trigger calibration | 0 | 4 | 4 | 226 | 1 | 293 |

All 28 native game receipts, including four stock mirrors, reproduced their assigned equipped lineups. Across 114,061 living-seat decisions the calibrated model received zero rendered scope crops. Across its eight games the team changed selected ammunition 16,693 times and activated consumables 258 times. Its descriptive rating was −91 against stock at 100. With only two independently seeded map blocks the conservative 95% interval runs from −1,572 to 648. The 400-Elo target still needs fresh games.

On one recorded sniper view, both corrected actors changed their horizontal and vertical turret commands when only the scope crop was desaturated. Both kept the trigger released. Applying those two recorded commands in identical native openings produced differences of 2.43° horizontally and 3.79° vertically. Repeating one command reproduced the joint trace exactly. On a different player's replay, the frozen encoder and its auxiliary readout correctly distinguished five shaded and five plain points in one frame. The next test needs a current seat's own HUD and an observed response to its controls.

The Mac capture tool can locate the displayed sniper reticle without manual coordinates. On the 84 frames used to develop and check the detector, it returned a crop on four of seven known scoped frames, zero of 75 chase frames and neither of the two uncertain transitions. Its median detection time was 2.1 ms on this Mac, excluding capture and actor inference. A new capture needs independent verification.

The sections below record the design and earlier experiments, including the movement-only and synthetic training commands.

## What the actor knows about tanks

Give the actor the information a player can bring into a Blitz battle. The **vehicle card** combines the named tank model with explicit, versioned garage statistics. The name distinguishes tanks that look similar on paper. The numbers let experience on one tank transfer to another, including a type the learner has never played.

* **Own card.** Bind the tank to its selected garage configuration before spawn. Provide its class, tier, and the nominal front, side and rear armor of hull and turret as six distinct values. Proposed additional fields cover game mobility, gun depression and traverse arc, nominal HP, and the reference weapon's displayed characteristics. Include each additional field only after verifying its game UI meaning, units and configuration. Own current HP, reload state, hull/camera orientation, zoom and available supplies belong in the changing HUD observation.
* **Opponent card.** Use public model information attached to a personally observed marker when its identity is known at that time. Preserve the difference between a known tank type and a known fitted turret. For indistinguishable turret variants, expose only common known values or mark the affected fields unknown. An ambiguous but visible marker remains selectable. A lineup entry establishes match membership. Associating it with a point on the screen requires separate evidence. A later identification must first appear in the model input when it became visible to the player.
* **Compression.** For this build, use an eight-value learned embedding for each of 762 model IDs and a zero vector for unknown identity. Concatenate it with 24 normalized public values and 24 availability bits. A shared 56→32→16 network produces a vehicle representation. Feed the owner's representation directly to its recurrent input and each observed vehicle's representation to its own visual token. Initialize the ID table at zero. During training, drop the ID on half of training clips so the actor also learns to use the public stats. Fit normalization on the training split and store the versioned ID dictionary, field order, units, masks and normalization with the weights.
* **Coverage.** The Mac catalog contains nominal hull triples for 762/762 types, and nominal turret triples for 909/972 turret configurations. There are 180 vehicles with multiple turret options. Read each game part's declared `primaryArmor` keys in order. Missing turret values carry an unknown mask. The card describes the garage profile. The visible game rendering supplies local terrain, exposed vehicle shape and the shell-specific sniper shading. Together these let the actor learn when a position suits its own tank against a particular opponent. Hidden collision surfaces, other players' undisclosed equipment, current damage to unobserved modules and unseen positions stay outside the actor.

[Installed catalog reader](../solbreaker/practice_catalog.py) · [Roster validation](../solbreaker/bot_reference.py) · [Player-view input contract](../solbreaker/neural_player_view.py)

In the owner's BZ-166 replay the vehicle descriptor resolves the actual fitted turret. An opponent identified only as a BZ-166 gets its model's hull profile with the variable turret fields masked. A design check fed actual Grille 15 and Type 5 garage profiles through the untrained actor with a fixed test screen and the name embeddings suppressed. Swapping the owner's profile changed its recurrent state. Swapping a visible opponent's profile changed its target score. Swapping a concealed opponent's profile left the state identical. The later matched-game ablation tests whether this information improves play.

The proposed 24 stat slots are four class indicators, tier, six directional armor values, forward and reverse speed, hull and turret traverse speed, gun depression and horizontal arc, nominal HP, reference reload and damage, three loading-mechanism indicators, and magazine capacity. The planning probe populated class, tier and the supported armor fields from genuine game records. It masked the remaining slots. Preserve valid zeros, including a game-declared zero armor value.

## One decision cycle

| Component | Proposed interface |
| --- | --- |
| Visual inputs at 10 Hz | A 192×108 game view with minimap, and two 72×72 detail crops sampled from the original viewport. Center one crop on the displayed gun reticle. Use the previous identified focus for the second crop, with a minimap fallback. Bind coordinates to the active HUD layout and zoom. A failed detection has an explicit validity flag. |
| Own HUD and vehicle observations | Reserve 48 values for public HUD, observed pose, availability flags and previous controls. Prioritize the own minimap arrow, hull-to-view angle, view direction, HP, reload and ammunition. A centered or rotated minimap can provide relative offsets without establishing absolute map position. Up to six allies and seven visible rivals get distinct tokens with public fields, location in the displayed view, local image features and a vehicle card. |
| Memory | A wide-view CNN, a shared detail CNN and attention over available vehicle tokens produce 144 values for a 192-unit GRU. Maintain one state per living seat. Reset at a new battle, death or camera change. Record missing frames and elapsed simulation time. |
| Tactical choices at 1 Hz | Select a visible opponent or no target, and an 8×8 minimap goal or hold. These are intentions. The movement head decides how to steer. Keep the goal and target between tactical samples, and invalidate the displayed target association when contact is lost. Selecting an opponent does not automatically move the reticle or fire. |
| Game controls at 10 Hz | Separate categorical heads for horizontal and vertical camera input, forward/reverse, hull turn, trigger, zoom, ammo and consumables. Use game-relative inputs and public control availability. Camera, hull and trigger can act concurrently. Game physics continues to resolve movement, legal traverse, reload and impacts. |
| Critic | Encode each living seat's detached pre-action history into 96 values. Combine mean, maximum and alive fraction to predict one value for the team. The control policy runs independently of the critic. |

The physical significance of a game position comes from the combination of terrain on screen, hull orientation, the own card, observed opponent types and how the battle unfolds. Learn target priority from those same observations and game outcomes. Use the short-range clear-area rule as a separately tagged teacher while learning basic Blitz controls. Long-range game situations require a history of observations and their own validation.

The actor count includes 6,096 model-ID weights, 2,352 feature-encoder weights and 194,688 GRU weights. On the M4 Pro a float32, one-thread CPU forward pass on already-prepared tensors took a median **8.21 ms for seven seats** across 40 repeats. This is a sizing measurement. The earlier **407.3 matches/hour** came from the native four-second movement policy. Visual rendering, HUD extraction, observation transport, recurrent training and storage need an integrated benchmark. A seven-minute seven-seat rollout at 10 Hz uses about **2.55 GiB** even for just the uncompressed byte-sized wide images and crops on the learner side. Stream bounded chunks, measure lossless compression or verify deterministic regeneration, and avoid retaining a full night of raw frames.

## What the Hall of Fame replays can teach

A fixed local snapshot on November 29 contained **32 unique streams and arenas, 20 recorders, 14 recorder tank types, 134 distinct lineup tank types and 18 maps**. All 448 lineup entries joined to the Mac tank catalog. All 32 scorecards decoded, with 27 recorder wins and five losses. The existing Encounter extractor accepted 18 recordings, yielding 208 contiguous segments, 50,386 owner-position samples and 270 corroborated in-game shot-effect timestamps. Thirteen recordings failed the stream gameplay-code check and one failed the Encounter metadata check. Retain their independently verified scorecards. All archives contained event data, metadata and results. Sniper-view pixels require playback.

Ingest newly completed files in small immutable cohorts at epoch boundaries. Verify the version, original arena, stream digest and recorder. Keep all perspectives of an arena together. Reserve whole recorder groups for validation and an untouched test set. Quarantine newly arriving cross-split duplicates. Apply the original split to every derived clip, crop, action and label. Track coverage by vehicle type, turret certainty, mode, map and recorder. Name how many tanks were **driven** and how many were merely present in the lineups. Hall of Fame selection favors standout performances. Include ordinary wins and losses and weight matches or recorders so one prolific player cannot dominate.

| Evidence | Training use |
| --- | --- |
| Contiguous recorder positions and causal ally observations | Predict future own movement or a coarse map goal when the visible coordinate frame is calibrated. Compare against stationary and constant-velocity baselines. Motion alone cannot establish which keys were pressed. |
| Rendered recorder HUD clips | Learn terrain and minimap features, visible model-name associations, reticle location and displayed sniper shading. Sample ordinary travel, visible contacts, reloads and no-action intervals. |
| Corroborated game effects and ammo counters | Use as time-bounded auxiliary labels that a shot occurred. A shot effect or a missing effect cannot establish the physical trigger state at a particular frame. |
| Timestamped actual controls, or explicitly labeled synthetic lessons | Supervise the corresponding control heads only. Keep per-head masks, source and clock uncertainty. Leave unknown targets, buttons and camera motions unlabeled. |
| Final scorecards | Study cohort bias and calibrate outcome summaries. Never feed post-battle results into a deployed seat's observations. |

These 32 matches contain 2.52 hours of battle time. At their average duration, 535 full replays would take about 42 hours of single-client playback at 1×, before overhead. Start with selected windows and measure real export speed. If imported builds cannot play or seek reliably, train the eligible event-based objectives and queue the visual clips for a supported renderer. [Encounter extraction](../solbreaker/bot_demonstrations.py) · [Existing movement warm start](../solbreaker/neural_imitation.py)

## Overnight plan on the Mac

The following is an eight-hour **budget with decision points**. Replay playback and closed-loop native control are separate capabilities. Playback supplies a recording of what happened. An interactive learner needs its commands to determine what happens next.

| Budget from start | Work | Condition to advance |
| --- | --- | --- |
| 0–1 h | Freeze the architecture, data split, controls and evaluation seeds. Fit a balanced known batch from the short-range lesson, including the three-pixel off-center case, and run the vehicle-card checks below. | Require 16/16 correct button decisions on a prespecified 16-case diagnostic. On separately generated boards, beat the always-wait and ready-only baselines on balanced accuracy and beat the selected-panel midpoint on cursor accuracy. Retain the confusion matrix and denominators. |
| 1–3 h | In parallel with later replay arrivals, render a small stratified sample from the training split. Compare camera, timestamps, layout and crop coordinates against reviewed capture fixtures. Train the observation encoder on displayed HUD features and tracked movement. Train the goal head only on unambiguous, calibrated minimap labels. Evaluate at fixed sample counts. | Save checkpoint, optimizer, source manifest, per-head metrics and coverage. Test a different recorder and held-out tank family. A head with no genuine action labels gets an explicit zero count. |
| 3–6 h | Attempt one interactive **local native seat** with a synchronized game-equivalent display and exclusive control. Replay identical opening state and RNG with one changed control. Verify the resulting game camera/zoom, hull pose, selected ammo and actual projectile event independently. Test that changing a concealed opponent leaves observations unchanged. | Promote to seven batched seats only after a new checkpoint's actions visibly and causally change native play. If the display/input bridge or the offline learning gates are still incomplete, spend this budget on eligible offline clips, matched ablations, renderer alignment or the failing known case. |
| 6–8 h | If the bridge passes, time one room including rendering, collection and learning. Try two rooms only if training throughput improves while capture remains synchronized. Start with four complete games per visual update, freeze checkpoints, then allocate the remaining budget from measured games/hour. | Run evaluation in a separate seed namespace. If there are too few games, retain the previous baseline and report the sample size. If the pipeline is still offline, deliver held-out perception and imitation results plus the most specific remaining blocker. |

Keep the known native movement run as a baseline and smoke test for the contact curriculum. The new visual architecture needs its own runner for the full overnight job. Save model, critic, Adam, RNGs, opponent pool, environment/build and policy hashes, dataset cursor, action masks, applied controls, crop coordinates and batch progress atomically. A stop at a batch boundary followed by resume must reproduce the next update. Have the standalone process write wins/draws/losses, room count, rendering/rollout/optimizer times, storage use and checkpoints with Codex closed. The 400-Elo goal has a separate confirmation protocol.

Start a visual pilot with two optimizer passes per four complete games, Adam at 0.0001, a PPO clip of 0.2 and gradient norm clipping at 0.5. These are proposed initial settings. Store the behavior-policy target choice and actual crops so both passes replay the same observations. Promote a candidate only on a prespecified matched full-spawn evaluation against the frozen baseline. An inconclusive result keeps the candidate alongside the baseline.

## Self-play and fair tests

* Train with recurrent multi-agent PPO and one terminal team utility, initially **1 for a win, 0.05 for a draw, 0 for a loss**. For the first complete-game visual batches use an undiscounted terminal return with a per-tick value baseline. Four hundred and twenty seconds at 10 Hz has 4,200 decisions, so silently retaining an old per-decision discount would erase early credit. Use contiguous windows with causal burn-in. Compute a clipped log-probability ratio per living seat over only the actions sampled at that cadence. Count the critic loss once per team tick. Keep offline imitation losses separate from on-policy data. [Cooperative PPO research](https://arxiv.org/abs/2103.01955)
* Mix ordinary spawns with legal first-contact starts from day one. Both teams hand off together, and the scripted prefix earns no PPO credit. Rotate stock, win-seeking and archived neural opponents. Move the handoff earlier, then entirely to spawn as the learner begins creating its own engagements. In prior matched Fort Despair games, ordinary starts gave zero shots twice and first-contact starts gave 15 and 25 shots. All four drew. Use contact rate and learned-control use as diagnostics. Rank by full-game results. [Verified native curriculum](NEURAL_PLAYER_VIEW.md) · [Curriculum research](https://proceedings.mlr.press/v78/florensa17a.html)
* **Vehicle-card tests.** Keep the image and dynamic HUD fixed. Changing the public own profile must reach the model, while changing a concealed tank or an unknown field must leave outputs identical. Permuting visible marker slots must permute target scores consistently. Compare full cards, stats only, name only and cards removed on identical games with identical real tanks and loadouts. Repeat with withheld vehicle families and public names masked. Check game outcomes by own tank and observed opponent. Examples with the same terrain and different tank profiles can test whether a learned model chooses different positions. A difference from randomly initialized weights establishes wiring only.
* **Native evaluation.** Use fresh seeds, matched and equipped Tier X lineups, two compositions and both spawn sides. Compare the archived bot, a scripted controller with the same available controls, and the visual challenger against the same stock and win-seeking opponents. Three opening blocks give 72 separate development games across those combinations. Report outright wins, draws and losses, plus stock-anchored Elo (stock 100) with uncertainty clustered by opening block. Three blocks give weak uncertainty estimates. Preserve the best confirmed model and reserve fresh games for any later strength claim.

## Run the offline trainer

The first implementation trains a shared recurrent Blitz actor on continuous recorder trajectories. It also provides a separate synthetic HUD lesson with a saved visual checkpoint. The two objectives use separate fits. The game supplies a garage model ID, class, tier and nominal hull and verified turret statistics for the driven tank. Each numerical field has a known bit. The event-only cohort has no pixels or observed rival vehicle cards. Its recorder coordinates come from telemetry. Live visual play would require deriving observations from the game view at the precision a player can see.

The forecaster predicts the tank's displacement over the next four seconds. A 386-parameter auxiliary head predicts a residual relative to continuing at the prior four-second velocity. Its gradients update the shared card encoder, HUD encoder and 192-unit GRU. The actor has 264,334 parameters and the separate team critic has 43,489. The forecast objective supplies zero human driving, trigger or targeting labels. A lower forecast error earns no gameplay rating.

Run these commands from the repository root in the project's Python environment. Start with a fresh output directory when building a cohort. The extraction verifies supported 11.22 Encounter archives and writes a private manifest that binds every accepted sequence to its source. Existing archives stay in their original directory.

```sh
py="$PWD/.venv/bin/python"
source_replays="$HOME/Downloads/training replays"
game_resources="/Applications/World of Tanks Blitz.app/Contents/Resources"

# Build a new cohort if one is needed. The November 29 snapshot is already in replays.
"$py" -m solbreaker.neural_tank_replays --source "$source_replays" \
  --game "$game_resources" --output runtime/tank-aware/replays-next

# Standalone eight-hour run on a frozen cohort, using a new run directory.
"$py" -m solbreaker.neural_tank_overnight start --detach --recorder-check \
  --data runtime/tank-aware/replays --source "$source_replays" \
  --game-resources "$game_resources" --run runtime/tank-aware/overnight-next --hours 8

# Inspect, stop at a checkpoint, and resume the November 29 job.
"$py" -m solbreaker.neural_tank_overnight status --run runtime/tank-aware/overnight
"$py" -m solbreaker.neural_tank_overnight stop --run runtime/tank-aware/overnight
"$py" -m solbreaker.neural_tank_overnight resume --detach --run runtime/tank-aware/overnight
```

A bounded run keeps its original deadline across pauses. To keep accepting new replays until you stop the worker, resume the existing run with `--watch`, even if its original deadline has passed.

```sh
"$py" -m solbreaker.neural_tank_overnight resume --watch --detach --run runtime/tank-aware/overnight
```

The run remembers watch mode. Use the same `stop` command to pause it at a checkpoint and `resume --detach` to continue watching. Keep the Mac logged in. A detached watch allows the Mac to sleep between fits and checks for arrivals after wake. It prevents idle sleep while running a fit. A detached bounded run prevents idle sleep throughout its time budget.

The detached worker uses a temporary macOS login-session service, writes progress and logs under the run directory and makes zero LLM calls. A pending macOS Downloads prompt appears in worker status as `waiting-for-folder-access`. The worker also accepts new finished replays in its private project directory, `overnight/incoming/` under the run parent. This inbox remains available while an external-folder prompt is pending. A denied or missing directory can be retried after access becomes available. Eight eligible new training games trigger a new comparison on the expanded immutable cohort. Existing validation, independent test and held-out model groups stay fixed.

```sh
# Reproduce just the first comparison, or resume it after Ctrl-C.
"$py" -m solbreaker.neural_tank_training start --data runtime/tank-aware/replays \
  --run runtime/tank-aware/repeat --steps 32 --epochs 48 --patience 8
"$py" -m solbreaker.neural_tank_training resume --run runtime/tank-aware/repeat
"$py" -m solbreaker.neural_tank_training status --run runtime/tank-aware/repeat
"$py" -m solbreaker.neural_tank_training score --run runtime/tank-aware/cohort-00 --mode full --split validation

# Independently fit the fixed flat-HUD diagnostic and held-out-board experiment.
"$py" -m solbreaker.neural_tank_lesson --output runtime/tank-aware/lesson-repeat
"$py" -m solbreaker.neural_tank_paired_lesson --output runtime/tank-aware/paired-repeat
```

Each comparison fits four actors from the same initialization and samples the same clips in the same order. Each arm receives full vehicle cards, stats only, model name only, or neither. This first comparison exposes the designated input for each entire clip. The proposed random name-dropout policy is a separate experiment. A clip holds eight consecutive one-second observations from one recording segment. The first four warm up the recurrent state and the last four contribute four-second endpoint labels. Training samples games uniformly. Development error gives each game equal weight. The validation error picks the best epoch of each arm and training stops after eight epochs without improvement. Independent test and vehicle-model partitions stay sealed. The optional recorder comparison holds one entire training recorder aside per fold. It compares the full-card and card-free models at the prespecified **final epoch 20** for both arms, with a maximum of eight folds.

The fit saves model and optimizer state, RNG state, configuration, data fingerprint, progress, and each arm's best full forecaster and deployable actor/critic archive. The latter omits the training-only forecast head. A real stop at update 20 and resume through update 50 reproduced every model and Adam tensor and the CPU RNG of an uninterrupted run. Eleven actor tensors changed from initialization. The team critic received no updates.

### First Mac results

Of 34 frozen archives, 19 supported Encounter replays had enough continuous motion. Thirteen games from eight recorders supplied training, two games from two further recorders supplied validation, two games formed the independent test, and two were reserved for a held-out vehicle model. The four fits used 3,584 optimizer updates in 159 seconds total on the Mac. Their best validation epochs all happened to be 20. The table uses identical timestamps for all predictors within each column. The personal sample contains ten additional games from a single independent recorder and no overlapping arena. Smaller numbers represent better forecasts.

| Four-second predictor | Hall of Fame validation, 252 positions | Supplied personal replays, 928 positions |
| --- | ---: | ---: |
| Remain stationary | 20.61 m | 14.62 m |
| Continue prior velocity | 18.97 m | **11.04 m** |
| Learned, full card | **16.11 m** | 11.72 m |
| Learned, stats only | 16.12 m | — |
| Learned, name only | 16.13 m | — |
| Learned, cards removed | 16.13 m | 11.61 m |

On the two development games the forecast with cards beat constant velocity on each game. On the ten personal replays it beat velocity in three. The difference between complete cards and no cards is too small here to establish a benefit from knowing armor. A further comparison excluded each of the eight original training recorders in turn. Over 1,472 scored positions, giving each recorder equal weight, the errors were 13.64 m with cards, 13.80 m without cards, and 13.80 m for constant velocity. Full cards beat the card-free model on seven of eight recorders and constant velocity on four of eight. This small movement result supports retaining the card inputs for later tests. All three comparisons leave actual armor positioning and battle outcomes unmeasured.

The original visual lesson solved 12 of 16 prespecified button decisions. All four same-tile three-pixel offsets led to a false press. A separately trained actor on 48 new boards achieved 81.29% balanced button accuracy against 67.74% for the ready-lamp baseline. It selected the correct tile in 162/180 examples, compared with 144/180 for leaving the cursor in place and 10/180 for selecting the panel midpoint. Its overall promotion gate required both experiments to pass. A follow-up held the actor and decision threshold fixed and changed the training loss to explicitly distinguish paired examples from the same board. It scored 16/16 on its known-case diagnostic. A separately fitted checkpoint achieved 101/108 decisions on 18 fresh boards, with 93.75% balanced accuracy versus 87.5% for readiness alone. Five of 18 three-pixel offsets still triggered a press. This follow-up covered horizontal offsets on generated close-range panels and trained the button decision only.

Native verification used the stock Mac client to render three official game replays. The player-view loader decoded 82 genuine frames, including six zoomed frames, from three distinct recorder partitions. Four continuous clips averaged 3.97 frames per second. These are playback observations with zero verified human control labels. The visual checkpoints have played zero controllable native matches. Local interactive graphical 11.22 battles still require compatible live battle entity definitions. The earlier native movement benchmark and the stock-anchored 400-Elo target remain separate. [Native build evidence](SOURCES.md)

## Run native training-room games with frozen actor weights

The headless evaluator installs the tank actor as the exclusive driver for seven local seats. The other seven run the ordinary stock controller. Both teams receive identical Tier X vehicles and equipment at each opening. Each checkpoint receives the same two lineups and both spawn sides on each map. The evaluator also runs one stock mirror per map and lineup. Each game writes a native scorecard, per-tank distance, shot and damage counts, and a receipt of the actor's inputs.

This measures the policy with **game telemetry and no rendered viewport**. The actor receives its own garage card, causal movement history, allied minimap information and personally observed rival identities. Numeric marker fields without a verified mapping and all three image embeddings are unavailable. Tactical target and map-goal choices condition the fast heads at 1 Hz. The actor supplies game controls at 10 Hz through the normal local player command handler. Drive, turn, ammunition, consumables and fire inputs reach the game. The two camera outputs request manual turret traverse and gun elevation as fractions of each tank's in-game joint speed. The adapter has no camera pixels, zoom, target lock or stock aim assistance. A fire request produces a shot only when the ordinary game rules allow one.

The supervised movement checkpoint optimized an auxiliary four-second displacement readout. This evaluation loads the actor's shared recurrent weights and runs its game-control heads directly. Those output weights retained their initialization during the movement fit. The separate synthetic button checkpoint was trained independently. The headless run does not combine its weights with the movement checkpoint.

From the repository root, the following commands reproduce the November 30 pilot and test one seat's control of the simulated hull. Choose a new output path when evaluating a different opening protocol or code revision.

```sh
py="$PWD/.venv/bin/python"
game="/Applications/World of Tanks Blitz.app"
runs="runtime/tank-aware/overnight"
"$py" -m solbreaker.neural_tank_rooms --game "$game" \
  --model current "$runs/fit-006/best-full-46.npz" \
  --model previous "$runs/fit-005/best-full-22.npz" \
  --model initial "$runs/fit-006/initial.npz" \
  --maps fort rudniki --seed 2026113001 --workers 3 \
  --output runtime/tank-aware/room-pilot/series
"$py" -m solbreaker.neural_tank_room_probe --game "$game" \
  --model "$runs/fit-006/best-full-46.npz" \
  --output runtime/tank-aware/room-pilot/control-proof-repeat.json
```

The control check runs a four-second opening three times. It records the selected seat's actions, replays them unchanged, then changes only its drive input after the first second. The other thirteen stock seats use the same opening and RNG throughout. The receipt includes each comparison and the measured difference in native hull positions.

## Learn driving buttons from a frozen teacher

The driving pilot starts from the replay-trained tank actor. It records the archived Win-seeking bot in local Tier X games against stock. At each 10 Hz decision the recorder saves the student's available observations after perception, then records the drive and turn flags actually consumed by physics on that tick. Missing and conflicting labels are masked per axis. The other six control heads receive no labels. One repeat of a recorded game with recording disabled reproduced every starting vehicle, both scorecards and all 13,309 ticks.

The Mac pilot used eight training games on Desert Sands and Canyon, two validation games on Mayan Ruins (`rock`) and two held-out games on Rockfield (`karelia`). Every game in a partition stayed together, including all seven seat histories. The fitter saw 219,784 training labels across 109,892 living-seat decisions. Each of 16 epochs took 96 steps with batches of 256 examples. The best validation epoch was 13. Only the six rows for the two three-way decisions could change, totaling 1,362 parameters in the 264,334-parameter actor. The complete recurrent actor still runs in each game. On the two held-out sides of one opening, mean per-game balanced recall rose from 33.1% to 43.2% for drive and from 33.3% to 36.5% for turn. Both buttons were correct together 43.2% of the time. Always choosing neutral on both scored 43.5%. Frames within a game are highly correlated.

These commands reproduce the demonstration, fit, held-out score and matched native evaluation. Use a new directory for a new experiment. Rerunning the same collection or evaluation resumes finished rooms. Rerunning an interrupted fit restores the last completed epoch. The stock-combat arm uses the student for driving while ordinary stock AI handles combat. The direct arm uses all eight of the student's control heads. The `--teacher-archive` arm runs the original frozen teacher. Four stock mirrors provide controls for the two maps and lineups.

```sh
py="$PWD/.venv/bin/python"
game='/Applications/World of Tanks Blitz.app'
archive=runtime/neural-self-play/pilot
initial=runtime/tank-aware/overnight/fit-010/best-full-19.npz
pilot=runtime/tank-aware/teacher-repeat
"$py" -m solbreaker.neural_tank_room_demos --game "$game" --baselines-from "$archive" \
  --training-maps desert_train canyon --validation-maps rock --test-maps karelia \
  --seed 2026120107 --workers 1 --output "$pilot/demos"
"$py" -m solbreaker.neural_tank_button_imitation fit --demos "$pilot/demos" \
  --initial "$initial" --output "$pilot/imitation"
"$py" -m solbreaker.neural_tank_button_imitation score --demos "$pilot/demos" \
  --initial "$initial" --output "$pilot/imitation"
"$py" -m solbreaker.neural_tank_rooms --game "$game" \
  --model replay "$initial" --model imitation "$pilot/imitation/student.npz" \
  --with-stock-combat --teacher-archive "$archive" --maps fort rudniki \
  --seed 2026120191 --workers 1 --output "$pilot/rooms"
```

The completed native comparison used Fort Despair and Mines. Each candidate faced stock eight times. The four stock-mirror repeats in a second process produced identical scorecards. Distances are per tank per game. Damage is per team per game.

| Controller | Wins | Draws | Losses | Distance | Damage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replay actor, all controls | 0 | 5 | 3 | 0.01 m | 0 |
| Imitation actor, all controls | 0 | 1 | 7 | 139.70 m | 0 |
| Replay actor driving, stock combat | 1 | 6 | 1 | 0.01 m | 8,936 |
| Imitation actor driving, stock combat | 1 | 6 | 1 | 140.64 m | 10,634 |
| Frozen Win-seeking teacher | 5 | 3 | 0 | 417.05 m | 10,872 |

The imitation actor changed native driving. Its unsupervised combat heads scored zero hits in 1,021 shots. With stock handling combat the added movement produced more damage, with the same aggregate game results. On these two opening blocks the historical teacher's descriptive stock-anchored Elo was 355, with a conservative 95% interval from −385 to 2,256. The teacher remains the baseline.

## Test the zoom and timing lesson on a synthetic board

The headless room currently supplies no rendered scope view. The local 11.22 replay captures include six visible zoomed frames, with no synchronized original button labels or measured on-screen ring radius. The following small offline exercise uses a 5×7 board with explicit clear, blocked, background and unknown tiles. Its labels can be inspected without launching the game.

The teacher chooses a central cell of the largest rectangle made entirely of clear cells. A convex union of whole square cells on this grid is a rectangle. The teacher requests zoom on entry, waits for the selected cell and a ready indicator, then emits one button press when more than 80% of the displayed disk is clear or its radius has visibly settled after shrinking. Exactly 80% waits for further evidence. All cells inside the disk contribute to its area, including background and cells beyond the board. Unknown disk cells mask the decision. The plateau test uses five or more observations spanning at least 400 ms. A matching toy event acknowledges the press and prompts zoom-out. These are definitions for the synthetic exercise. Continuous shapes and game UI timings require separate measurements.

```sh
py="$PWD/.venv/bin/python"
"$py" -m solbreaker.neural_tank_board_teacher --output runtime/tank-aware/board-repeat
"$py" -m solbreaker.neural_tank_board_readout --output runtime/tank-aware/readout-repeat
```

The teacher produced 38 acknowledged presses and 120 supervised waits in 41 examples. Its independent button and zoom learner trained on 256 boards and scored once on 128 unseen board geometries. It recognized 92 of 118 presses and 580 of 682 waits, yielding 84.0% overall and 81.5% balanced accuracy. Always waiting scored 85.25% overall. For zoom it recognized 128/128 entry requests, 117/118 exits and 2,251/2,254 holds. The exercise supplies an explicit start cue and a synthetic acknowledgment. These scores measure decisions along authored sequences. None of these heads has been evaluated on a rendered private-room battle.

A separate 37,921-parameter convolutional model learns which of the 35 cells to select. It trained on 4,096 authored boards and was evaluated on 1,024 distinct boards, with translated and mirrored copies grouped before splitting. It matched the teacher's exact center on 919 boards (89.75%). The strongest simple comparison, choosing the densest clear 3×3 neighborhood, scored 312/1,024 (30.47%). All 105 other learned choices landed on clear cells. On the reserved board with a blocked middle cell, it selected the center of the right-hand rectangle. The left-hand rectangle was equally large and won the teacher's tie-break. Both choices avoided the middle cell.

```sh
.venv/bin/python -m solbreaker.neural_tank_tile_imitation train --output runtime/tank-aware/tiles-repeat
```

The [native combat trainer](NEURAL_BLITZ_COMBAT.md) provides a separate supervised and on-policy path for choosing a visible game opponent or waiting in actual headless Tier X matches. It uses stock game aiming and a shared roster-choice network. Its checkpoints have a different input and action schema from the 264,334-parameter tank actor above.

## Check which human replays can teach each task

Run this read-only audit against a replay inbox. The optional frozen dataset supplies stable battle identities so the report can count genuinely new games. The output contains aggregate counts.

```sh
.venv/bin/python -m solbreaker.bot_replay_choice_audit "$HOME/Downloads/training replays" \
  --reference runtime/tank-aware/overnight/data-019
```

The 535-file December 1 inbox contains 535 distinct battles. The archive metadata identifies 510 as bonus type 1. Of those, 262 use in-stream gameplay code 1. The current movement decoder supports code 0, leaving 248 candidates. Fifteen lack a complete owner or period sequence, and one lacks the required movement or vehicle teams. The remaining 232 match all 232 accepted battles in the earlier 529-file dataset by stable arena identity. All six arrivals use gameplay code 1.

The 232 accepted replays contain 2,914 confirmed recorder projectiles. At 2,371 of those events the client had received state for at least two live opponents. Impact feedback can identify a recipient afterward. The supported replay decoders leave the player's opponent nomination and the full set personally visible at the prior decision time unknown. The audit therefore supplies zero labels for the combat ranker. Training on its native decision log provides those fields directly.

On the historical ten-game sample from one recorder, the four-second movement forecast averaged 10.88 game metres of error for fit-019, 10.80 m for fit-006 and 11.04 m for constant velocity. Fit-019 trained on 226 games, up from 119 for fit-006. It beat fit-006 in four of the ten games and constant velocity in six. The comparison used 232 clips and 928 scored positions reconstructed from the saved trajectories and equipment. Every per-game score from the earlier fit-006 evaluation reproduced within 0.000002 m. The evidence for battle strength comes from paired native matches.
