# Train a seven-tank recurrent policy

The standalone trainer runs full headless 7v7 Encounter games with Solbreaker's native server physics and an owned Blitz installation. PyTorch runs both inference and multi-agent PPO locally. Training has no account, Codex, LLM, Wargaming service or internet dependency after setup. The official Blitz client can remain closed.

The Mac pilots compare four controllers in side-swapped native battles. The corrected configuration gives both the neural and same-menu scripted teams active combat supplies. [Corrected pilot](NEURAL_SUPPLIES.md) · [First pilot and throughput](NEURAL_PILOT.md) · [Subsequent checkpoint comparisons](NEURAL_CONTINUATION.md)

## Start on the Mac

Use the prepared checkout and virtual environment. On a fresh machine, complete the repository's normal native server setup, then install PyTorch in its Python environment. The first pilot used Python 3.12 and PyTorch 2.15.0. For a Windows GPU, select the compatible CUDA build using the [PyTorch installer](https://pytorch.org/get-started/locally/).

```sh
cd /Users/tianlehe/Documents/ChatGPT/rat
py=.venv/bin/python
game='/Applications/World of Tanks Blitz.app'
runs=runtime/neural-self-play
```

New training runs give the neural and same-menu scripted teams the native shell-selection, adrenaline and recovery controllers. Stock and Win-seeking keep their historical behavior. The actor retains its movement choices during contact. On this Mac, the following command starts a fresh 128-match run from the preserved pilot weights, with a new Adam optimizer and frozen opponent pool. Use a new output directory.

```sh
initial=$("$py" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"state.json").read_bytes())["model"])' "$runs/pilot")
"$py" -u -m solbreaker neural train --game "$game" --run "$runs/supplied-repeat" \
  --baselines-from "$runs/pilot" --initial-policy "$initial" --combat-controller supplies \
  --maps rudniki fort desert_train canyon --seed 582143 --workers 8 --games-per-update 8 --matches 128 --device cpu
"$py" -u -m solbreaker neural evaluate --game "$game" --run "$runs/supplied-repeat" \
  --output "$runs/supplied-repeat-eval" --maps holland lagoon plant --seed 719384 --blocks 3 --workers 6
```

The evaluator plays 96 separate native matches, comparing the existing Win-seeking bot, the script, the supplied initial actor and the actor after training. The report includes each team's equipped item uses and shell switches. Resuming a run restores its recorded controller. An archived run with no controller setting uses the original stock combat behavior.

### Reproduce the original pilot

To reproduce the warm start, run the following command in a **new output directory**. It reads the replay extraction under `runtime/bot-learning`. To regenerate the extraction from the local replay manifest, use `bot-train --inputs runtime/bot-learning/source-files.json --game "$game" --output-dir <new-directory> --save-demonstrations --save-team-activity` and use that directory with `--data-dir`.

```sh
"$py" -m solbreaker neural warm-start --game "$game" --data-dir runtime/bot-learning --output "$runs/warm-start-repeat"
```

Start a fresh copy of the 128-match pilot. The existing initial model and two frozen incumbent assets are already present on this Mac. Omit `--initial-policy` to use a seeded random initialization. A transferred benchmark kit supplies incumbent assets through `--baselines-from saved-run`.

```sh
"$py" -u -m solbreaker neural train --game "$game" --run "$runs/pilot-repeat" \
  --baselines-from "$runs/pilot" --initial-policy "$runs/warm-start/model.npz" --seed 83175 --combat-controller stock \
  --maps rudniki fort desert_train canyon --workers 8 --games-per-update 8 --matches 128 --device cpu
```

Press **Ctrl-C** in the foreground to interrupt. The run saves completed games in the open batch. Resume restores the committed actor, critic, Adam moments, random generator, pending opening schedule and frozen opponents. Match targets are absolute. This command stops once the run contains 128 training games.

```sh
"$py" -u -m solbreaker neural resume --game "$game" --run "$runs/pilot-repeat" --workers 8 --matches 128
```

## Continue overnight and preserve an evaluated checkpoint

Use Terminal on the Mac to resume the corrected 128-match run with its learned weights, Adam moments, saved RNG and frozen opponents. The separate evaluation directory preserves the checkpoints used for comparison.

```sh
cd /Users/tianlehe/Documents/ChatGPT/rat
nohup caffeinate -i .venv/bin/python -u -m solbreaker neural resume \
  --game '/Applications/World of Tanks Blitz.app' --run runtime/neural-self-play/supplied-pilot/overnight-ready --workers 8 \
  </dev/null >>runtime/neural-self-play/supplied-pilot/overnight-ready/overnight.log 2>&1 &
```

Use `.venv/bin/python -m solbreaker neural status --run runtime/neural-self-play/supplied-pilot/overnight-ready` to inspect the latest update. Replace `status` with `stop` to finish the current update and exit. The older `runtime/neural-self-play/overnight-ready` directory resumes the historical combat configuration.

A running trainer advances `state.json` and eventually prunes older model and Adam files. To preserve a confirmed result, keep its evaluation directory and make a working copy of the **stopped** training directory. If it is running, use `neural stop --run <directory>` and wait for that process to exit after its current batch. The example continues the pilot on the same Mac with its saved Adam state. Set `source_run` to another confirmed run to continue that checkpoint.

```sh
runs=runtime/neural-self-play
source_run="$runs/pilot"
overnight="$runs/pilot-overnight"
.venv/bin/python -c 'import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2])' "$source_run" "$overnight" &&
  nohup caffeinate -i .venv/bin/python -u -m solbreaker neural resume \
    --game '/Applications/World of Tanks Blitz.app' --run "$overnight" --workers 8 \
    </dev/null >>"$overnight/overnight.log" 2>&1 &
```

The copy command requires a new destination. `nohup` keeps the trainer attached to its log when Terminal closes, and `caffeinate -i` prevents idle system sleep. Omitting `--matches` lets training continue until stopped. Use these commands in a new Terminal at the repository root.

```sh
overnight=runtime/neural-self-play/pilot-overnight
.venv/bin/python -m solbreaker neural status --run "$overnight"
tail -f "$overnight/overnight.log"
# Run this separately to finish the current update and exit.
.venv/bin/python -m solbreaker neural stop --run "$overnight"
```

Each update records its plan, game receipts and metrics. The latest batch retains full experience, its starting policy, Adam state and RNG. The opponent pool retains the initialization plus up to seven frozen successors. Evaluate later checkpoints in fresh output directories to preserve earlier results.

## Policy and learning objective

One actor with **254,025 trainable parameters** runs all seven seats. Each live vehicle has its own 192-unit GRU state. Its 130 inputs describe its own HUD, friendly minimap slots, personally spotted enemies, and the legal destinations. Small vehicle encoders and attention pool friendly and observed opposing vehicles separately. Every four seconds the actor selects hold or one of eight compass destinations, masked to the reachable local chassis graph. The existing driver follows that waypoint even when enemies are visible. Vehicle momentum, traffic, aiming, combat, equipment and consumable effects remain part of the native simulation.

The **46,849-parameter team critic** pools the seven friendly observations to estimate a single team value. Its output supplies the training advantage. The deployed actor chooses from its own observation and memory. Training samples actions, while the pilot evaluation uses the highest-probability legal action.

The sparse terminal utilities are **1 for a win, 0.05 for a draw and 0 for a loss**. PPO uses Adam at 0.0003, three epochs per update, 16-decision recurrent windows, a 0.2 clipping threshold, discount 0.99 and GAE lambda 0.95. Each complete native game counts once in the outcome log. Longer matches contribute more decision windows to PPO. The scheduled opponents rotate among stock, the frozen Win-seeking incumbent, and an independently frozen neural checkpoint. Eight games per update and a snapshot every fourth update were fixed for the pilot.

Imitation uses human opening movement from replay IDs assigned to training. The collector requires all seven friendly starts to match distinct authored scene pads, then reconstructs the native opening observation and legal menu. Each four-second target needs continuous samples and a uniquely supported reachable heading or an observed stationary interval. The simulated Tier X lineups can differ from the human vehicles. These labels describe the opening, with no claim about human intentions later in the battle.

## Initialize from native teacher games

This example records the frozen Win-seeking team playing stock in 32 ordinary Tier X games. Four games per map cover both lineups and both starting sides. The collector labels a seat only when its observed four-second motion supports a legal destination or hold. The fit retains unlabeled frames as recurrent context and trains on eligible labeled choices. The eight games on `karelia` and `rock` are reserved for validation.

```sh
demos="$runs/incumbent-imitation/demos"
fit="$runs/incumbent-imitation/fit-repeat"
"$py" -m solbreaker.neural_incumbent_teacher --game "$game" --baselines-from "$runs/pilot" \
  --output "$demos" --training-maps rudniki fort desert_train canyon pliego lumber \
  --validation-maps karelia rock --games-per-map 4 --seed 676031 --workers 2
"$py" -m solbreaker.neural_teacher fit --demos "$demos" --output "$fit" \
  --seed 387018 --epochs 12 --augmentation d4
```

To imitate the existing same-menu script's exact choices, collect its games with the command below and pass that output to the same `fit` command, using a fresh fit directory. Both collectors can resume their own saved schedule.

```sh
"$py" -m solbreaker.neural_teacher collect --game "$game" --output "$runs/scripted-imitation/demos" \
  --training-maps fort rudniki desert_train --validation-maps canyon --games-per-map 1 --seed 387018
```

The fitter writes `model.npz` for `neural train --initial-policy` and `report.json` with per-action counts, hold/move confusion and personally visible-contact agreement. `--augmentation d4` averages each training update across the eight rotations and reflections of the minimap. Validation uses original coordinates. Teacher agreement measures imitation. Use matched native games to measure wins and draws.

For projected incumbent demonstrations, `--loss-weighting bout` gives each contiguous trusted sequence of holding or moving equal total weight within its room. A missing label, forced choice or death ends the sequence. The actor still sees every available observation in order. Compare exact movement directions at the first decision of a sequence alongside the native game outcomes.

## Evaluate and verify movement

```sh
"$py" -u -m solbreaker neural evaluate --game "$game" --run "$runs/pilot" \
  --output "$runs/legacy-evaluation-repeat" --workers 6 --maps holland lagoon plant --seed 719384
"$py" -m solbreaker.neural_contact --game "$game" --model "$runs/warm-start/model.npz" \
  --combat-controller stock --output "$runs/contact-proof-repeat.json"
```

Each opening block uses two different matched Tier X compositions and both starting sides, with identical initial vehicles, equipment and poses across controllers. The incumbent, fixed same-menu script, initial neural model and trained model each face stock and the incumbent. The menu script selects the legal location nearest the visible flag and holds inside it. Evaluation uses a disjoint native seed range and never feeds trajectories back to PPO. All training and evaluation matches are headless Solbreaker native games.

The chess-scale Elo fit anchors stock at 100 and scores a draw as one half. It groups the four games sharing an opening, reports simultaneous 95% intervals, and excludes incumbent-against-itself from the rating fit. A small pilot can produce wide or open-ended intervals. Keep this set for engineering comparisons. Use fresh opening blocks and a frozen checkpoint for a later 400-Elo claim.

## Compare the Mac and the RTX 5060

The saved-batch benchmark replays exactly one multi-game update from the stored inputs, starting model, Adam and RNG. It performs an untimed warm-up and three timed updates. The end-to-end benchmark runs four complete games and two learning updates with a fixed seed. Both documented end-to-end commands also load the same byte-identical initial model and incumbent assets. It records both wall-clock throughput and native ticks, map geometry and lineup fingerprints. Native games with differing resources, match duration, or initial fingerprints are different realized workloads. Exact saved-batch replay is independent of the game installation.

The original 128-game pilot kit is on the Mac at `runtime/neural-self-play/benchmark-transfer.zip` (11,789,092 bytes, SHA-256 `9f485502cfd2e198b196b1e657191cfeda31c97ef5f9c4610c1ca6d404e1c092`). Copy this ZIP from the Mac checkout to the RTX machine using a shared folder or USB drive. The kit is generated locally under the Git-ignored `runtime` directory. It contains numeric experience, model and optimizer checkpoints, and incumbent weights. Solbreaker source and game assets come from the separate installations.

To create a new kit from a stopped run, use `export-batch` with an unused filename and keep the SHA-256 it prints. The commands below also benchmark the Mac.

```sh
"$py" -m solbreaker neural export-batch --run "$runs/pilot" --output "$runs/benchmark-transfer-repeat.zip"
"$py" -m solbreaker neural benchmark-update --run "$runs/pilot" --device cpu --repeats 3
"$py" -m solbreaker neural benchmark-update --run "$runs/pilot" --device mps --repeats 3
"$py" -m solbreaker neural benchmark-native --game "$game" --run "$runs/benchmark-native-repeat" \
  --baselines-from "$runs/pilot" --workers 2 --device mps
```

On Windows, place the transferred file in the checkout as `benchmark-transfer.zip` and compare its PowerShell hash below with the Mac hash for that specific file. Use the same source revision and CUDA-enabled PyTorch. The saved-batch test needs the Python environment and the archive. For the native games, set `$game` to an owned compatible resource installation and compare resource version, map hashes, lineup entries and ticks across machines.

To use the Mac pilot's exact 11.22 resources on the PC, copy your own `World of Tanks Blitz.app` folder with its `Contents/Info.plist` and `Contents/Resources` intact. Set `$game` to that folder, for example `D:\Blitz\World of Tanks Blitz.app`. The Windows simulator reads the bundle as data. The example below uses a Windows depot instead.

```powershell
Get-FileHash .\benchmark-transfer.zip -Algorithm SHA256
Expand-Archive .\benchmark-transfer.zip -DestinationPath .\runtime\neural-bench
. .\tools\windows_python.ps1
$py = Get-SolbreakerBundledPython
if (-not $py) { $py = '.\.venv-gui\Scripts\python.exe' }
$batch = '.\runtime\neural-bench\saved-run'
$game = 'C:\Games\World of Tanks Blitz'
& $py -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
& $py -m solbreaker neural benchmark-update --run $batch --device cuda --repeats 3 --output .\runtime\rtx5060-update.json
& $py -m solbreaker neural benchmark-native --game $game --run .\runtime\rtx5060-native --baselines-from $batch --workers 2 --device cuda
```

## Continue learning from the pilot

A new run can use full-match credit for terminal wins. With `--gamma 1 --gae-lambda 1`, the critic learns the final team utility at each decision, and PPO uses that utility minus the estimated team value for its advantage. The historical pilot and resumed checkpoints retain the original 0.99 and 0.95 settings. The longer credit horizon increases the variance across games.

The policy that collected the final pilot batch sampled its most probable legal move on 14.22% of 3,264 decisions with a choice. On those same observations, the final checkpoint assigned its most probable move a mean probability of 12.90%. The following initializer increases the probability of following that move during exploration. It rescales the actor’s output projections, verifies unchanged greedy choices on the retained batch and saves a separate model. A fresh `neural train --initial-policy` imports the specified actor and critic and creates a new Adam optimizer, RNG sequence and opponent pool. This applies to both calibrated and teacher-fitted initializers. Use `neural resume` on the original run or a stopped copy when you want the exact learned Adam moments, training RNG and frozen opponents.

For a new run, `--frozen-neural-opponent greedy` makes the frozen neural opponent take its most probable legal action. The learner continues to sample from its current policy. The default `sample` also samples the frozen neural opponent. Stock and Win-seeking games keep their own controllers. This setting is stored at run creation and retained on resume. The example below uses the historical sampled-opponent setting. For a teacher-initialized run, use `--initial-policy "$fit/model.npz" --frozen-neural-opponent greedy` with a fresh run and evaluation directory.

```sh
py=.venv/bin/python
game='/Applications/World of Tanks Blitz.app'
runs=runtime/neural-self-play
"$py" -m solbreaker.neural_exploration --run "$runs/pilot" --target 0.65 --output "$runs/calibration-repeat"
"$py" -m solbreaker neural train --game "$game" --run "$runs/outcome-repeat" \
  --baselines-from "$runs/pilot" --initial-policy "$runs/calibration-repeat/model.npz" \
  --maps rudniki fort desert_train canyon --seed 947302 --workers 8 --games-per-update 8 \
  --gamma 1 --gae-lambda 1 --learning-rate 0.00005 --matches 128 --combat-controller stock
"$py" -m solbreaker neural evaluate --game "$game" --run "$runs/outcome-repeat" \
  --output "$runs/eval-outcome-repeat" --maps holland lagoon plant --seed 719384 --workers 8 --arms trained
"$py" -m solbreaker.neural_compare --reference "$runs/legacy-evaluation-repeat" \
  --candidate outcome-repeat "$runs/eval-outcome-repeat" --output "$runs/comparison-repeat.json"
```

The comparison verifies each frozen candidate, matched opening, native entry fingerprint and sealed outcome. It recomputes one stock-anchored ladder, counts calibration games once, and reports how often each candidate scored higher or lower than the original pilot on the same assignment. Repeated games on these known development openings are useful for checkpoint selection. A strength claim needs independent games on fresh openings.

## Train directly on greedy native match outcomes

The population trainer starts from an existing PPO checkpoint and changes the recurrent actor's two output projections. The GRU, vehicle encoders, team critic, menu and native controllers keep the pilot architecture. A coefficient vector and a fixed random basis reconstruct each ordinary numeric checkpoint. The trainer searches opposite perturbations along the same direction. Every candidate including the parent plays both sides of identical native openings. A win is worth 1, a draw 0.05 and a loss 0. The highest-scoring challenger must also outscore its parent on fresh training openings before the trainer saves it as the new parent.

The commands below use the completed pilot on this Mac. On another checkout, point `--baselines-from` at an existing PPO run or the `saved-run` directory from the benchmark kit. Start or resume with the same local installation. `--generations` is an absolute stopping target. Omit it to keep training. Ctrl-C interrupts a run. Resuming rechecks completed room receipts and plays the missing games in the current generation. Keep the same worker code, resources and numerical basis for a partially completed stage.

```sh
cd /Users/tianlehe/Documents/ChatGPT/rat
py=.venv/bin/python
game='/Applications/World of Tanks Blitz.app'
runs=runtime/neural-self-play
search="$runs/population-repeat"
"$py" -u -m solbreaker.neural_population train --game "$game" --run "$search" \
  --baselines-from "$runs/pilot" --maps rudniki fort desert_train canyon pliego lumber \
  --seed 417603 --dimensions 24 --radius 1 --pairs 3 --blocks 2 --workers 8 --generations 8 --combat-controller stock
"$py" -u -m solbreaker.neural_population resume --game "$game" --run "$search" --workers 8 --generations 8
"$py" -u -m solbreaker neural evaluate --game "$game" --run "$search" --arms trained \
  --maps holland lagoon plant --seed 719384 --workers 8 --output "$runs/population-repeat-evaluation"
```

The original PPO pilot stays archived. The population run stores the accepted weights, coefficient vector, basis fingerprint, frozen opponents and completed generation in `state.json`. The recorded proposals and sealed game results explain each training decision. The training seed namespace is disjoint from stock-anchored evaluation. Repeated evaluation on the three development openings supports checkpoint selection, and fresh openings are reserved for a strength claim.
