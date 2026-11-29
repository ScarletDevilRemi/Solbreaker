# Train a seven-tank recurrent policy

The standalone trainer runs full headless 7v7 Encounter games with Solbreaker's native server physics and an owned Blitz installation. PyTorch runs both inference and multi-agent PPO locally. Training has no account, Codex, LLM, Wargaming service or internet dependency after setup. The official Blitz client can remain closed.

The first Mac pilot compared four controllers in 96 held-out games. [Measured outcomes and throughput](NEURAL_PILOT.md)

## Start on the Mac

Use the prepared checkout and virtual environment. On a fresh machine, complete the repository's normal native server setup, then install PyTorch in its Python environment. The first pilot used Python 3.12 and PyTorch 2.15.0. For a Windows GPU, select the compatible CUDA build using the [PyTorch installer](https://pytorch.org/get-started/locally/).

```sh
cd /Users/tianlehe/Documents/ChatGPT/rat
py=.venv/bin/python
game='/Applications/World of Tanks Blitz.app'
runs=runtime/neural-self-play
```

To reproduce the warm start, run the following command in a **new output directory**. It reads the replay extraction under `runtime/bot-learning`. To regenerate the extraction from the local replay manifest, use `bot-train --inputs runtime/bot-learning/source-files.json --game "$game" --output-dir <new-directory> --save-demonstrations --save-team-activity` and use that directory with `--data-dir`.

```sh
"$py" -m solbreaker neural warm-start --game "$game" --data-dir runtime/bot-learning --output "$runs/warm-start-repeat"
```

Start a fresh copy of the 128-match pilot. The existing initial model and two frozen incumbent assets are already present on this Mac. Omit `--initial-policy` to use a seeded random initialization. A transferred benchmark kit supplies incumbent assets through `--baselines-from saved-run`.

```sh
"$py" -u -m solbreaker neural train --game "$game" --run "$runs/pilot-repeat" \
  --initial-policy "$runs/warm-start/model.npz" --seed 83175 \
  --maps rudniki fort desert_train canyon --workers 8 --games-per-update 8 --matches 128 --device cpu
```

Press **Ctrl-C** in the foreground to interrupt. The run saves completed games in the open batch. Resume restores the committed actor, critic, Adam moments, random generator, pending opening schedule and frozen opponents. Match targets are absolute. This command stops once the run contains 128 training games.

```sh
"$py" -u -m solbreaker neural resume --game "$game" --run "$runs/pilot-repeat" --workers 8 --matches 128
```

## Leave the verified pilot training overnight

Run these commands in macOS Terminal. `caffeinate -i` prevents idle system sleep for the lifetime of the command. The trainer uses no match limit and keeps writing its log when Terminal or Codex closes. The archived pilot benchmark and evaluation retain the evaluated weights.

```sh
cd /Users/tianlehe/Documents/ChatGPT/rat
nohup caffeinate -i .venv/bin/python -u -m solbreaker neural resume \
  --game '/Applications/World of Tanks Blitz.app' \
  --run runtime/neural-self-play/pilot --workers 8 \
  </dev/null >>runtime/neural-self-play/overnight.log 2>&1 &
```

Inspect the latest committed update, follow the log, or ask the trainer to finish its current batch and exit.

```sh
.venv/bin/python -m solbreaker neural status --run runtime/neural-self-play/pilot
tail -f runtime/neural-self-play/overnight.log
.venv/bin/python -m solbreaker neural stop --run runtime/neural-self-play/pilot
```

Each update keeps a small human-readable plan, game receipts and metrics. The latest training batch retains the full experience, its starting policy, Adam state and RNG for replay. The opponent pool retains the initialization plus up to seven frozen successors. A second trainer cannot write to the same run concurrently.

## Policy and learning objective

One actor with **254,025 trainable parameters** runs all seven seats. Each live vehicle has its own 192-unit GRU state. Its 130 inputs describe its own HUD, friendly minimap slots, personally spotted enemies, and the legal destinations. Small vehicle encoders and attention pool friendly and observed opposing vehicles separately. Every four seconds the actor selects hold or one of eight compass destinations, masked to the reachable local chassis graph. The existing driver follows that waypoint even when enemies are visible. Vehicle momentum, traffic, aiming, combat, equipment and consumable effects remain part of the native simulation.

The **46,849-parameter team critic** pools the seven friendly observations to estimate a single team value. Its output supplies the training advantage. The deployed actor chooses from its own observation and memory. Training samples actions, while the pilot evaluation uses the highest-probability legal action.

The sparse terminal utilities are **1 for a win, 0.05 for a draw and 0 for a loss**. PPO uses Adam at 0.0003, three epochs per update, 16-decision recurrent windows, a 0.2 clipping threshold, discount 0.99 and GAE lambda 0.95. Each complete native game counts once in the outcome log. Longer matches contribute more decision windows to PPO. The scheduled opponents rotate among stock, the frozen Win-seeking incumbent, and an independently frozen neural checkpoint. Eight games per update and a snapshot every fourth update were fixed for the pilot.

Imitation uses human opening movement from replay IDs assigned to training. The collector requires all seven friendly starts to match distinct authored scene pads, then reconstructs the native opening observation and legal menu. Each four-second target needs continuous samples and a uniquely supported reachable heading or an observed stationary interval. The simulated Tier X lineups can differ from the human vehicles. These labels describe the opening, with no claim about human intentions later in the battle.

## Evaluate and verify movement

```sh
"$py" -u -m solbreaker neural evaluate --game "$game" --run "$runs/pilot" \
  --output "$runs/evaluation" --workers 6 --maps holland lagoon plant --seed 719384
"$py" -m solbreaker.neural_contact --game "$game" --model "$runs/warm-start/model.npz" \
  --output "$runs/contact-proof-repeat.json"
```

Each opening block uses two different matched Tier X compositions and both starting sides, with identical initial vehicles, equipment and poses across controllers. The incumbent, fixed same-menu script, initial neural model and trained model each face stock and the incumbent. The menu script selects the legal location nearest the visible flag and holds inside it. Evaluation uses a disjoint native seed range and never feeds trajectories back to PPO. All training and evaluation matches are headless Solbreaker native games.

The chess-scale Elo fit anchors stock at 100 and scores a draw as one half. It groups the four games sharing an opening, reports simultaneous 95% intervals, and excludes incumbent-against-itself from the rating fit. A small pilot can produce wide or open-ended intervals. Keep this set for engineering comparisons. Use fresh opening blocks and a frozen checkpoint for a later 400-Elo claim.

## Compare the Mac and the RTX 5060

The saved-batch benchmark replays exactly one multi-game update from the stored inputs, starting model, Adam and RNG. It performs an untimed warm-up and three timed updates. The end-to-end benchmark runs four complete games and two learning updates with a fixed seed. Both documented end-to-end commands also load the same byte-identical initial model and incumbent assets. It records both wall-clock throughput and native ticks, map geometry and lineup fingerprints. Native games with differing resources, match duration, or initial fingerprints are different realized workloads. Exact saved-batch replay is independent of the game installation.

On the Mac, these examples write new results. Use a stopped run for export. The numeric kit contains the trained models, recent native experience and both incumbent weights. It excludes game assets and raw human replays.

```sh
"$py" -m solbreaker neural export-batch --run "$runs/pilot" --output "$runs/benchmark-transfer-repeat.zip"
"$py" -m solbreaker neural benchmark-update --run "$runs/pilot" --device cpu --repeats 3
"$py" -m solbreaker neural benchmark-update --run "$runs/pilot" --device mps --repeats 3
"$py" -m solbreaker neural benchmark-native --game "$game" --run "$runs/benchmark-native-repeat" \
  --baselines-from "$runs/pilot" --workers 2 --device mps
```

On Windows, use the same code revision and optional PyTorch dependency in a prepared native Solbreaker environment. Copy the exported zip to the checkout, then run these commands in PowerShell. Set `$game` to the owned compatible resource installation. For a strict matches/hour comparison, use the same game resources as the Mac and compare the recorded version, map hashes, matchup entries and ticks. The saved-batch test needs only the Python environment and the archive.

```powershell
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
