# A 24-hour native search campaign

This local campaign trains the recurrent movement actor shared by seven Tier X vehicles. Each seat has its own memory and can select hold or a reachable waypoint every four simulated seconds. The actor can choose while no opponents are visible and throughout contact. Native pathfinding and game physics execute its choice. The existing supply controller selects ammunition and activates consumables. These automatic controls remain available while the movement actor learns.

The original campaign used eight complete 7v7 matches with sampled movement per PPO update. Each new campaign fixes its own batch size at preparation. The opponent schedule cycles between stock, a frozen Win-seeking controller and a greedy frozen neural policy. The pool retains the founder and up to seven later snapshots. All seats enter with matched vehicles and inventories on both teams. The stock anchor uses its ordinary action controls. The neural teams use the existing supply controller.

An outright win earns 1, a draw 0.05, and a loss 0. The search curriculum adds a small bounded exploration incentive based on previously unvisited space and first observed contact. Its weight falls to zero at 1,024 training games. The team critic and the recurrent actor use full-episode return targets. Match evaluation uses ordinary Elo scoring with half a point for a draw.

## Start an adaptive overnight campaign on this Mac

Run this block in Terminal when ready to start a new 24-hour run. It creates a unique directory, copies the current simulator and its native libraries, measures the learner on a saved experience batch, then starts a user LaunchAgent. The job continues after Terminal and Codex close while the Mac stays powered and logged in. The game client can stay closed.

```sh
cd /Users/tianlehe/Documents/ChatGPT/rat
repo="$PWD"
py="$repo/.venv/bin/python"
mkdir -p "$repo/runtime/search-campaigns"
bundle=$(mktemp -d "$repo/runtime/search-campaigns/adaptive-XXXXXXXX")
engine="$bundle/engine"
campaign="$bundle/campaign"
(
  set -e
  : "${bundle:?A new campaign directory is required}"
  mkdir -p "$engine/tools"
  /usr/bin/rsync -a --exclude='__pycache__/' --exclude='target/' "$repo/solbreaker/" "$engine/solbreaker/"
  cp "$repo/tools/launch_search_campaign.py" "$engine/tools/"
  cd "$engine"
  "$py" -m solbreaker.neural_search_campaign prepare \
    --campaign "$campaign" --game '/Applications/World of Tanks Blitz.app' \
    --founder-run "$repo/runtime/neural-self-play/supplied-pilot/overnight-ready" \
    --founder-ref artifacts/7ad1c98952599cba393ea4c61f094ee7d931e6dae70933a6c95a7a464b526771.policy.npz \
    --hours 24 --target-cpu 80 --learner-device auto
  "$py" tools/launch_search_campaign.py prepare --engine-root "$engine" --python "$py" --campaign "$campaign"
  /usr/bin/plutil -lint "$campaign/search-campaign.plist"
  /bin/launchctl bootstrap "gui/$(id -u)" "$campaign/search-campaign.plist"
  printf 'Campaign directory: %s\n' "$campaign"
)
```

`--target-cpu 80` sets a target for CPU use across the whole machine during native training and evaluation games. The scheduler samples about once a second, starts rooms when capacity is available and lets active games finish as other applications become busy. Load can overshoot while rooms finish or fall below target during PPO, at batch boundaries or with few games left. Sustained load from other apps can reduce the room limit to zero. If final evaluation is waiting for capacity at the deadline, scoring can finish later. Check `worker_limit`, `active_rooms`, `zero_limit_samples`, `phase` and the sample timestamp in the resource report.

`--workers` sets the maximum number of simultaneous rooms. Adaptive mode defaults to the available CPU count, up to 32. The default batch is twice that ceiling, with a minimum of eight games. On this 12-core Mac the defaults are 12 rooms and 24 games per PPO update. More games can run concurrently, and all 24 collect experience under one frozen policy. The new weights reach the next games once per 24 matches, compared with three times over the same number of matches at the original cadence. PPO still takes an optimizer step per minibatch within each epoch. To preserve the original learning cadence, add `--games-per-update 8` to the campaign preparation command. A training batch of eight can then use at most eight concurrent rooms. To set another worker ceiling independently, pass both flags.

`--learner-device auto` times the production PPO update from the founder run's last retained batch on CPU and an available accelerator. It times the planned number of games per update, cycling the reference games in order if more are needed or taking a prefix for a smaller batch. This sampling affects only the disposable benchmark. It restores the same weights, Adam state and RNG for each trial, warms each device once and times three synchronized trials per device. The accelerator is selected if its median duration beats CPU by more than 5%. The saved `learner-device.json` records the decision, timings and batch identity when a comparison runs. If there is no accelerator, the reference is busy, or the accelerator fails its update, auto selects CPU. The available manual choices are `cpu`, `mps` and `cuda`. The room simulation and per-seat inference run on CPU. When an accelerator wins calibration, it handles learner updates between collections. GPU utilization therefore depends on how much of each batch is spent learning.

The supplied Mac founder has eight games per saved batch. On this M4 Pro, the median update took 0.387 seconds on CPU and 0.644 seconds on Metal. A separate test on 24 distinct native games took 1.19 seconds on CPU and 1.91 seconds on Metal. Once a campaign is paused or complete, measure its retained game mix with the same probe. The probe can also compare a PC's CPU and CUDA backend on that batch.

```sh
(cd "$engine" && "$py" -m solbreaker.neural_device_probe --run "$campaign/training" --device auto)
```

### Check, stop and resume the detached run

These commands reuse the variables above. In a new Terminal, set `campaign` to the printed absolute campaign directory, `engine="$(dirname "$campaign")/engine"` and `py=/Users/tianlehe/Documents/ChatGPT/rat/.venv/bin/python`.

```sh
(cd "$engine" && "$py" -m solbreaker.neural_search_campaign status --campaign "$campaign")
cat "$campaign/learner-device.json"
label=$(/usr/bin/plutil -extract Label raw "$campaign/search-campaign.plist")
/bin/launchctl print "gui/$(id -u)/$label"
tail -n 20 "$campaign/launcher.stdout.log" "$campaign/launcher.stderr.log"
```

The campaign status includes committed match counts, W/D/L, simulation and learner time, and training matches per hour. Its `resources` section is refreshed about every five seconds during room collection. It reports recent sampled machine load, worker limits and sensor errors. A saved sample can be stale during learning or after a pause. Use the timestamps to identify the measurement window.

```sh
(cd "$engine" && "$py" -m solbreaker.neural_search_campaign stop --campaign "$campaign")
```

Wait until the campaign status reads `paused` and `launcher-status.json` reads `exited`. The scheduler lets admitted games finish and preserves their receipts. Resume the loaded LaunchAgent with the same plan, checkpoint and original deadline.

```sh
rm -f "$campaign/stop-request"
label=$(/usr/bin/plutil -extract Label raw "$campaign/search-campaign.plist")
/bin/launchctl kickstart "gui/$(id -u)/$label"
```

## Run a fixed-worker campaign in the foreground

The Mac run uses the development-selected movement founder from the supplied pilot. Create a new campaign from the repository root with the existing neural environment and native runtime.

```sh
py="$PWD/.venv/bin/python"
campaign="$PWD/runtime/neural-self-play/search-24h"
founders="$PWD/runtime/neural-self-play/supplied-pilot/overnight-ready"
founder=artifacts/7ad1c98952599cba393ea4c61f094ee7d931e6dae70933a6c95a7a464b526771.policy.npz

"$py" -m solbreaker.neural_search_campaign prepare \
  --campaign "$campaign" --game '/Applications/World of Tanks Blitz.app' \
  --founder-run "$founders" --founder-ref "$founder" --workers 6 --hours 24
"$py" -u -m solbreaker.neural_search_campaign run --campaign "$campaign"
```

`prepare` copies and verifies the founder and the frozen opponent assets. The first `run` records an absolute deadline. Use the campaign's supervisor for unattended macOS execution. A foreground run also works. The campaign uses native local simulations and PyTorch and makes zero LLM calls.

```sh
"$py" -m solbreaker.neural_search_campaign status --campaign "$campaign"
"$py" -m solbreaker.neural_search_campaign stop --campaign "$campaign"
"$py" -u -m solbreaker.neural_search_campaign resume --campaign "$campaign"
```

A stop takes effect at the next committed training batch or saved evaluation game. After an interruption, already saved games resume under the existing plan. `resume` explicitly clears an intentional pause. The deadline includes interruptions and time asleep. If the deadline has passed, the campaign proceeds to its final evaluation. A final native batch or evaluation can finish beyond its estimated time allowance.

## Assess progress

Training uses `rudniki`, `fort`, `desert_train`, `canyon`, `pliego`, `lumber`, `skit` and `faust`. Development evaluation uses `holland`, `lagoon`, `erlenberg` and `himmelsdorf`. Every frozen actor plays both sides and two matched lineups on each of the four openings. It plays 16 games against stock and 16 against the frozen Win-seeking controller per assessment.

The campaign measures the frozen founder after the first PPO batch, then samples the current checkpoint near 6, 12 and 18 hours, and at the end. Evaluations use greedy actions and an independent seed domain. Every development stage must match the founder's simulator, native asset, entry and opening fingerprints. Evaluations stay separate from training, and an interrupted assessment resumes before further training. The campaign reserves time for final scoring based on the observed baseline evaluation duration. After extended downtime a missed intermediate snapshot stays unmeasured.

A challenger advances if its stock matchup produces more outright wins, greater win-priority utility and more Elo points than the founder. The best qualifying checkpoint by wins and then utility faces fresh paired openings alongside the founder. Passing the same gate again retains that checkpoint for future comparison. The stock-anchored Elo estimate and grouped confidence interval accompany the result. A 400-Elo claim requires separate fresh evidence.

- `state.json` gives the deadline, stage, current checkpoint, matches, W/D/L, simulation and learning time, throughput, recent search and supply counters, and completed evaluations.
- `training/state.json` references the learner, Adam state, opponent pool and RNG. The training tree holds per-game scorecards and the latest complete experience batch.
- `training/batches/*/search.json` retains observed contact, voluntary movement opportunities, movement distance from unclipped observations, and consumable/ammunition counters per game. Contact time is first sight sampled at a policy decision. The median includes only games with sampled contact. The separately reported no-contact count covers the remaining games.
- `evaluation/*` contains frozen weights, paired native receipts and grouped Elo reports. `confirmation/` is populated when a development challenger qualifies. `results.json` identifies the retained checkpoint after completion.
