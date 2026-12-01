# Learn combat choices in local Blitz games

Seven equipped Tier X seats share one neural actor. Once each simulated second, a living seat can wait or nominate a currently visible rival's roster slot. The model receives its own game HP, reload indicator, clock, friendly survivors, and the visibility, displayed HP fraction and prior nomination of each rival. The room masks unavailable slots. The feed-forward actor has 5,434 parameters and the separate team critic has 3,769. The network is specific to the local game. It accepts no scene images, world coordinates or external control connection.

A nomination supplies a choice to the ordinary game engagement controller. Each normal game submission requires the most recently nominated rival still to be visible and to match the submission. The game retains movement, aiming, timing constraints, equipment, hit resolution and damage. Changing the nomination can also change stock movement during contact. Wait suppresses ordinary submissions while preserving stock tracking and movement. This experiment measures choosing an opponent and authorizing engagement over the next second. Learning the on-screen reticle or the precise trigger instant requires a separate observation and action interface.

## Supervision and reinforcement learning

For an optional supervised start the simulator records the first stock game submission in each interval and the alternatives visible at the start. An interval with a choice and no submission supplies a wait. A newly appeared rival outside the original mask has an unknown label. Equal sampling of the wait and submit groups prevents frequent waits from dominating this fit. A supervised submission is a bot action in the local game, distinct from a hit or a human button press. Set `--warm-games 0` to start with random neural weights.

PPO then samples its own legal choices in whole matches. Before each update it verifies the saved behavior probabilities and critic values against the frozen checkpoint. Only living seats with a real choice contribute to the actor loss. The team value and return are counted once per frame. Two terms make up the training return.

* A terminal reward of 1 for a win, 0.05 for a draw and 0 for a loss. A capture win has the same terminal value as an elimination win.
* Dense team credit for new enemy HP removed, limited to damage credited to the learner's team and previously unrewarded depletion of the enemy's starting HP pool. Its total per match is bounded by one. At the start of each update its weight is `max(0, 1 - completed_ppo_games / 1024)`. Shots and time spent on the base earn zero separate reward.

This is a damage curriculum. Computing an actual Blitz WN8 would require versioned expected statistics for the vehicles and compatible battle counters. Evaluation reports the underlying game results, including captures, eliminations, shots, hits and damage. [Wargaming's vehicle statistics reference](https://developers.wargaming.net/reference/all/wotb/tanks/stats/)

The first 32 training games face ordinary stock. With `--incumbent-archive`, each map and lineup subsequently faces stock twice, a frozen neural checkpoint once and the archived Win-seeking opponent once over four visits. Without the archive the frozen pool supplies both non-stock opponents. Each four games form a map/seed block with two mirrored team compositions and both spawns. Training, warm-start collection and evaluation use disjoint seed ranges. One frozen peer is added every four updates. Every committed update preserves its model, optimizer state, room scorecards, learning metrics and time spent collecting and learning. Training is local and makes zero LLM calls.

## Terminal commands

From the repository root with neural and native dependencies installed:

```sh
py="$PWD/.venv/bin/python"
game='/Applications/World of Tanks Blitz.app'
run=runtime/blitz-combat/my-run

"$py" -m solbreaker.neural_blitz_combat_train start --game "$game" --run "$run" \
  --incumbent-archive runtime/neural-self-play/pilot --seed 120107 \
  --warm-games 8 --batch 8 --workers 4 --matches 16
"$py" -m solbreaker.neural_blitz_combat_train status --run "$run"
"$py" -m solbreaker.neural_blitz_combat_train resume --run "$run" --workers 4 --hours 8
```

Request a stop from another terminal with `"$py" -m solbreaker.neural_blitz_combat_train stop --run "$run"`. Ctrl-C in the foreground requests a stop after the current update. A hard interruption replays the incomplete batch from the last committed weights and optimizer state. The `--matches` limit counts all PPO games since the run began. Warm-start and evaluation games are counted separately. Use a new run directory when changing the configuration.

For a paired development evaluation, the `initial`, `warm_start` and `model` entries in `state.json` are immutable archive paths relative to the run. The following commands compare the first and latest PPO policies against stock on matched openings.

```sh
checkpoint() {
  "$py" -c 'import json, pathlib, sys; r=pathlib.Path(sys.argv[1]); print(r / json.loads((r / "state.json").read_text())[sys.argv[2]])' "$run" "$1"
}
warm=$(checkpoint warm_start)
post=$(checkpoint model)
"$py" -m solbreaker.neural_blitz_combat_eval --game "$game" \
  --before "$warm" --after "$post" --maps fort rudniki --lineups 2 \
  --seed 2026120109 --workers 4 --output runtime/blitz-combat/my-evaluation
```

Each evaluation includes stock and uniformly sampled legal choices as controls. It preserves the model and starting equipment hashes for each match. Candidate actions are greedy. A counter tracks opportunities with multiple visible opponents and an additional counter measures choices in the last two minutes conditional on the battle reaching that phase. The team scorecard records damage and the cause of each win. Assessing whether a particular rival was the best choice would require comparing alternatives from the same game state.

## Leave a run training overnight

An initialized run can train for eight hours and then evaluate itself on new maps. The overnight wrapper pins its evaluation seeds and starting checkpoint before it launches training. It compares that checkpoint, the update halfway through the overnight run, and the final checkpoint against stock on the same assignments. The evaluation includes stock and uniform-choice controls. Training samples actions. Evaluation uses each model's most likely action.

```sh
run=runtime/blitz-combat/my-run
night=runtime/blitz-combat/my-night
py="$PWD/.venv/bin/python"
nohup caffeinate -i "$py" -u -m solbreaker.neural_blitz_combat_night \
  --run "$run" --output "$night" --hours 8 --workers 4 \
  --maps holland lagoon --seeds 2026120151 2026120152 --lineups 2 \
  </dev/null > "${night}.log" 2>&1 &
```

The eight-hour limit applies to training and finishes the current batch before evaluation. The 80 evaluation games take additional time. The wrapper preserves the exact weights and writes the completed report to `$night/results.json`. The Mac must stay logged in and awake. An explicit training stop leaves evaluation available using the saved schedule:

```sh
"$py" -m solbreaker.neural_blitz_combat_train stop --run "$run"
"$py" -m solbreaker.neural_blitz_combat_night --run "$run" --output "$night" \
  --evaluate-only --workers 4
```

## December 1 combat pilot on Mac

The two learning runs used the same initial random weights, opponents, 16 PPO training games, two updates, and eight separate evaluation assignments. The supervised arm also saw eight demonstration games from the stock controller. Five teams each played stock on Fort Despair and Mines with two mirrored Tier X lineups and both spawns.

| Controller | Wins | Draws | Losses | Team damage per game | Shots per game |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 1 | 6 | 1 | 11,056 | 61.4 |
| Uniform legal choices | 0 | 4 | 4 | 7,141 | 31.9 |
| Stock imitation before PPO | 0 | 2 | 6 | 0.75 | 0.0 |
| Stock imitation plus PPO | 0 | 3 | 5 | 3,405 | 12.3 |
| Random weights before PPO (additional eight games) | 0 | 5 | 3 | 6,284 | 25.5 |
| PPO from random weights | 1 | 5 | 2 | 11,027 | 62.6 |

An additional eight games tested the original random weights on the same assignments as the five-arm comparison, bringing the total to 48. After two PPO updates that team dealt more damage in all eight pairs. Its result improved in four, stayed the same in two and worsened in two, for a gain from 2.5 to 3.5 chess points out of eight. Both wins in the table came from eliminations. The two maps supplied one seed each, so these games support a choice of starting checkpoint for a longer experiment. They give little precision on the 400 stock-anchored Elo target.

On a separate stock trajectory, imitation allowed engagement on just 7 of 46 intervals with a recorded submission. After PPO it allowed 14. The from-scratch checkpoint allowed all 46, plus every one of the 539 intervals without a submission. An idle interval can include a reload or another game constraint. More hours of imitation on these labels could reinforce a reluctance to shoot. A fresh copy of the actor fit all 16 noncontradictory examples in a small memorization check.

The overnight run continued the from-scratch checkpoint at match 16. Its local run directory is `runtime/blitz-combat/overnight-run`. The preserved pilot scorecards are in `runtime/blitz-combat/pilot-report.md`, the schedule is in `runtime/blitz-combat/dec01-night/night-plan.json`, and the final comparison is written to `runtime/blitz-combat/dec01-night/results.json` after evaluation finishes.

```sh
.venv/bin/python -m solbreaker.neural_blitz_combat_train status --run runtime/blitz-combat/overnight-run
tail -f runtime/blitz-combat/night.stdout.log
```

## Watch a match from all seven RL seats

Open the sample's `index.html` in a browser. The file contains the whole match and works offline. Choose a bot, switch between its chase camera and the map, or jump to that seat's next shot. Switching seats keeps the battle clock in place. Full screen renders at the display resolution. The Mac browser played the Fort Despair sample on a 3840 × 2160 canvas. Rendering happens during playback and adds no graphics cost to training.

The camera and vehicles are schematic reconstructions from measured terrain and native simulator events. The recorder samples vehicle poses at 10 Hz, preserves each seat's observations of opponents and saves the network's actual one-second decisions. The camera follows the tank's recorded orientation. Bots in this experiment have no player-operated camera. Open the map for an overhead view of the capture circle, teammate positions and opponents visible to the selected bot.

The December pilot viewer is at `runtime/blitz-combat/replay-pilot/index.html`. It records the match-16 scratch policy on the first Fort Despair assignment. Seven separate compressed seat files and their checksum manifest accompany the self-contained viewer. The collector reruns one sealed evaluation assignment and requires identical starting entries, policy, scorecards, ticks, finish, damage, and controller counts before it publishes any verified recording.

To collect the same material for another saved evaluation, use its arm name and zero-based case index. Both commands below run from the repository root.

```sh
py="$PWD/.venv/bin/python"
game='/Applications/World of Tanks Blitz.app'
recording=runtime/blitz-combat/my-recording
"$py" -m solbreaker.neural_blitz_combat_replay --evaluation runtime/blitz-combat/pilot-eval \
  --arm scratch --case-index 0 --output "$recording" --game "$game"
"$py" -m solbreaker.neural_blitz_combat_viewer --recording "$recording" --game "$game"
```

The Blitz client renders a genuine `.wotbreplay` from its own resources and lets you change graphics settings during playback. The stock Mac client needs a compatible recording stream. Headless Solbreaker evaluation rooms run without connected Blitz clients and produce no such stream. [Wargaming replay guide](https://wargaming.net/support/en/products/wotb/article/16386/) · [Verified Mac playback and live battle compatibility](SOURCES.md#native-mac-replays)

## Morning report

The overnight report compares three frozen checkpoints and two controls on the same 16 assignments. Of the 80 evaluation games, 16 pit the final checkpoint directly against stock. The first final assignment is selected before its outcome is known. Once evaluation completes, the reporter verifies the scorecards, records all seven perspectives for that assignment, and writes `README.md`, `results.json` and `sample/index.html` in its output directory.

```sh
.venv/bin/python -u -m solbreaker.neural_blitz_combat_morning \
  --night runtime/blitz-combat/dec01-night --output runtime/blitz-combat/morning --wait --notify-macos
```

On macOS the optional `--notify-macos` requests one local notification with final wins, draws, losses and average team damage after the report and replay have been saved. The computer's notification settings control whether a banner appears. The submission status is saved separately in `notification.json`.

## Compare learning from native choices

The conditional fitter starts from a frozen combat checkpoint. The optimizer may change the 32 weights of the last shared slot-scoring layer. It trains only on witnessed choices between at least two visible roster slots. The per-slot logit change is bounded by 0.2. The other actor weights and the team critic carry over from the parent. Validation holds out entire games.

The first collector observes stock playing stock. Each label records the first ordinary game submission during the one-second policy interval. The second collector runs the frozen policy, records the stock director's first suggested slot before the policy decides which one to use, and filters out suggestions whose visible choices or status changed. This captures the states the deployed policy visits after choosing the same opponent for several seconds. These suggestions are teacher preferences. Native game outcomes measure whether imitating them helps the team win.

```sh
py="$PWD/.venv/bin/python"
game='/Applications/World of Tanks Blitz.app'
exper=runtime/blitz-combat/choice-experiment
parent=runtime/blitz-combat/dec01-night/checkpoints/a332cc15c69b1737032671321a8a37e1dc07cf4b03b01a6e85ba2fcccdeafc87.policy.npz

"$py" -m solbreaker.neural_blitz_combat_teacher --game "$game" --output "$exper/stock" --workers 3
"$py" -m solbreaker.neural_blitz_choice_fit --parent "$parent" --evidence "$exper/stock" --output "$exper/stock-fit"
"$py" -m solbreaker.neural_blitz_choice_diagnostics --parent "$parent" --evidence "$exper/stock" \
  --output "$exper/overfit.json" --overfit-comparison
```

Each shadow collection command plays a complete native game. Use a fresh output directory for each. The following shell schedule reproduces the 12-game training split and four-game validation split on the Mac. Separate invocations can run concurrently.

```sh
collect_group() {
  local split=$1 games=$2 offset=$3 i=0 map
  while [ "$i" -lt "$games" ]; do
    case $((i % 4)) in
      0) map=desert_train ;;
      1) map=canyon ;;
      2) map=pliego ;;
      3) map=lumber ;;
    esac
    "$py" -m solbreaker.neural_blitz_choice_shadow --game "$game" --weights "$parent" \
      --output "$exper/shadow/$(printf '%s-%02d' "$split" "$i")" --map "$map" \
      --seed $((offset + 1371 + i * 4177)) --side $((1 + (i / 2 + i / 4) % 2)) \
      --lineup $(((i + i / 4) % 2)) || return 1
    i=$((i + 1))
  done
}
collect_group train 12 206100000
collect_group validation 4 208100000
"$py" -m solbreaker.neural_blitz_shadow_fit --parent "$parent" \
  --train "$exper"/shadow/train-* --validation "$exper"/shadow/validation-* --output "$exper/shadow-fit"
```

Adding `--verify-parity` to a shadow collection replays that opening without instrumentation and checks the scorecard, every seat's final statistics and the native simulation clock. For a paired strength screen, run `solbreaker.neural_blitz_combat_screen` first with `--arm before --weights "$parent"` and then with `--arm after --weights "$candidate"`. Supply the same `--game`, `--output`, `--seed`, `--maps` and `--workers` to both calls. Each controller faces stock with the same Tier X roster and equipment in both spawns for each of two lineups. The game results and Elo intervals group the four related assignments by map and seed. Use fresh seeds for independent confirmation.

### Mac development results, 1 December 2026

Both fits of the bounded last layer produced the same checkpoint, `1818291d`. Only one of its 32 trainable scalars moved. The stock-event data contributed 743 choices in 24 training rooms. Collection during incumbent play contributed 4,278 choices in 12 training rooms, including 4,157 for which the previous choice was still visible. In four held-out rooms, the checkpoint matched 23 of 146 teacher switches, up from six for the incumbent.

| Frozen policy versus stock | Wins | Draws | Losses | Stock-anchored Elo (95% interval) | Team damage/game |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overnight incumbent, `a332cc15` | 5 | 12 | 7 | 71 (−370 to 485) | 10,488 |
| Bounded scoring update, `1818291d` | 4 | 16 | 4 | 100 (−326 to 526) | 11,337 |

The 24 assignments per arm covered six map/seed groups with stock fixed at 100 Elo. Three losses and one win became draws. With a win worth 1 and a draw worth 0.05, mean match utility fell from 0.233 to 0.200. The incumbent remains the baseline. Fresh confirmation games were reserved.

A second fit allowed the complete scoring head to adapt. Its 2,657 changed weights reproduced byte for byte on a second fit. On eight fresh offline games this model retained the previous visible choice every time. It matched zero of 978 teacher switches. The unchanged incumbent matched two. This failed the requirement to improve switch recognition before simulating additional native games. A tiny diagnostic trained on 16 distinct training decisions reached 16/16 with eligible-slot label smoothing. The larger held-out set exposes a separate generalization problem.

Use a fresh output directory when reproducing the full scoring-head fit and its held-out assessment from the local pilot plans.

```sh
audit=runtime/verification/replay-choice-audit
"$py" -m solbreaker.neural_blitz_shadow_student fit --parent "$parent" \
  --train-plan "$audit/shadow-cohort/plan.json" --output "$exper/whole-scorer"
"$py" -m solbreaker.neural_blitz_shadow_student assess --parent "$parent" \
  --train-plan "$audit/shadow-cohort/plan.json" --holdout-plan "$audit/refresh-holdout/plan.json" \
  --output "$exper/whole-scorer"
```
