# A 24-hour native search campaign

This local campaign trains the recurrent movement actor shared by seven Tier X vehicles. Each seat has its own memory and can select hold or a reachable waypoint every four simulated seconds. The actor can choose while no opponents are visible and throughout contact. Native pathfinding and game physics execute its choice. The existing supply controller selects ammunition and activates consumables. These automatic controls remain available while the movement actor learns.

Each PPO update uses eight complete 7v7 matches with sampled movement. The opponent schedule cycles between stock, a frozen Win-seeking controller and a greedy frozen neural policy. The pool retains the founder and up to seven later snapshots. All seats enter with matched vehicles and inventories on both teams. The stock anchor uses its ordinary action controls. The neural teams use the existing supply controller.

An outright win earns 1, a draw 0.05, and a loss 0. The search curriculum adds a small bounded exploration incentive based on previously unvisited space and first observed contact. Its weight falls to zero at 1,024 training games. The team critic and the recurrent actor use full-episode return targets. Match evaluation uses ordinary Elo scoring with half a point for a draw.

## Start and manage a campaign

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
