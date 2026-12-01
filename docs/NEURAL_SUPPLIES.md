# Neural self-play with active combat supplies

The first Mac pilot fitted the movement policy with all 14 Tier X vehicles equipped. The neural and same-menu scripted controllers carried multiple shells and manual items, but never called the routines that selected a shell or activated an item. The Win-seeking reference did. Those original weights, optimizer states and scores remain archived. New runs call the existing supply routines for both neural teams and for the same-menu script.

## Equipment in headless search training

Each native opening mirrors seven Tier X builds. The trainer samples from 13 vehicles, with a common nine-device layout, three compatible provisions, Adrenaline, a repair kit, a restoration kit and a full standard/premium/HE rack. The entry check inspects the actual arena vehicles before their first simulation tick. The mixed human practice room uses a separate catalog of individual vehicle fittings drawn from replays.

On the installed Mac 11.22 assets, the training builds added 4.97–11.00% to starting HP across the 13 vehicles and shortened the game's reload timer by 12.87–13.99% relative to the same research modules with empty loadouts. In one independent native Fort Despair check, the frozen movement actor's team used 18 Adrenalines and seven repair kits. Its opponent, stock movement with the same supplies controller, used 12 Adrenalines, six repairs and six restorations. The sides made 79 and 27 shell selections. These are selection counts, including changes between shots.

The movement network chooses destinations. The existing supplies controller handles active inventory for neural teams, including frozen neural opponents. The historical stock Elo opponent carries the matched gear and retains its original action controller. Comparisons that enable active supplies for stock must identify that opponent separately.

### Run a prepared search campaign with Codex closed

Set `engine` to the absolute directory of the frozen source snapshot and `campaign` to its prepared campaign directory. Run this from the project checkout with its virtual environment installed. The helper preserves that interpreter's virtual environment, including when the interpreter is a symlink.

```sh
py="$PWD/.venv/bin/python"
"$py" tools/launch_search_campaign.py prepare --engine-root "$engine" --python "$py" --campaign "$campaign"
/usr/bin/plutil -lint "$campaign/search-campaign.plist"
/bin/launchctl bootstrap "gui/$(id -u)" "$campaign/search-campaign.plist"
```

The user LaunchAgent starts on bootstrap. It runs `caffeinate -i` for the duration of the trainer, at nice level 5 with low-priority disk I/O. On a failed campaign process it retries after 30 seconds, then 120 seconds, before recording a terminal failure. Closing Codex or Terminal leaves the job running in the logged-in macOS session. The Mac must remain powered and awake.

```sh
label=$(/usr/bin/plutil -extract Label raw "$campaign/search-campaign.plist")
/bin/launchctl print "gui/$(id -u)/$label"
(cd "$engine" && "$py" -m solbreaker.neural_search_campaign status --campaign "$campaign")
cat "$campaign/launcher-status.json"
tail -n 20 "$campaign/launcher.stdout.log" "$campaign/launcher.stderr.log"
(cd "$engine" && "$py" -m solbreaker.neural_search_campaign stop --campaign "$campaign")
```

The stop command finishes the current native batch or evaluation boundary. To resume an intentionally paused service once the campaign status reads `paused`, clear its stop request and kick-start the loaded job. The original wall-clock deadline still applies.

```sh
rm -f "$campaign/stop-request"
/bin/launchctl kickstart "gui/$(id -u)/$label"
```

After a completed campaign, unload its service with `/bin/launchctl bootout "gui/$(id -u)/$label"`. Its checkpoints, scorecards and logs stay in the campaign directory.

## Matched native evaluation

The starting and final actors each won five of their 24 games. The starting actor drew ten and lost nine. The final actor drew eight and lost eleven. Under the predeclared win-first selection with draws as the tiebreaker, the starting actor stays the preferred neural checkpoint on these openings.

| Controller | Against stock, W/D/L | Against Win-seeking, W/D/L | Joint stock-anchored Elo | Simultaneous 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Existing Win-seeking | 3/7/2 | 5/2/5 | 286 | −721 to 1,072 |
| Same-menu script with supplies | 2/7/3 | 0/4/8 | 46 | −872 to 921 |
| Supplied starting actor | 5/6/1 | 0/4/8 | 130 | −549 to 1,410 |
| Supplied actor after 128 games | 3/7/2 | 2/1/9 | 98 | −721 to 1,072 |

Stock is anchored at 100. The table covers 96 separate greedy evaluation games. The rating fit excludes the 12 Win-seeking mirror games. Three independent map/seed blocks give wide uncertainty. On the same 24 assignments, the final actor scored higher than its starting weights four times, the same fifteen times, and lower five times. The 400-Elo target remains open.

All 24 frozen incumbent control games reproduced their archived winner, finish condition and native tick counts. The new and archived suites had identical roster fingerprints, native binaries and game-resource hashes. With the historical combat setting, the archived pilot had scored 7/4/1 against stock and 2/3/7 against Win-seeking. Its separate evidence remains intact. The new checkpoint was frozen alongside the supplied starting actor even though it lost the selection.

## Native control checks

Three Fort Despair rooms used the same frozen 128-game actor, sampled-action seed, stock opponent and 14 starting entries. The first observations, legal movement menus, sampled actions, log probabilities and value estimates matched byte-for-byte.

| Controller under the neural actor | Result | Adrenaline / repair / restoration | Shell changes | Team-focus overrides |
| --- | --- | ---: | ---: | ---: |
| Historical default | Loss | 0 / 0 / 0 | 0 | 0 |
| Existing supply routines | Win | 15 / 2 / 0 | 39 | 0 |
| Existing full combat pilot | Draw | 17 / 5 / 4 | 47 | 487 |

The supply-only team won by elimination at 412 simulated seconds. Independent game events accounted for each use and shell switch. Neither its aiming preset nor its target selection changed. These outcomes describe one opening. Full per-seat scorecards, observed events and reproductions of the two older control games are under `runtime/neural-self-play/supplied-pilot/combat-base-audit`.

On the same opening, a separate paired test compared one learned move during personal contact with holding position. All prior inputs and native poses matched across the two rooms. With the supplied starting actor, changing the first qualifying decision altered 58 driving inputs but moved the hulls only 0.003 m apart, below the 0.1 m threshold. Changing the second qualifying decision produced 53 different inputs and 5.62 m of separation within four seconds. The human-warm-start actor's first qualifying decision produced 49 different inputs and 9.65 m of separation.

The final trained actor passed both prespecified interventions. Replacing the first selected move with hold changed 14 in-contact driving inputs and produced 0.394 m peak separation. Replacing the second changed 20 inputs and produced 1.043 m. Each test used a separate matched pair and restored the frozen policy at the next four-second decision.

## Training protocol

The corrected MAPPO run started from the preserved 128-game actor and critic with new Adam state. The shared actor has 254,025 parameters, seven independent 192-unit GRU memories and one set of weights. The centralized team critic has 46,849 parameters. The network, four-second movement cadence and optimizer settings match the original pilot. Each team receives utility 1 for a win, 0.05 for a draw and 0 for a loss.

The training seed was 582143. The 96 separate development games use seed 719384, two matched Tier X lineups and both spawn sides on Holland, Lagoon and Plant. These openings have been used to compare earlier checkpoints. The unused confirmation maps remain available for a future 400-Elo test.

## What changed in 128 training games

| Sampled training opponent | Wins | Draws | Losses |
| --- | ---: | ---: | ---: |
| Stock | 9 | 20 | 14 |
| Win-seeking | 0 | 3 | 39 |
| Frozen neural | 0 | 43 | 0 |
| **Total** | **9** | **66** | **53** |

The learner used 876 adrenaline boosts, 320 repairs and 168 restorations, and switched shells 2,183 times. In the 43 neural self-play draws, both teams recorded zero visible driving ticks, shots, damage and base occupancy. The final checkpoint chose northeast or east on 3,287 of 3,373 legal multi-choice decisions when deployed greedily on the retained batch. Its mean probability for its top choice was just 14.59%. The sampled training policy therefore behaves quite differently from the greedy deployment.

All 16 batch plans and 128 scorecards matched their recorded opponents and weights. A second reader re-created the recurrent decisions from the recorded seeds for the 120 games whose full numeric trajectories were available. All 60,600 live-seat actions matched. The first eight games had already been compacted to scorecards. The retained terminal rewards agreed with the 1/0.05/0 utilities. The observation regression test perturbed an unspotted enemy while holding the spotted snapshot fixed and obtained the same actor inputs. The small PPO overfit test learns the known correct choice in two contexts.

A real SIGINT during update two left eight games committed and one game saved in the next batch. Resume reused that file byte-for-byte and played the other seven with weights produced by update one. Replaying update 16 from saved experience and Adam state regenerated the final policy `21bb9c51` and optimizer `9186a567` byte-for-byte. All 84 files in the stopped overnight copy matched the completed run before a resume check.

The M4 Pro completed **407.3 training matches/hour** with eight workers and CPU learning. Across 1,131.4 active wall seconds, collection took 1,121.0 s and the learning phase took 8.27 s, including 7.33 s inside PPO updates. The run overlapped other native experiments. Timing excludes the interval when the interrupted trainer was stopped.

## Portable benchmark

After the pilot and evaluation finished, the same Mac ran the two fixed workloads intended for the RTX 5060. The archived eight-game experience batch took a median **0.377 s per update on CPU** and **0.553 s on Metal**, across three measured updates per backend. CPU reproduced the saved weights byte-for-byte. Metal produced a different floating-point result on the same input batch.

The end-to-end workload played four fixed games with two native workers and two Metal PPO updates in **63.04 s**, or **228.4 matches/hour**. The matched entries, per-game outcomes, 61,662 native ticks and 863,210 vehicle steps reproduced the earlier Mac benchmark. This benchmark explicitly uses the original combat controller so the PC can run the same workload.

## Reproduce or continue

The prepared `runtime/neural-self-play/supplied-pilot/overnight-ready` directory resumes the final 128-game training state. For a new optimizer starting from the preferred actor, use the supplied training command in the guide with a fresh run directory and a new seed. The frozen evaluation weights and selection are in `runtime/neural-self-play/supplied-pilot/evaluation` and `selection.json`. [Exact Terminal commands and PC benchmark instructions](NEURAL_SELF_PLAY.md)
