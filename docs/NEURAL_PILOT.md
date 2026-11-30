# First native neural self-play pilot

The trainer completed **128 training matches, 16 PPO updates and 96 separate evaluation matches** on an Apple M4 Pro. The trained checkpoint won 9 of its 24 evaluation games across both opponents. Its warm start won 5. Across the same 24 assignments the trained checkpoint scored higher in 9, the same in 12, and lower in 3. The three independent opening blocks give wide uncertainty. The 400 stock-anchored Elo target remains open.

## Held-out native games

Each entry shows wins/draws/losses from the row controller's perspective. Every controller played 12 games against each opponent. Stock is fixed at 100 Elo. The last column gives simultaneous 95% intervals for the joint chess-scale fit.

| Controller | Against stock | Against existing Win-seeking | Elo | 95% interval |
| --- | --- | --- | ---: | --- |
| Existing Win-seeking | 3/7/2 | 5/2/5 | 262 | -721 to 1,072 |
| Same-menu script | 1/9/2 | 1/4/7 | 71 | -872 to 921 |
| Human-warm-start neural | 3/7/2 | 2/1/9 | 87 | -721 to 1,072 |
| Neural after 128 games | 7/4/1 | 2/3/7 | 196 | -456 to 1,673 |

Using only the 12 stock games gives the trained policy a direct performance rating of 291 Elo (95% interval -292 to 1,345). The joint table also uses its games against the incumbent.

Holland, Lagoon and Plant each supplied a new evaluation seed, two Tier X compositions and both spawn sides. All 14 equipped entries matched across arms. Human imitation included opening observations on some evaluation maps. None of the three maps appeared in PPO, and all evaluation match seeds were outside the training seed range. The evaluation used greedy legal actions. The incumbent mirror contributed to its outcome column and was excluded from the rating fit. A future 400-Elo claim requires additional fresh games.

## Training and controls

In the original evaluation, the neural and same-menu scripted teams entered with manual consumables and alternate shells. They did not invoke the active supply controller. Win-seeking used it. New training runs connect the existing supply routines to the neural and scripted teams. Use the historical stock setting to reproduce the table above.

The shared actor had 254,025 parameters, including attention over observed vehicles and a separate 192-unit GRU memory for each tank. The centralized critic had 46,849 parameters. The actor warm-start used 27 four-second heading or hold labels on verified friendly spawn pads from 5 training replays. Opening-label cross-entropy changed from 2.197 to 2.137. Training utility was 1 for a win, 0.05 for a draw and zero for a loss.

Training finished **4/69/55 W/D/L** against the rotating opposition. Against stock it scored 4/22/17, against Win-seeking 0/5/38, and against frozen neural opponents 0/42/0. These games produced 55,445 live seat decisions with multiple legal choices and 540 optimizer steps. The trained weight archive has SHA-256 `7ad1c98952599cba393ea4c61f094ee7d931e6dae70933a6c95a7a464b526771`.

In the paired Fort Despair check, the warm-start actor chose east at 148 seconds with an opponent visible. All fourteen tanks matched through the preceding 8,879 ticks. Forcing that single action to hold yielded 49 differing driving inputs in contact and 9.65 m separation after four seconds. Both games ended in a loss.

A real SIGINT interrupted a native worker after the previous committed update. The restarted trainer used the saved plan, RNG, updated weights and Adam state for the next game. Replaying its update on CPU reproduced both numeric archives byte for byte. A disposable model memorized 56 actual legal choices from eight consecutive native decision frames. Accuracy rose from 12.5% to 100%. In a full 105-decision draw, the direct terminal GAE contribution at decision one is only 0.000085 before critic bootstrapping.

On the final eight saved games, the warm and final policies chose different greedy actions on 3,214 of 3,264 living-seat decisions with multiple options. Mean KL divergence from warm to final was 0.00830 nats. Small probability changes can flip the highest-ranked action. Recomputing the recorded behavior probabilities with per-seat recurrent state reproduced the stored log probabilities within 0.00000048.

## Measured performance

| Mac workload | Measured result |
| --- | ---: |
| 128 training games, 8 native workers and CPU learning | 432.6 matches/hour |
| Native game collection, wall time | 1058.2 s |
| Learning time over all 16 updates | 6.64 s |
| Saved batch, CPU learner, median of 3 | 0.396 s/update |
| Same saved batch, Metal learner, median of 3 | 0.710 s/update |
| Separate 4-game benchmark, 2 native workers and Metal learning | 218.3 matches/hour |

The training pilot shared the Mac with separate evaluation workers for part of the run. The dedicated end-to-end benchmark took 66.0 s including startup, collection and two PPO updates. Its simulated matches totaled 61,662 native ticks. Both saved-batch tests used 8 games and 641 team decisions. Their input fingerprint was `c0e5235e19788c56c237f65282509f27fd4490c004ec69f6bf73b79c52cb6899`. Cross-backend floating-point differences can produce different output hashes.

The pilot, evaluation snapshots and portable benchmark kit are stored locally under `runtime/neural-self-play`. The existing Win-seeking checkpoint remains the retained baseline. Both neural checkpoints are frozen with the evaluation, independently of later training. The PC benchmark is pending measurement on the RTX 5060. [Trainer, overnight and benchmark commands](NEURAL_SELF_PLAY.md)
