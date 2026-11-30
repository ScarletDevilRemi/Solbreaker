# Neural checkpoint comparisons on the Mac

The original 128-game pilot and its optimizer state are archived. Four additional checkpoints used the same 254,025-parameter actor, 46,849-parameter critic and native arena. Each checkpoint faced both stock and Win-seeking on the 24 assignments from the pilot. The comparison includes two mirrored Tier X lineups and both spawn sides on Holland, Lagoon and Plant. These three development openings have already been examined. A future 400-Elo claim requires fresh games.

## Matched native outcomes

The original pilot remains the highest-scoring neural checkpoint on these assignments. It won nine games. The four challengers won six, seven, three and two respectively. Each W/D/L column covers 12 games. Stock is fixed at 100.

| Controller | vs stock W/D/L | vs Win-seeking W/D/L | Joint Elo | Simultaneous 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Existing Win-seeking | 3/7/2 | 5/2/5 | 316 | −803 to 1,169 |
| Same-menu script | 1/9/2 | 1/4/7 | 94 | −969 to 1,003 |
| Human warm start | 3/7/2 | 2/1/9 | 111 | −803 to 1,169 |
| Original PPO pilot, 128 games | 7/4/1 | 2/3/7 | 224 | −518 to 1,835 |
| Standard continuation, 256 total | 4/8/0 | 2/2/8 | 176 | −617 to 1,543 |
| Full-credit PPO from calibrated pilot | 5/5/2 | 2/2/8 | 160 | −673 to 1,394 |
| Incumbent imitation | 2/8/2 | 1/3/8 | 94 | −880 to 1,080 |
| PPO from incumbent imitation | 2/6/4 | 0/2/10 | 0 | −1,072 to 935 |

The table covers 192 native evaluation games. The joint rating uses 180 of them, with the 12 incumbent mirror games excluded. Adding challengers changes the joint estimate for the incumbent and hence for the original pilot, whose first reported rating was 196. Its original outcomes and its direct stock performance rating of 291 are identical in both comparisons. Only three independent opening blocks contribute to the uncertainty. No challenger qualified for promotion or used the fresh confirmation openings.

The Mac stores the combined report under `runtime/neural-self-play/continuation/development-comparison.json`. Every evaluation directory retains the exact policy it played. The frozen pilot policy starts with SHA-256 `7ad1c989`. Its separate, ready-to-resume working copy lives at `runtime/neural-self-play/overnight-ready`. All 67 copied files matched the original bytes, and replaying its last CPU update reproduced the evaluated weights.

## What changed in training

These continuations used the original neural combat configuration. The neural and scripted teams carried the specified items but had no controller to activate manual supplies or switch ammunition. The Win-seeking reference had its usual active controller. This applies to the reported archived outcomes.

- **Standard continuation** resumed the pilot's Adam, opponent pool and random generator for 128 further games, ending at 256 total. The additional training games finished 6/71/51 W/D/L.
- **Full terminal credit and stronger action preferences** started from the pilot's weights. A one-time rescaling increased the mean probability of its preferred move from 12.90% to 65% on 3,264 legal choices and preserved every greedy choice in that batch. This branch used new Adam at 0.00005, discount and GAE lambda both 1, and the original terminal win/draw/loss utilities. Its 128 training games finished 5/72/51. All 43 frozen-neural matchups drew, although 26 produced gunfire. All 43 neural matchups in the standard continuation also drew.
- **Incumbent imitation** observed the preserved Win-seeking controller in 32 native games against stock. Four-second motion supplied 3,309 trusted labels across 24 training games on six maps, including 1,216 decisions in visible contact. Eight games on two separate maps supplied 840 validation labels. Supervised fitting initialized from the original pilot, used 12 epochs and rotated or reflected training trajectories. On validation, exact movement agreement rose from 83/840 to 579/840 overall and from 21/349 to 265/349 in visible contact. The actor chose a movement direction on 449/840 decisions. The untouched fitted model also played a full native match evaluation.
- **PPO from incumbent imitation** started a separate 128-game run from the fitted policy with new Adam at 0.0001, full terminal credit and greedy frozen neural opponents. Each learner sampled its own legal actions and stored their probabilities for PPO. Training finished 7/76/45 overall, with 7/30/6 against stock, 0/4/39 against Win-seeking and 0/42/0 against frozen neural opponents. The Mac ran 509 training games/hour across the measured batches, with 895.54 s in collection and 7.87 s in learning. This run overlapped other native work for part of its duration.

The team received a utility of 1 for a win, 0.05 for a draw and 0 for a loss. Elo used the usual half-point for a draw. None of the development games entered the optimizer.

## Detached Mac training

The imitation-initialized PPO run stopped at match 24. A real macOS Terminal shell resumed it with `nohup caffeinate -i`, closed its standard input and redirected output to a file. The shell exited. macOS reported the trainer under PID 1, and the process committed new model and Adam archives at match 32. It reached match 128 and stopped at the requested limit. This verifies the launch method from Terminal in addition to the pilot's SIGINT and resume test.

The standalone run instructions include the overnight command and the saved-batch and end-to-end RTX benchmarks. [Terminal guide](NEURAL_SELF_PLAY.md) · [Original pilot and measured throughput](NEURAL_PILOT.md)

## Does better movement imitation win more games?

In eight validation rooms, weighting each continuous sequence of holding or moving equally raised the number of correctly predicted movement starts from 134 to 172 out of 296. Both actor fits got 579 of 840 labeled frames right. The sequence-weighted model also moved on 78 of 363 true hold frames, up from 43. This comparison used the same demonstrations, recurrent architecture, initialization and training budget.

Each frozen actor then played the same 24 development games. The sequence-weighted model scored 1/9/2 W/D/L against stock and 1/4/7 against Win-seeking. The frame-weighted fit scored 2/8/2 and 1/3/8 respectively. Both finished below the original PPO pilot. The match receipts and the six-arm stock-anchored fit are in `runtime/neural-self-play/population-study/bout-screen.json`.

## Training directly on greedy outcomes

Eight generations of symmetric weight perturbations around the archived PPO pilot played 280 native training games with the original combat configuration. Each proposal and the parent played the same four side-swapped assignments. In seven generations a challenger earned a second comparison on four new training assignments. All seven tied their parent there. Generation six selected the parent in the first stage. The acceptance rule retained the original weights throughout. The final model matched the archived pilot byte-for-byte, so its existing 24 development games still describe its performance.

The frozen result, per-generation decisions and game receipts are under `runtime/neural-self-play/population-study/search`. No confirmation games were consumed.
