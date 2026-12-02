# Learning from the Blitz player view

The project has two runnable training paths. The offline visual actor learns from displayed pixels and labeled game inputs. The native seven-a-side MAPPO trainer learns movement from game outcomes and can now start at first contact. Connecting the visual actor to a complete playable seat remains open.

The [end-to-end model design and overnight plan](NEURAL_END_TO_END.md) specifies how the proposed actor represents its own tank, identifies visible opponents, and uses the season's replay collection.

## What the replay tells us

In the owner's 11.22 BZ-166 replay, the Mac client showed a chase view at playback 2:14 and the game's red interior shading and dotted reticle at 2:20. A local capture preserved each original 2560×1440 frame. The player-view loader reads both, preserving a center crop from the original image before downsizing the wide view. The two observations begin separate recurrent sequences because the intervening frames were omitted.

The shading depends on the selected shell and the active display legend. In the Basic scheme, more intense red indicates greater difficulty for a standard armor-piercing round. Another supported scheme uses red for favorable areas. The colored outline identifies the enemy and has a different meaning from the shading inside it. The visible HUD cannot establish what will happen to a shell hitting an unshaded track, or which mouse input the player intended at this instant. [Wargaming's guide to the armor highlighting](https://wargaming.net/support/en/products/wotb/article/15411/) · [Supported legends and bot I/O](BLITZ_BOT_IO.md)

The local display-shading example has eight visibly tinted and eight visibly plain annotated points on the same tank. Forty epochs improved the shared encoder's classification from 8/16 to 16/16 on those same points. Reloading the exported weights reproduced the classifications. This checks whether the actor can learn the visual distinction from genuine game pixels. Generalization to another tank, shell, map or recording needs independent footage. These points provide **zero** human aim or trigger labels.

The replay provides a separate timing check. At playback 2:23 the first ammunition slot showed 17 rounds and the damage counter showed 810. At 2:24 those displays read 16 and 1,200. That brackets the displayed change. The exact mouse-down time and impact location remain unknown.

## A close-range teaching rule

The owner's rule is to wait until the in-game reticle is near the middle of an exposed unshaded area at short range. The synthetic exercise represents this as a simple two-panel HUD. A marked panel is selected, each tile is either clear or blocked, and a ready lamp supplies the game's availability state. The teacher chooses an interior tile near the center of a substantial connected clear patch. It presses the virtual button when the pointer reaches that tile's center and the lamp is ready. Disconnected patches stay separate. The lesson includes cases with no selection, an entirely blocked panel, an off-center pointer and a reload. Distant encounters have unknown labels because the exercise excludes their timing.

```sh
.venv/bin/python -m solbreaker.neural_aim_lesson \
  --output runtime/neural-end-to-end/synthetic-hud-lesson-repeat
```

The fixed run used 96 training boards, 32 independently generated validation boards and 16 fitting passes. On the held-out boards the actor pointed into the intended clear patch on 72/130 labeled views and picked the exact tile on 4/130. It waited on all 138 labeled button decisions, including the 52 for which the teacher would press. Always waiting scores 62.3% overall and 50% balanced accuracy on this set. The saved visual actor therefore needs further work before it can control the fire button. The rule supplies teacher labels for this synthetic task. Actual replay HUD frames retain their own provenance and unknown input masks.

A balanced eight-frame check using only the training partition improved from 4/8 to 7/8 after 200 fitting passes. For the remaining error, a three-pixel shift of the synthetic pointer changed the wide image. Its final image features were identical, and the pointer was outside the center crop. This identifies a specific lost visual cue. An input that preserves fine detail around the displayed pointer is worth testing before scaling up the action learner.

## Offline visual training

Run from the repository root with the optional neural dependencies. The following paths refer to the example captures on the development Mac. The replay exports and trained checkpoints stay under the ignored runtime directory.

```sh
py=.venv/bin/python
view=runtime/neural-end-to-end/player-view
"$py" -m solbreaker.neural_player_training inspect --manifest "$view/manifest.json"
"$py" -m solbreaker.neural_player_training benchmark --manifest "$view/manifest.json" --repeats 25
"$py" -m solbreaker.neural_player_training score --manifest "$view/manifest.json" \
  --weights "$view/shading-pretrain-v1/policy.npz"
"$py" -m solbreaker.neural_display_shading --manifest "$view/shading.json" \
  --output "$view/shading-repeat/policy.npz" --epochs 40
```

The visual actor has 138,067 parameters and a 96-value GRU state per seat. Its two image paths cover the viewport and a 72×72 center crop. Visible HUD markers can be supplied as anonymous per-seat slots. The outputs are a selected visible slot or no selection, normalized game cursor position, forward/reverse, turn and click. Display-shading pretraining updates shared visual features using a separate 17-parameter training head. The deployed actor needs only its visual weights. The native movement network and its team critic use a different checkpoint format.

For action imitation, export uninterrupted single-seat clips with measured controls. The manifest and coordinate conventions are in [the frame reader](../solbreaker/neural_player_view.py). Omit unavailable labels. A HUD marker can identify a visible opponent without telling us whether the player selected it. Use the original recording's identifier for every cut, keep all perspectives of the same battle together when splitting, and reserve whole recordings for evaluation. The CLI checks declared source IDs and identical image bytes across the supplied training and validation manifests. When supplying initial weights, include their training sources in your split planning.

```sh
"$py" -m solbreaker.neural_player_training fit --manifest captures/train.json \
  --validation captures/heldout.json --initial "$view/shading-pretrain-v1/policy.npz" \
  --epochs 4 --output runtime/player-actions/actor.npz
```

## Starting native self-play in contact

The contact curriculum uses the ordinary game entry, clock and physics. Frozen game bots play the opening. At the first personal sighting by either side, both movement policies take control at the same tick with fresh per-seat memories. The learner sees its ordinary observations. Only its own decisions after handoff enter PPO. A room ending before handoff contributes zero learning frames. Cold-start games are mixed in from the first batch. After the configured number of attempts, every game starts at spawn.

Run a two-game update on this Mac with two archived movement checkpoints. A new directory creates a run. Ctrl-C interrupts it. Raising the cumulative update target in the same directory resumes it, reuses finished rooms, and restores the optimizer.

```sh
py=.venv/bin/python
game='/Applications/World of Tanks Blitz.app'
models=runtime/neural-self-play/supplied-pilot/train/artifacts
run=runtime/neural-end-to-end/contact-repeat
"$py" -m solbreaker.neural_curriculum_training --game "$game" --run "$run" \
  --initial "$models/21bb9c5103e30725243f9dfea8672d532e3dded661ddf432471d4a7bbefe8b81.policy.npz" \
  --opponent "$models/7ad1c98952599cba393ea4c61f094ee7d931e6dae70933a6c95a7a464b526771.policy.npz" \
  --maps fort --seed 34764260 --mixed-games 2 --games-per-update 2 --workers 2 --updates 1
"$py" -m solbreaker.neural_curriculum_training --game "$game" --run "$run" --workers 2 --updates 2
```

On a matched Fort Despair opening, both ordinary-spawn games timed out with zero shots. After a handoff at 23.92 seconds, the two side assignments produced 15 and 25 shots, and 2,977 and 3,218 damage, summed across both teams. Both games still drew. A separate two-game gradient check produced 205 team decision frames. Replaying that update from the saved room tensors reproduced the model and Adam state byte-for-byte. The stock fire controller handled every shot. These six games measure whether the curriculum creates usable experience. They supply no Elo estimate.

## Moving to end-to-end play

1. Give each of the seven seats its own player-view history. Share policy weights. Encode terrain, HUD, minimap and observed vehicles. Keep a higher-resolution region around the sight for the game's shading. Add a slow decision for which visible opponent or map objective to attend to, and fast game inputs for steering, turret/camera, zoom, fire, ammunition and consumables. In a fixed-crosshair camera, a desired point on the image needs to be turned into a game-camera input. A constant screen-center cursor label supplies no supervision for that movement. Independent hull and camera inputs let cover and orientation become choices the actor can learn. A team critic can combine allied observations during training.
2. Connect one seat first. Render a synchronized view with calibrated game-camera projection and zoom, then apply the actor's inputs through an exclusive controller. Hold the encounter and random seed fixed, vary one input and measure the resulting hull pose or projectile path. Solbreaker already resolves terrain occlusion and game-vehicle surface impacts. The native headless arena still lacks a verified player-equivalent sniper display and corresponding visual control loop.
3. Start training from briefly scripted openings, close-range HUD lessons, and trustworthy game recordings. Keep some regular starts throughout. As performance transfers, shorten the scripted opening, then remove it. Rotate frozen opponents and introduce full-team games on additional maps. Keep outright wins as the objective, with a small preference for draws over losses. Extra rewards for shooting, movement or accumulating damage can reward activity even when it costs the team the game.
4. Measure selected-target validity, first contact, firing opportunities, damage and survival as diagnostics. Rank checkpoints on held-out full games from spawn, matched lineups, both sides, and frozen opponents. Contact-start wins, perception accuracy and teacher agreement each answer a different question from stock-anchored Elo.
