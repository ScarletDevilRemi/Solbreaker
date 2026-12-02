# What one Blitz player can observe and control

For a seven-tank policy, the unit of observation is **one player at one decision time**. Share weights across seven seats and keep each seat’s observations and memory separate. An opponent can be on the roster, appear on the minimap, be drawn in the viewport, and have an exposed surface highlighted in the scope. Those are four different facts. They can change at different times. [Wargaming spotting guide](https://www.wargaming.net/support/en/products/wotb/article/15414/) · [Local observation builder](../solbreaker/neural_tank_room_view.py)

This inventory covers the ordinary player-facing I/O families for a Mac keyboard-and-mouse battle. It describes what an instrumented client could *in principle* observe, what we verified in the installed build, and what Solbreaker supplies today. The retail service is the reference for player behavior. Its complete internal state, message schema and private client interfaces have not been established. The installed Mac build is `11.22.189_7407163`. The archived Mac build verified in a live private room is `11.21.220_7376181`. Wargaming expressly lists bot programs among the violations on its service. The proposed training interface belongs in the local simulator. [Build evidence](SOURCES.md) · [Wargaming game rules](https://wargaming.net/support/en/products/wotb/article/15423/) · [Blitz modification policy](https://wargaming.net/support/en/products/wotb/article/19038/)

## Where the information comes from

| Surface | What it can supply | Evidence and limits |
| --- | --- | --- |
| Installed resources, garage and local settings | Map and minimap assets, vehicle identity and public characteristics, own selected loadout, control bindings, HUD layout, camera settings and highlight legend | Readable offline. A catalog of every tank does not establish which configuration an opponent mounted or where that vehicle is now. |
| Updates delivered to the player | Match phase and objectives, rosters, own vehicle changes, reported vehicles and combat events the client needs to present | Shipping replays establish examples of received state. A retained entity or cached position can outlive its marker. Actor eligibility depends on what this seat can currently perceive. Exact production messages and rates are build-dependent and unverified. |
| Client input and local presentation state | The player’s own keys/buttons, pointer motion, past requests, camera mode and direction, reticle, dispersion ring, selected UI slot, HUD markers and the shell-specific tint used to draw the view | A client that owns these systems can expose equivalent values to a local trainer. Drawn pixels demonstrate the result. A palette or a settings declaration alone does not establish a callable data interface, a CPU-readable mask or a dedicated texture. |
| Window, HUD and audio output | Original viewport, minimap, indicators, text, effects, mixed sound and crew cues as actually presented | Usable as observations or reference evidence. Camera motion, free look and turret motion can diverge. A sound is an audible event, with its actual timing and uncertainty. Mac accessibility menus alone have not provided structured battle state in our tests. |
| Owner input recording and private-room instrumentation | For a consenting local session, a timestamped input edge or held key, the action the game applied, and the resulting observation | A local teacher can also emit semantic controls directly. Bind records to battle, seat, spawn/life and clock. A presentation timestamp, a replay timestamp and a simulation tick need an explicit alignment. |
| Replays, logs, battle reports and public developer API | Reconstruct past scenes, check event order and outcomes, obtain published account or vehicle statistics, group examples by battle | A replay is a recorded scenario rendered with client resources. Free camera, spectator POV, future events and post-battle totals belong in analysis. The public developer API provides a separate source of reference data. We found no documented live observation or driving endpoint there. |

Evidence for these surfaces includes the [Mac control settings](https://wargaming.net/support/en/products/wotb/article/15398/), [replay format description](https://wargaming.net/support/en/products/wotb/article/16386/), [public API guide](https://developers.wargaming.net/documentation/guide/getting-started/), [garage card reader](../solbreaker/neural_tank_replays.py), [owner capture](../solbreaker/neural_tank_scope_owner.py) and [frame and clock binding](../solbreaker/neural_tank_scope.py).

In the hypothetical modified client, an in-process observer could in principle see the state held by that particular build, including cached updates, interpolated poses, camera transforms and presentation data. Some drawing values may exist only transiently on the GPU. A transport observer could see messages delivered to or sent by that session at the appropriate protocol boundary. Local-only camera and palette choices need not cross it. Neither vantage point reveals an unreported enemy movement, the server’s future random draw or another player’s actual keypress. A player-equivalent policy may estimate enemy reload from a witnessed shot and public vehicle data, with uncertainty.

## Observations for the actor

| Input family | What to give each tank | Current local coverage |
| --- | --- | --- |
| Match and static context | Map, mode, spawn side, public roster and vehicle cards, own fitted vehicle and installed equipment, provisions, shells and consumables. Expose the public model of an identified opponent. | Vehicle cards and equipped room entries exist. The actor sees a subset of the catalog and equipment information. |
| Own changing state | Alive state, displayed HP, speed and headings, hull-to-view and gun-to-view direction, turret traverse, reticle and dispersion, selected and loaded shell or clip where distinguishable, remaining quantities, reload, module/crew alerts, consumable availability and cooldowns | The direct actor receives coarse hull and gun information, HP, ammo counts, selected shell, a reload indicator, supply states and two damage flags. A reload timer alone is insufficient to predict every accepted shot. |
| Allies and opponents | Separate tokens for each seat’s reported markers, including team, identified tank, displayed HP, position, observation source if known, and age. Distinguish a team-reported contact, a last-known marker, current camera visibility and visible target pixels. Infer motion or enemy reload from past evidence, with uncertainty. | Allies and recent *personal* sightings feed the actor. The retail game also shows eligible ally-spotted opponents. Source, age and known/unknown need to travel with the observation. A teammate’s sighting cannot supply the owner’s sniper image. |
| Terrain, visibility and objectives | Known map layout and public objective locations. The current seat’s camera provides nearby cover, obstructions, visible vehicles and effects. Include clock, score, cap owner/progress, kill feed and mode-specific state when displayed. | Local physics has terrain. The headless direct actor has elapsed time, movement history and minimap data. It lacks a verified owner-view terrain image, live scope layer and full score/capture HUD. |
| Combat feedback | Owner-visible shot and ammo changes, tracers, hit or blocked indicators, damage ribbons, destruction and crew or module notifications as they arrive | Native evaluation can count requests, shots, hits and final damage separately. Use only the delivered feedback at decision time. Wargaming documents that a blind-hit damage ribbon can be deferred. |
| Coordination and other senses | Team quick commands, map pings and delivered chat where enabled, audible crew or battle cues, and the actor’s own previous inputs | Outside the current actor. Finite team signals can be represented by sender slot, kind, visible referent and time without learning player names. Keep settings and disabled channels explicit. |

See the [current HUD fields](../solbreaker/neural_tank_game_hud.py), [per-seat sightings](../solbreaker/neural_tank_room_view.py), [objective rules](https://www.wargaming.net/support/en/products/wotb/article/15401/), [damage ribbon timing](https://wotblitz.com/en/news/ribbons) and [battle communication](https://wargaming.net/support/en/products/wotb/article/15399/).

For example, if an ally reports an opponent behind a building, the owner can use the report to turn toward that part of the map. The owner’s scope surface stays unavailable while the building blocks the view. If the marker expires, memory can retain its last report and age. HP, position and item cooldowns cannot silently refresh from the simulator during that interval.

## Actions and their consequences

| Player intention | Local or game effect | Current direct actor |
| --- | --- | --- |
| Drive, reverse, turn, stop or hold | Press, hold or release longitudinal and steering controls independently. Terrain, collisions and the vehicle determine the next pose. | Drive and turn, each with three choices |
| Look, aim, use sniper view or change magnification | Mouse or camera displacement, free look, enter/exit scope, zoom and optional ordinary target lock/unlock. The camera direction, intended point, actual reticle and gun position can differ. | Two nine-choice manual turret/gun increments. The headless path masks zoom and has no matched mouse camera, free look or lock. |
| Fire, reload or choose ammunition | Request trigger, request manual reload on eligible tanks, keep or select an equipped ammo slot. Selection, queued change, loaded round, accepted shot, hit and credited damage are separate events. | Trigger and three equipped ammo slots plus keep. No separate manual-reload action. |
| Use an item or special mechanic | Press an equipped active consumable or a vehicle/mode ability. The game determines applicability, acceptance and cooldown. Equipment and provisions are assigned before entry. | Three equipped consumable slots plus keep. Other ability controls need capability flags by tank and mode. |
| Coordinate, configure the view or manage battle entry | Quick orders, pings, chat, scoreboard, minimap controls, garage loadout, room/team/ready, battle entry and exit. Replay and spectator controls have their own context. | These are separate interface families. The trainer supplies the lineup, loadout and room. |

At the device boundary the player supplies keys, pointer motion and button edges. In Solbreaker the same intentions can go directly to the ordinary local command handler. The game's server decides the authoritative result of gameplay requests. Reticle movement, UI focus and magnification can have a local effect without a corresponding authoritative battle command. “Prioritize enemy B” and “go hull-down here” can be internal policy choices. The executable outputs still have to move the vehicle and its controls. The local 10 Hz decision rate is a trainer choice. [Control adapter](../solbreaker/neural_tank_controls.py) · [Decision cadence](../solbreaker/neural_tank_rooms.py) · [Wargaming controls](https://wargaming.net/support/en/products/wotb/article/15398/) · [Auto-aim settings](https://www.wargaming.net/support/en/products/wotb/article/15411/)

## What the Blitz sniper highlight represents

The installed Mac resources contain a palette labeled **Armor visualization** in `Data/optionsGlobal.yaml.dvpl`. The HUD settings page `Data/UI/Screens/Common/Settings/HUDOptionsPage.yaml.dvpl` declares an `ArmorHighlight` selector. The English settings in `Data/Strings/en.yaml.dvpl` name three legends. Wargaming confirms that players can switch among them. **Basic** uses red for less favorable areas. **Shoot at red** uses red for favorable areas. **Shoot at green** uses green for favorable and red for less favorable areas. The shipped palette also specifies a colorblind alternative and a separate HE damage color. A cross-replay “red versus grey” label can therefore reverse meaning. The active legend used to render each sample matters. [Wargaming highlight schemes](https://wotblitz.com/en/news/update-25-11)

Represent the cue as a **small spatial grid in the owner’s view**, aligned with the reticle. Keep the current shell, scope mode, displayed ring center/radius and view transform with it. Give each cell a visible-target mask, known/unknown status and the displayed cue under the current legend, including HE’s partial-damage indication. Preserve intensity where supported. Keep background, occluders, outline and undecidable cells separate from a confidently classified surface. Wargaming says some external parts and screen armor can be unshaded even when armor behind them would stop a shot. Plain scenery and an untinted tank surface must not produce the same positive teacher label. [Wargaming aiming guide](https://www.wargaming.net/support/en/products/wotb/article/15411/)

The render result, its shell dependence, and the selectable legends are evidenced. The stage at which the retail engine computes each component, the existence of a separately readable mask, and an exact per-pixel probability are unverified. The native simulator’s post-shot collision and damage results are available for scoring. Feeding them into the pre-shot actor would give it the answer to a different question.

For training, store each decision as four timestamped records. The **observation** holds the seat’s visible fields, their ages and validity, previous inputs and capability flags. The **action** holds the requested drive, turn, look, scope, trigger and item controls. The **response** holds observable effects such as an updated slot or a shot event, including any delay. The **training record** can later add the room’s authoritative outcome, teacher provenance and per-action label masks. The deployed actor consumes the observation and its own recurrent memory. This separation allows a missed shot, refused trigger and missing trigger label to teach three different things.

## First supervised exercise

Mac replay playback responded to the highlight setting. At 1:23 in a T-22 medium replay, two independent pauses showed the same partly obscured opponent at 147 m with the same ammunition selected. Nine target landmarks moved a median of 3.91 pixels horizontally and −2.56 vertically. After aligning those landmarks, eight cells in a 27×16 grid showed additional green tint across at least 80% of their area under every tested shift of up to two pixels per axis. The other 424 cells remain unknown. These measurements apply to the reviewed interiors of this encounter.

The wall, shell selector and clock supplied 25,264 control pixels. None met the color-change threshold calibrated on the controls. A separate pair captured the preceding instant when only the red outline was visible. Target landmarks then lined up within a fraction of a pixel, and neither palette added green in the two tested tank regions. An outline alone supplies no favorable label.

The frozen readout marked all eight supported cell centers as plain in Basic. It also marked two running-gear cell centers as plain where the pair supplied essentially no green evidence. Basic plain alone is therefore insufficient to label a cell favorable. The existing teacher consumes an authored 5×7 board. Its mapping from this 27×16 display grid, including the dispersion disk, still needs verification.

1. **Extend the display reference.** Obtain a matched observation at the same replay frame under both palettes. Match the recorder, camera pose, shell, zoom and reticle. Include partly obscured targets, chase view and HE. Mask cells whose geometry or display cue remains uncertain.
2. **Give the local teacher the player-equivalent grid.** On short-range clips with a known shell and legend, use the center of a large convex favorable patch and the observed dispersion ring for the user’s wait/press rule. Measure the favorable fraction over the entire disk. A missing grid, ambiguous untinted area or unreadable ring yields an unknown label. Record these as teacher decisions. Human action imitation needs an independently observed human input.
3. **Check the closed loop on one local seat.** Record the observation, the chosen control, the accepted game action and the next observation. A camera change must move the view appropriately, a shell change must update the cue when displayed, and terrain must still block it. Compare against independent recorder footage before using the local grid for seven-seat training. The same actor can then learn from ordinary gameplay controls and receive wins, hits and damage as later outcomes.

There are 535 distinct Hall of Fame games in the audited collection. The current decoder accepts 232 for movement, identifies 2,914 recorder projectiles and verifies zero target-choice labels. The existing 5×7 teacher already exercises the ring and patch logic on authored boards. The missing evidence for using its rule on genuine game views is a synchronized, shell- and legend-aware spatial input. [Replay audit implementation](../solbreaker/bot_replay_choice_audit.py) · [Board teacher](../solbreaker/neural_tank_board_teacher.py) · [Measured native results](NEURAL_END_TO_END.md)

### Shoot at Green experiment

In the T-22 replay, a reader using one Shoot at Green image and the shipping palette recovered seven of eight reference cells in the manually reviewed target regions. It missed the turret cell. It counted zero green pixels in the sampled foreground wall and outline-only controls. A later pair from the same engagement also showed the exposed side strip. The checks cover one encounter and depend on the reviewed foreground and target masks.

The seven contiguous cells supplied one offline patch-center selection. The displayed dispersion ring measured 281.47 pixels in radius with 29 of its 32 dots detected. A box containing the entire displayed opponent covered at most 73.47% of that disk, ruling out the 80% condition at that pause. Gun readiness and a settled ring were unknown. Five rows of square cells covering the ring diameter lost the narrow green strip entirely. Selecting the patch at its original resolution preserved the evidence.

The frozen Win-seeking controller reproduced five wins, three draws and zero losses against stock on the eight archived Fort Despair and Mines assignments. In a separate Fort Despair room, the observer counted 9,275 living-seat decisions with an opponent visible and zero scope images. The live-compatible Mac 11.21 client exposes an older red highlight and an undocumented inversion flag. The 11.22 replay client supplies Shoot at Green and returned error 126 on the local M48 Middleburg recording made with 11.21. The private server currently supports graphical battle entry on 11.21. [Build profiles](../solbreaker/build_info.py) · [Recorded-frame assay](../solbreaker/neural_tank_palette_check.py)

The follow-up used new development seeds 1724063411 on Fort Despair and 1724063412 on Mines, each played with two equipped Tier X lineups from both spawn sides. All five wins by the Win-seeking control came by capture. Each challenger subsequently played the same eight assignments against stock.

To repeat the replay check on the Mac with the retained original captures, run this from the repository root.

```sh
.venv/bin/python -m solbreaker.neural_tank_palette_check \
  --evidence runtime/tank-aware/replay-palette-pair \
  --palette '/Applications/World of Tanks Blitz.app/Contents/Resources/Data/optionsGlobal.yaml.dvpl' \
  --output runtime/tank-aware/shoot-green-experiment/replay-check.json
```

### Aiming in native simulator matches

The local Encounter simulator can give each NPC a 5×7 panel covering its personally visible opponent at short range. The panel estimates where a hit is likely to deal game HP damage. The estimate comes from completed stock-vs-stock matches. The first version pools contacts by ammunition and broad game component, such as the hull or turret. Two locations on the same component receive the same grade. Cover blocks the view and areas with insufficient data remain unknown. A missed or occluded point contributes zero to the favorable fraction of the aim circle. The original bot supplies the fallback when the panel has no favorable patch. Wargaming's Shoot at Green pixels were available separately in recorded footage. [Scope view](../solbreaker/bot_scope_view.py) · [Feedback collection](../solbreaker/bot_scope_feedback.py)

The archived 11.21 Mac client recognized the local Middleburg player replay and opened its offline-playback/login dialog. The Mac accessibility interface timed out when attaching to that window. This attempt supplied no new sniper frame. The evidence for the original client's finer tint remains the 11.22 recording above. For a graphical comparison against a live NPC, the input still needed is the same seat's rendered view at the same game time, with its selected shell and aim circle.

The aim-only version keeps the original trigger timing and points the turret at the center of the largest favorable rectangle on the panel. The aim-and-wait version checks the current gun direction before firing. It requires a favorable center and either a completed in-game aim timer or more than 80% favorable samples across the whole dispersion disk. The local disk uses 13 samples, so 11 favorable samples satisfy the percentage rule. Each accepted shot has a projectile ID that links the decision to the actual simulated impact. [NPC policy](../solbreaker/bot_scope_policy.py) · [Comparison runner](../solbreaker/bot_scope_evaluation.py)

| Seven-bot team facing stock | Wins | Draws | Losses | Shots | Team damage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Win-seeking | 5 | 3 | 0 | 464 | 93,265 |
| Component cue, original trigger timing | 4 | 4 | 0 | 550 | 91,811 |
| Component cue, wait for aim | 3 | 2 | 3 | 439 | 85,173 |
| Finer region cue, original trigger timing | 5 | 3 | 0 | 538 | 84,001 |
| Finer region cue, wait for aim | 2 | 3 | 3 | 364 | 70,344 |

Of the 116 shots released by the component cue's wait rule, all 116 hit the intended opponent and 76 dealt HP damage. In one engagement the bot passed up 11 trigger opportunities before the aim timer finished. With 10 of 13 samples favorable, it then fired and dealt 230 HP. In eight engagements the target left view while the bot waited. The finer region cue matched the original bot's outcome on each of the eight openings when it kept the original timing. Its wait rule withheld 796 trigger checks and the target left view during 11 waits. It lost three games the original bot won or drew. These 40 scored games share eight opening assignments and just two independent map-and-seed combinations. They support retaining the incumbent as the baseline.

One paired native check kept the state and random-number generators identical up to a change in one NPC's aim. Its shell hit the same opponent at a position 0.58 game units away from the original impact. Both shots dealt zero damage. Across all 289 shots directed by the two component-level variants in normal matches, none had a lower-graded original point at the last panel update before firing. The finer cue did make this correction six times with original trigger timing. Four of those six shots damaged the selected opponent. It also made this correction four times under the wait rule, where all four shots hit the opponent and dealt zero damage. The ordinary game can disperse a shot away from the requested point.

A passive observer checked the actual landing point in the first Fort Despair game with each finer variant. In the aim-and-wait game, 19 of 20 directed shots struck a higher-rated region. Shot 114 moved the original aim from outside the target, fired with 11 of 13 disk samples favorable, landed on a higher-rated region and dealt 283 HP. Shot 46 moved the original aim from a lower-rated region, fired with 12 of 13 favorable samples, landed on a higher-rated region and ricocheted for zero HP. Both reruns reproduced the original scorecards.

On the evaluation Mac, `runtime/tank-aware/weakpoint-shot-review/vickers-shot-review.mp4` shows those two decisions from the Vickers Light. The cyan cross marks the original requested point at acquisition, and the gold diamond marks the correction. The 5×7 grid records the bot's latest aim sample. The 13-dot disk shows its separate trigger check. The film slows and pauses the native clock so each decision is legible. The neighboring `full-match.html` opens on the Vickers Light and includes all seven friendly perspectives over 4:08. Its schematic map omits obstacles that the close-ups reconstruct. The headless evaluation produced simulator observations and projectile records. A retail `.wotbreplay` would require a connected Blitz client recording the seat during the match.

Across eight separate calibration-check games, a shot that struck a visibly favorable component dealt damage 254 times in 433 contacts (58.7%). The lower-graded components yielded damage 46 times in 123 contacts (37.4%). Another 171 contacts had unknown grades. These are outcomes conditional on making contact. A different aim point changes the chance of a hit as well as the chance of damage after contact.

A second experiment divided each component into six regions on the shooter's simulated display. It fitted the probabilities from 2,261 contacts, then evaluated 707 contacts in eight different games. The difference in damage rate between higher- and lower-ranked regions on the same component was +12.5 percentage points, with a whole-game 95% bootstrap interval from −8.2 to +34.7. Overall probability error (Brier score) changed from 0.24765 to 0.24732. That result missed both predeclared criteria for a better cue. In one additional Fort Despair game, a single bot changed its aim 19 times and took two shots directed by the finer grades. Both hit the selected tank and dealt zero damage. [Finer display and study](../solbreaker/bot_scope_cells.py)

To isolate aim choice from movement, the stationary practice drill took the first eligible encounter on the first Fort Despair opening, held the vehicles still, and selected both test points before firing. Each pair used the same initial game state, shell, completed aim timer and random seed. The component-level cue dealt damage in 11 of 16 shots at its preferred spot and 7 of 16 at the lower-rated spot (3,466 versus 2,154 HP). For two spots **on the same component**, the finer cue dealt damage in 13 of 16 versus 11 of 16 (4,127 versus 3,466 HP). In the latter test two matched outcomes improved and fourteen tied. All 64 shots hit the tank. The lower-rated spot in the finer test was also the preferred spot in the coarser test. Those 16 paired repetitions reproduced the same projectile trajectories and damage. This is one stationary encounter. [Practice runner](../solbreaker/bot_scope_practice.py)

Remembering what happened against the current opponent helped predict the next shot. An eight-game study kept feedback seen by the same NPC in the preceding 20 game seconds with the same shell and a similar view of the same opponent. Of 665 eligible contacts, 146 repeated a region for which the NPC already had feedback. On those repeats the probability error fell from 0.24132 to 0.17929. Using all recent contacts on that opponent's component scored almost identically (0.17932). Only 18 of the repeats included a previous hit on a different region of that component. This supports an encounter-memory feature. It supplies little evidence for choosing one neighboring spot over another. [Personal feedback study](../solbreaker/bot_scope_memory.py)

To reproduce on the Mac with the retained development openings and control scorecards, run the following from the repository root. Each command can resume its own interrupted output folder. A fresh folder starts an independent repeat.

```sh
experiment=runtime/tank-aware/shoot-green-experiment
output=runtime/tank-aware/weakpoint-repeat
.venv/bin/python -m solbreaker.bot_scope_feedback \
  --game '/Applications/World of Tanks Blitz.app/Contents/Resources' \
  --output "$output/feedback" --workers 4
.venv/bin/python -m solbreaker.bot_scope_evaluation \
  --plan "$experiment/fresh-development-plan.json" \
  --controls "$experiment/fresh-development-control" \
  --evidence "$output/feedback/evidence.json" \
  --output "$output/matches" --workers 4
.venv/bin/python -m solbreaker.bot_scope_cells \
  --source-plan "$output/feedback/feedback-plan.json" \
  --output "$output/regions" --workers 4
.venv/bin/python -m solbreaker.bot_scope_cell_matches \
  --plan "$experiment/fresh-development-plan.json" \
  --controls "$experiment/fresh-development-control" \
  --audited-controls "$output/matches" \
  --source-plan "$output/feedback/feedback-plan.json" --model "$output/regions/model.json" \
  --output "$output/region-matches" --workers 4
.venv/bin/python -m solbreaker.bot_scope_practice \
  --plan "$experiment/fresh-development-plan.json" \
  --coarse "$output/feedback/evidence.json" --fine "$output/regions/model.json" \
  --output "$output/practice" --workers 4
```
