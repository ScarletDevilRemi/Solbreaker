# Replay label QA (for review before any replay training)

2-3 December 2026. Nothing has been trained on replay data. This report says, for each action head
of our policy (`solbreaker/rl/env.py`), how a label would be derived from a recording, how often it
can be, and what evidence there is that it is right. Numbers come from all 535 replays in
`~/Downloads/training replays` (read only): 384 from client 11.22.0 and 151 from 11.22.0_apple, 30
maps, 37.2 h of recording, 6 696 shots by the recorders.

Reproduce (writes to `runtime/replay-tables/`, gitignored):

```
python -m solbreaker.rl.replay_decode ~/Downloads/'training replays' --workers 2
python -m solbreaker.rl.replay_qa alignment --game "$G"
python -m solbreaker.rl.replay_qa records
python -m solbreaker.rl.replay_qa labels
```

## 1. Decoding and coordinates

- **Decode:** 535/535 replays decoded, 0 errors (about 2 min with 2 processes, 426 MB of tables). Per
  battle: every 0x0A pose, the recorder's 0x27 camera/aim records, tracers, kind 5 creates, all kind 7
  property and kind 8 method records, small records of other kinds, and the roster.
- **Roster and teams:** the Avatar's method 48 at battle start is a protobuf with one entry per
  player: vehicle entity id, compact descriptor, nickname and **team**. It decodes on 534/535 replays
  (14 players each); the recorder's own descriptor matches `meta.json` on all 534.
- **Alignment: all 30 maps use our coordinates unchanged (identity transform), with the same team
  numbering.** Per map: 99.5-100 % of tank positions inside our playable bounds; median |y_replay -
  our terrain height| is 0.005-0.018 m; every recorded first pose (first 3 s) is exactly on one of
  our spawn points of the same team number (median distance 0.0 m on every map, ~350-580 m to the
  other team's). The three mirrored variants are clearly worse (median height error 4-5 m). On faust,
  forgecity and milbase 14-19 % of samples sit more than 1 m above the terrain, which fits tanks on
  bridges and building roofs, not a transform. Details: `runtime/replay-tables/qa/alignment.json`.
- **Not checked:** the capture point. The replays are random battles (`arenaBonusType` 1), not
  necessarily Encounter, so our Encounter circle is not a fair comparison.

## 2. Record search

| What | Record | Status | Evidence |
|---|---|---|---|
| Shell selected | Avatar method 7 `<BI>`, setting byte 0 | **Confirmed** | 4 472 selections (3 823 switches). The selected shell equals the shell whose ammo count drops at the shot (Avatar 17 kind 10 rows) for **6 645 of 6 661** shots (99.8 %). Settings 1 and 18 are other messages with the same method. |
| Consumable used | Avatar method 17 `<BIHBhh>`, kind 11 (equipment slot), state 2 | **Confirmed by protocol, timing plausible** | Our own server sends the same message for the same purpose (`battle.consumable_message`: 1 ready, 2 active, 3 cooldown). 1 496 activations; 1 192 are followed by state 3 (cooldown) for that slot. Slot index = order in which the three slots are first listed (activations per slot 428/528/540). That this order matches the in-game slot order (and ours) is **not checked**. |
| Ammo per shell, reload | Avatar 17 kind 10; Avatar method 12 `<IBf>` | Confirmed (ammo), candidate (reload) | Ammo count drops at 6 661/6 696 own shots. Method 12 = (vehicle, state, seconds): state 3 at each shot with the reload time, 0 when ready. |
| **Sniper / arcade view** | misc kind 23, u32 | **Strong candidate, not confirmed** | Value 0 covers 22.8 % of the recorded time but **77.3 % of own shots** (5 173 of 6 696). In state 0 the camera pitch (0x27 field 1) has median 0.7° (p10 -1.7, p90 4.4): a camera at gun height. In state 1 the median is 9.4° (p10 2.5, p90 15.0): a camera above and behind. Rare values 0x80000000/0x80000001 (0.2 % of time). A playback check (toggle sniper mode and watch the record) has not been done. |
| Zoom level | misc kind 31, f32 | Candidate | ~3 000 per battle, mostly at 27.0, 16.9 and 6.8 with values in between when shooting in state 0; meaning (field of view? distance?) not established. |
| Lock / marker target | misc kind 4 (u32 entity) | Candidate | Always an enemy vehicle id (1 525/1 525 in 120 replays). Possibly the auto-aim lock target; not checked. Kind 33 also carries entity ids (mixed teams). |
| Hull pose, turret/gun | 0x0A, 0x27, vehicle property 2 | Confirmed earlier (STAGE0_RESULTS 5, 7.13) | |
| Not found | — | — | No record of raw control input (keys or joystick). No explicit "fire pressed" separate from the tracer. |

## 3. Labels per head

Decisions are 10 Hz steps from the recorder's first to last own pose record (1 335 200 in all; this
includes the countdown and, where the replay continues, time after death, so coverage of live play
is somewhat higher than shown). View mode uses the kind 23 candidate above.

| Head | Derivation from the replay | Coverage: sniper (305 k) / arcade (1 030 k) | Accuracy evidence | Verdict |
|---|---|---|---|---|
| `drive` | Hull displacement and yaw change of own 0x0A poses between steps -> forward/back/turn | 99.9 % / 94.5 % (fresh pose within 0.25 s) | Motion is unambiguous in direction: of 1.26 M pose steps 51 % forward, 16 % backward, 31 % still, 2 % turning in place, 0.03 % sideways drift. **But the input is not recorded**: coasting, braking and the analog stick (mobile) cannot be told apart from released keys. The label is "what the hull did", not "what was pressed". | Usable as a motion label, with known bias |
| `target` | Enemy (roster team) whose fresh 0x0A position is nearest to the 0x27 aim point, within 6 m | 41.3 % / 8.2 % | Aim point to that enemy's origin: median 2.75 m, p90 3.9 m (sniper); 2.9 / 5.0 m (arcade), i.e. on the hull, not between tanks. The 6 m radius is a choice; overlapping tanks can be confused. Kind 4 (above) might give the lock target directly. | Usable; check overlaps |
| `cell` / `sub` | Project the aim point on the target's grid (`teacher.aim_pixel`, same as the teacher labels) | same as `target` | One frame was checked (STAGE0_RESULTS 7.13): rebuilt gun within 0.02° of the recorded aim, residual 0.1-0.26° after the camera fit. At 150 m that is 0.3-0.7 m: about one 12x12 cell (0.6 m on a 7 m tank) and several 48x48 pixels. Target poses are 10 Hz while the aim is 60 Hz: a target at 10 m/s moves up to 1 m between pose records unless interpolated. So **cell within about ±1, `sub` not reliable** without pose interpolation and more frames checked. | Cell usable after interpolation; sub not yet |
| `lead` | Not identifiable | — | The recorded aim point is a single point; it cannot be split into "cell" and "lead". A player leading a moving target aims off the silhouette. Choose a convention (zero lead, the offset absorbed into the cell, clipped to the grid) or derive lead from target velocity times flight time when the aim is off the silhouette. Either way it is a modelling choice, not a measurement. | Decide convention first |
| `look` | No target: camera yaw (0x27 field 0) relative to the hull yaw -> 16 bins; pitch from the aim point -> 3 bins | 58.7 % / 89.0 % | Exact from the records (the camera yaw is the player's view direction). Our 3 pitch bins (±0.06 rad) are coarse compared with the recorded pitch. | Usable |
| `fire` | Own tracer (Avatar method 29) in the step | 6 696 shots: 5 173 sniper / 1 523 arcade (0.5 % of steps) | Exact: one tracer per shell fired; also matched by the ammo-count drop for 99.5 %. | Usable (rare class) |
| `shell` | Change of the selected shell (Avatar 7, setting 0) in the step -> slot | 3 823 switches | Confirmed 99.8 % against the fired shell (above). Slot index = position of the shell in the ammo rows. | Usable |
| `consumable` | Avatar 17 kind 11 state 2 in the step -> slot | 1 496 activations | Protocol meaning confirmed; slot order not checked. | Usable after slot-order check |

## 4. Open points for review

1. Confirm the view-mode record (kind 23) by a playback test before using "sniper vs arcade" in any
   split or label.
2. `lead` convention and whether `sub` labels are wanted at all from replays.
3. `drive` labels are hull motion, not inputs: accept, or train only on non-ambiguous steps.
4. Consumable slot order against the in-game HUD.
5. Coverage counts include countdown and post-death time; restrict to alive in-battle steps when
   building a dataset.

## How the sniper-view candidate (kind 23) was checked

Offline only, from the decoded tables of all 535 replays (`solbreaker.rl.replay_qa records`); no
playback or screen capture was used:

1. Search: the record kinds of 64 bytes or less were listed with their counts and value ranges
   (`runtime/replay-tables/qa/records.json`). Kind 23 is a u32 that takes two main values (0 and
   1; rarely 0x80000000/0x80000001) and changes during battles, as a view toggle would.
2. Shots: the state at each own tracer (Avatar method 29) was read. State 0 holds 22.8 % of the
   recorded time but 77.3 % of the shots (5 173 of 6 696). Players aim most shots in sniper view,
   so state 0 = sniper fits; the reverse mapping would mean most shots are fired from 22.8 % of the
   time spent in arcade view, which is implausible.
3. Camera: 0x27 field 1 (camera pitch, established in stage 0) has median 0.7° in state 0 (a camera
   at gun height, as in sniper view) and 9.4° in state 1 (a camera above and behind the tank, as in
   arcade view). The distributions barely overlap (state 0 p90 4.4°, state 1 p10 2.5°).
4. Kind 31 (a float clustering at 27, 16.9 and 6.8) looks like a zoom level; its relation to
   kind 23 was not measured.

Not yet done, and needed before "sniper vs arcade" is used as a label: play one replay in the client
(the coordinator thread has the screen-capture approvals), note the times the view switches on
screen, and check that kind 23 flips at those times (to within one record).

## Decisions (Tyler, 2 December 2026)

Relayed by the coordinator; recorded here as the rules for replay labels.

**(a) Lead and aim.** Lead is not taught by supervised rules; it is left to RL. Replays get a new
**aim-point label** instead of forcing the aim into `cell`/`lead`:
- at every trigger pull (own tracer), the raw aim point, whether or not it is on a target;
- throughout the replay (10 Hz), the aim point as a "where they are looking / anticipating" signal.

Proposed design (not yet implemented):
- Own-tank frame: yaw and pitch of the aim ray relative to the hull (and to the turret), plus the
  range to the aim point, bucketed log-uniformly. This is defined for every step, needs no target,
  and is what the client actually sends.
- When an enemy is visible and the ray passes within a few metres of it: the point relative to that
  enemy's hull (forward/right/up offset in metres). That also shows lead as an offset ahead of a
  moving target.
- Flags for "on target" and "at a trigger pull".

**(b) Holding position.** Still steps are a real driving choice. They stay as `stop` labels and are
not dropped. (Teacher data already does this: `drive` class 0 = no input, about 45 % of steps.)

**Playback check requested.** I opened one replay in the stock Blitz app, read only from
`~/Downloads/training replays`, so Tyler can check sniper view and the consumable slot by eye:
`cac5d363d1843241e1e64cb1033bee86.wotbreplay`. Details:
- neptune, GB141 GSOR (a tank destroyer), 182 s recording.
- 43 kind 23 flips; 22 own shots; 3 consumable activations.

All times are seconds of recording time, from the replay's own clock; camera records start at
6.9 s.
- Kind 23 changes (time, new value): 6.8 → 1, then alternating 0/1 at 48.3, 50.4, 52.8, 56.3,
  58.8, 61.6, 63.7, 66.9, 68.8, 72.1, 74.6, 77.6, 81.1, 83.7, 86.6, 89.9, 94.8, 96.1, 101.2,
  102.5, 107.0, 108.5, 112.2, 113.9, 117.4, 119.6, 123.3, 126.0, 130.4, 132.2, 135.3, 138.4,
  141.2, 144.6, 152.7, 155.2, 159.5, 161.3, 165.4, 166.3, 171.1. The last change is at 171.8 → 1.
- Own shots: 50.6, 56.5, 61.7, 66.8, 72.1, 77.7, 83.9, 89.9, 96.2, 102.4, 108.4, 114.1, 119.7,
  125.9, 132.2, 138.1, 144.5, 150.3, 155.2, 161.3, 166.3, 171.9.
- Consumable activations (Avatar method 17, kind 11, state 2; compact id): 54.8 (4859),
  67.8 (1531), 148.5 (4859).

**Caution, a new observation.** In this replay nearly every shot comes 0.1-0.3 s after kind 23
switches to **1**, and kind 23 drops back to 0 about 2.5 s later. That is the opposite of the
aggregate (state 0 held 77 % of all shots). So kind 23 may not be the view mode, or its meaning
may depend on the vehicle (this one is a tank destroyer). The playback check should settle it.

### Playback check result: view mode confirmed (2 December 2026)

**Kind 23 is the view mode: 0 = sniper, 1 = arcade (third person). Confirmed.**

Method: the coordinator's session sampled 25 frames from the stock Blitz client playing
`cac5d363d1843241e1e64cb1033bee86.wotbreplay`, about 1 Hz, and labelled each frame sniper or
third person by eye. Those labels were then compared with kind 23 at the same moment.

- Offset: recording time = playback time + 7.4 s. Camera records start at 6.9 s recording time.
- Result: with 0 = sniper, **24 of 25 frames agree**. The reverse mapping reaches at best 18 of 25
  at any offset.
- Why the shots look the other way round: the player leaves sniper view right after each shot,
  and the shot's tracer is recorded just after the switch to 1. So in this replay the shots fall
  0.1-0.3 s after kind 23 becomes 1.

Still unchecked: consumable slot order (which slot each method 17 kind 11 activation is).

### Playback check result: consumable slot order (2 December 2026)

Client check (by the coordinator's session, replay `cac5d363`): the HUD shows three consumable
buttons, top to bottom R, F, V. The cooldown counter appeared on **F** after the activation at
54.8 s, on **V** after 67.8 s, and on **F** again after 148.5 s (recording times).

Decoder side (Avatar method 17 `<BIHBhh>`, kind 11 = consumable slot). There is no explicit slot
index; each row carries a compact id. In this replay:

| recording time | rows (compact id, count, state, remaining, total) |
|---|---|
| 7.6 (first listing) | 5371, 4859, 1531, all state 1 (ready) |
| 7.6 (second listing) | 4859, 5371, 1531, all state 1 |
| 54.77 | 4859 state 2 (active), 20/20 s |
| 67.77 | 1531 state 2, then state 3 (cooldown) 64/64 s |
| 74.67 | 4859 state 3, 68/68 s |
| 148.45 | 4859 state 2, 20/20 s |

So F = 4859 and V = 1531, which leaves R = 5371.

**Result:** the order of the *first* kind 11 listing at battle start (5371, 4859, 1531) equals the
HUD order R, F, V (top to bottom). The second listing in the same packet (4859, 5371, 1531) does
not, so it must not be used for slot order.

**Mapping for labels:** slot index = position of the compact id in the first kind 11 listing
(0 = R/top, 1 = F, 2 = V).

Confidence: one replay, with two of the three slots observed directly; R follows by elimination.
Before the mapping is relied on, it should be spot-checked on more replays: whenever the first
listing is present, it should name every slot later activated.
