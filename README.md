# Solbreaker

![Solbreaker](solbreaker/assets/launcher-cover.png)

A self-hosted multiplayer tank server with a desktop launcher and terminal interface.
The native Mac port supports live local battles with the Mac App Store build
**11.21.220_7376181**. Build **11.22.189_7407163** supports the garage and replay playback.
The Windows and Proton game adapters use **11.21.0.1235_7376187**.

<!-- release-download:start -->
[Download 0.4.1](https://github.com/unisequence/Solbreaker/releases/tag/v0.4.1)
<!-- release-download:end -->

[All releases](https://github.com/unisequence/Solbreaker/releases) ·
[Report a bug](https://github.com/unisequence/Solbreaker/issues/new/choose) ·
[Руководство на русском](README.ru.md)

Solbreaker includes accounts, a garage, multiplayer rooms, 7×7 bot battles,
base capture, supremacy and battle results. Run a local server for yourself,
host a LAN game, or connect to another server. Tanks, maps and bot settings
are selected inside the game.

Choose **Proving Ground** in the hangar to drive the suspension circuit, test
shots or try Gravity and Mad Games abilities together. You can also select the
map in a training room.

Back up server data before updating. The project does not include the game
client or its assets. Setup uses your compatible copy.
Setup creates a separate game client. The Windows and Proton versions apply
build-pinned executable and UI adapters. [Client patches](docs/CLIENT_PATCHES.md).

## Start playing

The desktop and terminal launchers default to English. The language selector
at the top of the desktop window saves your preference. To open the terminal launcher
in Russian, run `./launch-tui.sh --language ru` on macOS or Linux, or
`launch-tui.cmd --language ru` on Windows. The private game also starts in
English. To change the game language, open **Settings → Other → Language**
in the garage. The game remembers your selection.

### macOS

Build from this checkout for the native Finder launcher, terminal interface,
server and private game copy. The upstream 0.4.1 release downloads serve
Windows and Linux.

For a first build, use macOS 14 or newer for the desktop launcher, Xcode
Command Line Tools, native CPython 3.12 and Rust 1.85 or newer. On Intel,
install the OpenSSL development files for x86_64. If you use Homebrew,
run `export OPENSSL_DIR="$(brew --prefix openssl@3)"` and start
`./launch-gui.sh` in that terminal for the first installation.

1. Double-click **launch-gui.command** in Finder. The first run prepares the
   Python environment and builds **runtime/Solbreaker.app**. You can open
   that app directly on later runs. Keep it with this checkout.
2. On **Game**, check **Game resources**. For live battles, select your copy
   of **World of Tanks Blitz.app 11.21.220**. If you have it in a personal
   backup, restore it to a separate folder and use **Choose app…**. Give each
   build its own server state and **Local game copy** folders.
3. Click **Prepare server**, then **Prepare game copy**. The launcher shows
   progress in **Logs** and returns to **Game** when each operation succeeds.
   The server stores accounts and keys in `data`. Client preparation verifies
   the source app, clones it with copy-on-write on the same APFS volume and
   signs the separate `lab-client/Solbreaker Local Game.app` for the local
   connection. It has its own macOS sandbox and login storage. Keep the
   source app available to the server. Repeating preparation with the same
   profile reuses the signed copy.
4. Click **Open garage**. The launcher starts a stopped local server, waits for
   readiness and opens the separate game. First launch may show the game's
   license screen. Use only a local Solbreaker account. Setup
   writes the initial credentials to `data/private/initial-login.txt`.
   Choose **Window → Exit Full Screen** or press **Control–Command–F**
   to use the game in a normal window.
   **My server** provides manual start and stop controls. Closing the
   launcher stops a server it started.

Use **Game → Open replay…** to select a compatible `.wotbreplay` for the
private Mac game. Finder keeps your existing default replay viewer. If the
game opens at the login screen, sign in to the local server and the
selected recording starts. **View trajectory…** opens the launcher's map
view of the recording.

The native client played Wargaming's 7×7 training-room recording on
Port Bay from build `11.22.0`. The Mac installation includes the recording's
metadata. Its matching playback stream comes from Wargaming's Windows
package. A separate 14-player Mines recording from build `11.22.0_apple`
also played and sought from 0:02 to 1:25. Live private battles in the
11.22 Mac client remain unavailable. [Replay inventory and source](docs/SOURCES.md#native-mac-replays)

To open a replay from a terminal, start the local server and run this
command with your replay path.

```sh
.venv/bin/python -m solbreaker launch-client --lab lab-client --replay "/path/to/match.wotbreplay"
```

For terminal setup of a live 11.21.220 game, substitute the path to your
restored app and choose fresh state and client folders. Omit the `--client`
option for a dedicated server.

```sh
./setup.sh --game "/path/to/restored/World of Tanks Blitz.app" --state data-11.21 --client lab-client-11.21
./start-server.sh --state data-11.21 --log-file data-11.21/server.log
```

For an existing host, select the same pinned build used to prepare its
server state. This example uses an installed 11.22.189 app and the default
folders. With the server running, use the second command in a separate
terminal to open the game.

```sh
.venv/bin/python -m solbreaker prepare-client --game "/Applications/World of Tanks Blitz.app" --output lab-client --connection data/connection.json
.venv/bin/python -m solbreaker launch-client --lab lab-client --connection data/connection.json
```

`./launch-tui.sh` provides the same local preparation and **Open garage** actions in
the terminal. To host for Windows or Proton, select the compatible Windows
11.21 Steam depot in **Game resources** and prepare a server with that build.
Update the macOS port from its Git branch.

On Apple Silicon, **11.21.220** loaded a live 7×7 Encounter battle on
Middleburg. The player entered in an M48 Patton with six allied bots and seven
opponents. The server accepted the player's controls, and the game's battle
HUD showed the score changing from 1–0 to 6–3. [Compatibility findings](docs/SOURCES.md#game-compatibility-research)

On **11.22.189**, two players signed into separate native windows and joined
opposing teams in the same Mines training room. Both windows showed the
rosters and Ready status. The server declines battle starts and reconnects
on that build because its live Avatar and Vehicle protocol is incompatible.
In a separate server benchmark on Mines, a scripted 7×7 battle with 13 bots
ran at 60 simulation steps per second.

### Human players and frozen combat bots

On a server with a battle-compatible graphical client, start the server with
the frozen combat policy you want to play against. The server prints its SHA-256
at startup and retains those exact weights until it stops.

```sh
./start-server.sh --state /path/to/compatible-server-state \
  --combat-roster-policy /path/to/checkpoint.policy.npz --combat-roster-side both \
  --practice-fittings --bot-match-strategy supplies-only
```

Select a Tier X tank in the garage and create an Encounter training room on
Middleburg. With your player on Team 1, enter `[bots 6:7]` at the start of the
room description, use normal battle settings, then mark yourself ready and start
the battle. The six friendly and seven opposing bots share the checkpoint.
To face seven checkpoint bots alongside six stock allies, select side `2` in
the command. The policy chooses a visible opponent or holds fire once per
second. The game server supplies driving, aim and vehicle physics. Your tank
uses the client's ordinary player controls.

On macOS the launcher runs the battle simulation in a dedicated process and
keeps the game's network connection on its own event loop. It also enables
the project's native movement and terrain-query optimizations.

For a normal macOS window, quit the private game, then pass `--windowed` to
`launch-client`. This sets the private game's saved display preference. You can
switch back with the game's Window menu.

```sh
.venv/bin/python -m solbreaker launch-client --lab /path/to/prepared-client --windowed
```

To prepare a player's garage, stop its local server and run the following command
with that practice account's numeric ID. It uses the garage's usual credit
prices. A full pass over a fresh Tier X collection costs roughly 274 million
local credits. The command fits each owned Tier X tank once and preserves
subsequent garage edits. The `--practice-fittings` server option supplies NPC
inventory before each regular mixed 7v7 Encounter. The `supplies-only` controller
chooses when to request shells and consumables during play.

```sh
.venv/bin/python -m solbreaker.practice_garage --state /path/to/compatible-server-state \
  --account-id 2 --nickname MiddleburgDriver --report /tmp/practice-garage.json
```

The 85 presets use 867 complete public vehicle equipment selections and 76
complete recorder provision sets from 510 ordinary matches in a 535-replay
Hall of Fame sample. Each seat counts once per match. Equipment is ranked
per slot for the same tank, with its class breaking ties. Provision sets are
ranked first for the tank, then its class, then the whole sample. The loader
checks each choice against the installed gun and game catalog, and maps ration
bonuses to the tank's own national food. Five models had no directly observed
equipment and 46 had no directly observed provision set. These presets describe
that replay sample. The source data and extraction method are in
[`tier-x-practice-fittings.json`](solbreaker/assets/tier-x-practice-fittings.json)
and [`build_tier_x_fittings.py`](tools/build_tier_x_fittings.py).

The Mac server loaded 7,277 of the 7,301 selectable chassis, turret, gun and
engine combinations from the installed game. It declines 24 combinations
across the T-43, E 75, two Škoda variants and Titan Strife because their
collision parts or armor material values could not be resolved.
Terrain, collision geometry, team spawn heights and bot navigation prepared
successfully for all 61 stock map choices and Solbreaker's Proving Ground.
On each of those 62 maps, two server-side vehicles spawned on opposing teams
and responded to controls during 36 native simulation ticks.

To check multiplayer on the server, point the command below at prepared
server state. It uses the configured game resources and creates two
disposable local accounts in a separate test database. Both players sign
in and join the queue. One cancels, and the server admits the other
against a bot. Both players then join opposing teams in a training room
on Mines with one AI tank. The check places the players on nearby
training spawns and verifies that each damages the other and receives a
saved battle report. The command prints a
JSON report on success. Your regular accounts stay in their own database.
In the desktop launcher, choose **Server benchmark → Test multiplayer**.
The **Logs** page shows progress and results, and the launcher saves the
latest successful report to `runtime/multiplayer-check.json`.

```sh
.venv/bin/python -m solbreaker multiplayer-check --state data
```

### Train a neural team with self-play

The end-to-end project uses one tank-aware actor for driving, turret movement, firing, ammunition and consumables. Pretraining uses Hall of Fame movement, actual Blitz scope colors and native game-button demonstrations. The headless evaluator tests those controls with HUD and minimap data. Per-tank scope images have been verified in recorded replays only. [Current end-to-end training and verification](docs/NEURAL_END_TO_END.md)

The movement specialist runs multi-agent PPO on full native seven-a-side games. It selects destinations and holds while the game controllers handle combat. Its trainer supports replay warm starts, interrupted-run recovery, paired stock-anchored Elo evaluation and portable hardware benchmarks. [Terminal commands and model details](docs/NEURAL_SELF_PLAY.md)

The combat trainer gives each bot a choice once per second to engage a visible opponent or hold fire. It supports both stock imitation and learning from random weights, with a damage reward that fades as training progresses. [Combat training and overnight evaluation](docs/NEURAL_BLITZ_COMBAT.md)

For the experimental player-view actor, replay shading annotations, and a training curriculum that hands control to both teams at first contact, see [Learning from the Blitz player view](docs/NEURAL_PLAYER_VIEW.md).

### Train bots from native Mac replays

`bot-train` fits a short-horizon movement model from the recorder’s own driving
and nearby teammates. Supply at least five complete 7×7 Encounter replays from
`11.22.0_apple`. Put the paths in a local JSON array, using absolute paths or
paths relative to the JSON file. Training holds out whole battles and compares
the model with a constant-velocity forecast. The output includes a scorecard
summary and an experimental opponent-choice model trained on identifiable game
contacts. A contact identifies the tank hit. It does not establish where the
recorder intended to aim.

```sh
game='/Applications/World of Tanks Blitz.app'
models=runtime/bot-learning
.venv/bin/python -m solbreaker bot-train --inputs replays.json --game "$game" --output-dir "$models"
.venv/bin/python -m solbreaker bot-evaluate --game "$game" --movement-policy "$models/movement-policy.json" --maps rudniki fort --seeds 61001 61002 --output "$models/evaluation.json"
.venv/bin/python -m solbreaker serve --state data --movement-policy "$models/movement-policy.json"
```

Each evaluation runs both team assignments with the same map, vehicle models
and seed. Headless matches advance the normal arena clock without sleeping or
rendering. The report includes wins, draws, damage, capture activity and
simulated seconds per wall-clock second. Set `--workers` to run multiple
maps concurrently. Server bots keep using stock AI until
you supply a model. In the desktop launcher, choose **My server → Bot movement
model**, select `movement-policy.json` and start the server. Clear the field to
use stock bots again. **Server benchmark → Test multiplayer** uses the selected
model in its disposable training room and reports its decision counts.
The optional `--target-policy` flag explicitly enables the
experimental opponent choice. Native 11.22 live battle admission is still
unavailable.

To fit when the bot should use learned movement, run `bot-train-gate` with
`--game`, `--movement-policy`, `--output-dir` and optionally `--workers`.
It compares five controllers in paired development games. Pass the resulting
`movement-gate.json` as `--movement-gate` alongside its movement model when
serving or evaluating. For a comparison with historical player scores, run
`.venv/bin/python -m solbreaker.bot_replay_evaluation --help`. This compares
the recorder’s seat on the same map and vehicle lineups with fresh AI matches.
Its `--opening-policy` option applies a trained opening to that seat only.
Use `--loadouts recorded` to equip both teams with the vehicle modules the
replay identifies and give the recorder its verified starting ammunition.
The report lists any fallback to stock equipment. It includes per-match
damage, rank within the team, share of team damage, direct hits and damaging
hits. Each recorder score also includes its damage percentile against the other
thirteen participants in the archived game. Ties count half. The HP-adjusted
percentile uses the starting maximum HP of each vehicle and is available when
all compared values are known. Partition summaries weight each match equally.
The simulated recorder plays a separate battle with the same lineup. Run with `--candidate-difficulty hard` to compare the built-in normal
and hard presets for that seat. The other thirteen bots keep their normal preset.
Add `--spawns recorded` to match countdown positions against authored map
pads. The evaluator changes a team's starts only when every seat has a
unique match. Its report identifies which teams kept the standard starts.
Add `--starting-hp recorded-friendly` to use the original friendly team's
full starting HP. All seven tanks must have matching pre-battle HP and
maximum HP in their public vehicle data and final scorecards, and a fresh
countdown observation. Opponents keep their module-derived HP. The default
uses module-derived HP for both teams.

`bot-train-opening` fits the first patrol destination against full headless
match outcomes. It prefers the most outright wins, then the most draws when
the win counts tie. Use `--training-objective elo-score` to select by chess
points. It takes `--game`, `--output-dir` and `--workers`. Supply its
`opening-policy.json` to `serve` or `bot-evaluate` with `--opening-policy`.
In **My server**, the **Bot opening model** field can be used alone or together
with **Bot movement model**.
For offline 15-second waypoint experiments, add `--save-demonstrations` to
`bot-train`. It saves anonymous recorder tracks and teammate openings from
training matches. Run `.venv/bin/python -m solbreaker.train_bot_macro --help`
for the waypoint training options.

The minimap positioning model learns from recorded movement and the results
of headless matches. It periodically chooses a destination on the game navigation grid using
the bot's location, recent motion, nearby teammates, game clock and map.
To fit it, save the training-team activity along with the recorder tracks.

```sh
.venv/bin/python -m solbreaker bot-train --inputs replays.json --game "$game" --output-dir "$models" --save-demonstrations --save-team-activity
.venv/bin/python -m solbreaker.train_bot_position --game "$game" --trajectories "$models/trajectories.json" --team-activity "$models/team-activity.json" --report "$models/training-report.json" --output-dir "$models" --workers 3
.venv/bin/python -m solbreaker.bot_replay_evaluation --inputs replays.json --report "$models/training-report.json" --game "$game" --position-policy "$models/position-policy.json" --position-report "$models/position-training.json" --loadouts recorded --spawns recorded --partition test --jobs 2 --output "$models/position-seats.json"
```

Select `position-policy.json` under **My server → Bot positioning model** to
try it in a local training room. The `serve`, `multiplayer-check` and
`bot-evaluate` commands accept the same file through `--position-policy`.

To train from the recorder's own path, use the trajectories saved by
`--save-demonstrations`. This experimental model ranks minimap destinations
by how closely they follow the player's movement at four, eight and twelve
seconds. Training uses continuous windows with at least five metres of net
movement at twelve seconds. Stops and loops that finish near their starting
point fall outside that training sample. It uses the same launcher field.

```sh
.venv/bin/python -m solbreaker.train_bot_path --game "$game" --trajectories "$models/trajectories.json" --split-report "$models/training-report.json" --output "$models/path-policy.json"
```

The split report selects the original training games. For a fresh fit on
other maps, replace `--split-report` and its path with `--hold-out-map` and
the map keys to exclude. Maps that share the same geometry stay together.
`--all-games` fits the deployment model on every supplied trajectory.
`--label endpoint` uses the twelve-second destination alone for comparison.
The command prints the model fingerprint and the number of training windows
from each included game.

For a list that mixes Mac `11.22.0_apple` recordings and unsuffixed
`11.22.0` Encounter recordings, extract a separate trajectory file first.
The extractor verifies each recorder and matches the build in the archive
metadata to its stream header. This example fits a deployment model from
the training games listed in `replays.json`.

```sh
.venv/bin/python -m solbreaker.bot_demonstrations --inputs replays.json --include-unsuffixed --output "$models/mixed-trajectories.json"
.venv/bin/python -m solbreaker.train_bot_path --game "$game" --trajectories "$models/mixed-trajectories.json" --all-games --output "$models/mixed-path-policy.json"
```

For a team comparison against harder opposition, add `--room-difficulty hard`
to `bot-evaluate`. Both teams receive the same difficulty in both side assignments.
To compare two local positioning models, pass both paths to the same command.
Each map and seed runs twice, with the models swapping teams. In the JSON
report, `learned` uses `--position-policy` and `baseline` uses
`--opponent-position-policy`. The report records both model fingerprints
and each model's decision counts per match. Additional movement, opening
or target policies apply to the `learned` team.
With `--opponent-position-policy` alone, the `learned` team uses stock positioning.

```sh
.venv/bin/python -m solbreaker bot-evaluate --game "$game" --position-policy "$models/position-policy.json" --opponent-position-policy ./second-fit/position-policy.json --maps rudniki --seeds 61001 --output "$models/position-comparison.json"
```

### Checkpoint Elo

Rate teams of seven in local native Encounter games. The stock Solbreaker bot
anchors the ladder at 100. A win earns one point and a draw earns half a point.
The chess expected score for checkpoint A is `1 / (1 + 10 ** ((R_B - R_A) / 400))`.
A score of 9/10 against stock gives a performance rating of about 482.

Each map and seed produces two Tier X lineups that differ in two slots. Both
teams receive the same lineup, and each lineup plays twice with starts swapped.
Every seat receives top modules, nine compatible devices, three provisions, a
full mixed ammunition rack and three consumables including Adrenaline. The
score report binds every receipt to the actual starting equipment and spawn.
Interrupted series resume in the same directory with the same arguments.

```sh
.venv/bin/python -m solbreaker.bot_elo_series play --game "$game" --candidate navigation-v1 --candidate-position "$models/position-policy.json" --maps rudniki,fort,desert_train --seed 61001 --jobs 3 --output runtime/elo/navigation
.venv/bin/python -m solbreaker.bot_elo_series play --game "$game" --candidate challenger --candidate-position "$models/position-policy.json" --candidate-strategy capture-support --opponent navigation-v1 --opponent-position "$models/position-policy.json" --maps rudniki,fort,desert_train --seed 62001 --jobs 3 --output runtime/elo/challenger
.venv/bin/python -m solbreaker.bot_elo_series rate runtime/elo/navigation/series.json runtime/elo/challenger/series.json --output runtime/elo/ladder.json
```

Give each frozen checkpoint a unique name. To update the baseline, pass the
rated checkpoint's name, positioning weights and strategy as the opponent.
Use `--candidate-opening` and `--opponent-opening` to compare fitted first-patrol
models. Each can run alongside a positioning model and a room strategy.
The offline fit combines connected matchups. It gives equal weight to each
four-game opening and reports conservative 95% limits over independent
openings. An undefeated checkpoint with a perfect score has an open upper
bound. The fit uses timed-out draws exactly as recorded by the arena. Use fresh
opening seeds for confirmation after choosing a checkpoint on development games.

To use a strategy in a local Encounter training room, pass
`--bot-match-strategy capture-support` to `serve` or `multiplayer-check`.
This enables it for the room's AI teammates and opponents. The Elo runner
sets each team independently and records its tournament loadout. In ordinary
strategy-enabled rooms, each bot receives equipment and ammunition compatible
with its own vehicle, gun and available slots. Human players keep their selected
garage loadouts.

`scoreboard-pilot` starts with the positioning policy and uses the public
elimination score and clock to decide when to send teammates to the base.
`objective-pilot` also checks which spawn positions can reach the circle
through the ordinary map planner. Up to two volunteers can use a finer
game route when the planner cannot connect their spawn to the capture area.

In **My server**, choose **Win-seeking** under **Bot strategy** to use
`win-seeking-pilot`. It presses the Encounter circle with up to three assigned
teammates if 90 seconds have elapsed and neither eliminations nor friendly
flag progress have advanced for 45 seconds. An opposing flag counter of 20
or the halfway point on the clock also triggers a push.
They keep approaching during visible contact and hold an
uncontested circle. If the remaining time rules out a flag win, they resume
ordinary engagements. A severely outnumbered team can still deny a possible
enemy capture. The strategy uses the public match clock, scoreboard and flag
counter together with friendly positions.

To measure the tradeoff in matched games, run
`.venv/bin/python -m solbreaker.bot_elo_series compare BASELINE/series.json CHALLENGER/series.json --output changes.json`.
The output counts all nine win/draw/loss transitions and checks the opponent,
map, roster, equipment and starting positions. Elo continues to count a draw
as half a point.

To teach bots a capture route, play a set of local training games and save
the winning vehicles’ minimap paths. Both teams play each of two fully
equipped Tier X lineups from both starts. Each map and side contributes its
fastest completed flag win with a usable route. The trainer follows vehicles
that stayed inside the circle for the final twelve seconds. It preserves an
existing model when no one demonstrates a qualifying capture.

```sh
.venv/bin/python -m solbreaker bot-train-capture-routes --game "$game" --maps rudniki fort desert_train canyon --seed 61001 --position-policy "$models/position-policy.json" --workers 3 --output "$models/capture-routes.json"
.venv/bin/python -m solbreaker.bot_elo_series play --game "$game" --candidate capture-memory --candidate-position "$models/position-policy.json" --candidate-strategy win-seeking-pilot --candidate-capture-route "$models/capture-routes.json" --maps rudniki,fort,desert_train,canyon --seed 62011 --jobs 3 --output runtime/elo/capture-memory
```

In **My server**, choose the exported file under **Bot capture route model**.
The server also accepts `--capture-route-policy`. Up to two bots on each team
can follow a demonstration that starts within ten metres of their own spawn
on the matching map and side. Their steering can replace an ordinary yield
or parking decision. A bot still completes a passing manoeuvre already in
progress, and the normal vehicle physics and collisions apply.
A bot resumes its ordinary orders if it strays more than ten metres from the
path or makes no progress for fourteen seconds. Unmatched starts use their
regular strategy. To measure the benefit, compare with the same positioning
model and strategy on the same evaluation starts, then test a fresh seed.

To measure how closely the model follows recorded driving, run
`.venv/bin/python -m solbreaker.bot_position_agreement --help`. It compares
12-second movement forecasts with continuing at the recorder's previous
velocity and staying still. It reports the average error per battle and
verifies the trajectory, model and split fingerprints against the training report.

To train just the recorder's seat, start with the files from the positioning
run above. Each match equips both teams from its replay and uses recorded
starting pads where the replay identifies every friendly slot. The recorder
uses the hard preset. The other thirteen slots use normal stock bots.

```sh
seat="$models/seat-position"
.venv/bin/python -m solbreaker.train_bot_seat_position --game "$game" --inputs replays.json --report "$models/training-report.json" --reference "$models/position-policy.json" --reference-report "$models/position-training.json" --trajectories "$models/trajectories.json" --team-activity "$models/team-activity.json" --output-dir "$seat" --workers 3
.venv/bin/python -m solbreaker.bot_replay_evaluation --game "$game" --inputs replays.json --report "$models/training-report.json" --position-policy "$seat/seat-position-policy.json" --position-report "$seat/seat-position-report.json" --loadouts recorded --spawns recorded --difficulty hard --partition test --jobs 2 --output "$seat/held-out-replays.json"
.venv/bin/python -m solbreaker.bot_position_agreement --game "$game" --model "$seat/seat-position-policy.json" --position-report "$seat/seat-position-report.json" --prior-position-report "$models/position-training.json" --trajectories "$models/trajectories.json" --report "$models/training-report.json" --output "$seat/recorded-driving.json"
```

Training, model selection and confirmation use different simulator seeds on
the training lineups. To continue an interrupted fit, repeat the trainer
command with `--resume`. It verifies completed phases before reusing them.
The second command evaluates the frozen policy on the
historical test lineups. The third compares its 12-second forecasts with recorded movement
using the original trajectories and the two linked training reports.
Add `--transfer-only` to the trainer command to
test those training rosters on three other Encounter maps with their standard
starts. The generated `seat-position-policy.json` also works in the launcher's
**Bot positioning model** field.

When repeating the recorder-seat evaluation with other `--seed` values, use
`.venv/bin/python -m solbreaker.bot_replay_summary run1.json run2.json --output pooled.json`.
It averages seeds within each held-out game, counts each human game once and
checks that all runs used the same lineups, available replay evidence and models.

To evaluate a frozen model on new human games, put their replay paths in a
second JSON array. Keep the original training manifest in `--inputs`.

```sh
.venv/bin/python -m solbreaker.bot_replay_evaluation --game "$game" --inputs replays.json --independent-inputs new-replays.json --report "$models/training-report.json" --position-policy "$seat/seat-position-policy.json" --position-report "$seat/seat-position-report.json" --loadouts recorded --spawns recorded --difficulty hard --output "$seat/independent.json"
```

The evaluator verifies every original stream against the frozen split. It checks
each game's arena identity in the native recording and rejects another player's
view of a game already present in either manifest. Output uses the
`independent` partition. The repeated-seed summary recognizes it automatically.
If a model was initialized with another dataset, checking that dataset for
overlap requires its own records.

For an independent Encounter recording with no final scorecard, use the
stream comparison. It accepts 11.22.0 packaged replays and 11.22.0_apple
recordings with a complete battle clock, a verified recorder and both
seven-vehicle teams. The output compares twelve-second movement forecasts
with the recorder's route. It also reports corroborated shots, visible HP
losses attributed to the recorder and any verified terminal result.
The final scorecard can include damage outside the recorder's visibility.
For a packaged recording, the reader compares the full vehicle descriptor
from the roster with every creation of that vehicle. It accepts the known
five-byte zero extension and checks the resulting configuration against the
installed modules. Each recorder's starting ammunition has its own check.

```sh
.venv/bin/python -m solbreaker.bot_stream_reference --game "$game" --inputs replays.json --report "$models/training-report.json" --independent-inputs new-replays.json --position-policy "$seat/seat-position-policy.json" --position-report "$seat/seat-position-report.json" --output "$seat/independent-routes.json"
```

To play each of those lineups headlessly, run the native comparison. Each
pair gives the recorder seat hard difficulty and uses normal difficulty for
the other thirteen seats. The model controls the recorder in the second
room. The report includes the actual starting vehicles and ammunition,
damage, shots, team results and route error over the time all compared
vehicles were alive. Verified friendly start pads are required for route error.

```sh
.venv/bin/python -m solbreaker.bot_stream_battles --game "$game" --inputs replays.json --report "$models/training-report.json" --independent-inputs new-replays.json --position-policy "$seat/seat-position-policy.json" --position-report "$seat/seat-position-report.json" --seed 95021 --jobs 2 --output "$seat/independent-battles.json"
```

### Windows x64

1. Download `Solbreaker-<version>-windows-x64.zip` from the release page.
2. Extract it into a writable folder and open **`launch-gui.vbs`**.
3. Click **Set up game**. Select your compatible game folder and a separate
   destination for the Solbreaker client.
4. Choose **On this computer** to prepare a local server, or **On another
   server** to use a server owner's connection profile. Finish setup and click
   **Play**. For a local game, you can click **Prepare maps** first. The
   launcher starts your server and shows which map it is preparing. You can
   click **Play** while that work continues.

The Windows archive contains a private Python runtime, GUI/TUI dependencies,
PyBullet and all five native libraries. No separate Python, Rust or WSL
installation is needed. `launch-tui.cmd` opens the terminal interface.
To add a branded shortcut, open **Settings → Create desktop shortcut**.
A verified copy of the game is enough to prepare and run the Windows client
without Steam installed.

If you need the pinned build, the wizard opens Steam Console and copies the
depot command. Wait for `Depot download complete`, then verify the files in
the wizard. The depot is about 21 GiB, roughly 30 minutes at 100 Mbps before
verification. On Windows, budget around 45 GiB if the depot and the prepared
client share a disk. If the depot is already present, allow about 22 GiB
on the destination disk. The temporary copy becomes the finished client.

If Steam reports an unavailable depot, check your account access and retry
the exact command from the wizard. For recurring network download errors,
see [Steam's download troubleshooting](https://help.steampowered.com/en/faqs/view/21F5-8D5D-0141-7A5E).
A SHA-256 error calls for a fresh verification of the pinned source folder.
Retry preparation in a new destination after verification succeeds.

### Linux x86-64

Install Python 3.11+, its development headers, a C/C++ toolchain and Rust 1.85+.
On Debian/Ubuntu, the system dependencies are:

```sh
sudo apt install python3 python3-venv python3-dev build-essential pkg-config curl
```

Install Rust using [rustup](https://rust-lang.org/tools/install/) if it is not
already available. Extract the source archive, enter its `Solbreaker` folder
and run:

```sh
./launch-gui.sh
```

The launcher installs its Python dependencies and guides you through setup.
For the Linux game client, select your Steam installation and Proton runtime.
Keep the original game folder in place: the separate client links to its assets.

### Updating

On Windows and Linux releases from alpha.2 onward, click **Update** in the launcher sidebar. Close the
game and stop your local server first. The launcher downloads the matching
GitHub release, checks its SHA-256 and restarts after installing it. Your
settings, client and server data are kept.

**From alpha.1, install the current release manually once.** The alpha.1
launcher has no updater. You can skip alpha.2 and every intermediate version.

1. Close the game, server and launcher. Extract the current Windows x64 or
   source archive into a new folder.
2. If the old folder contains `runtime/manager.json`, copy it to the same
   location in the new folder. Create `runtime` if needed.
3. Start the new launcher and check the game, client and server data paths in
   **Settings**. If there was no settings file, select your existing client
   and server data folders there. Keep the old folder while any of these paths
   still point to it. On Linux, if you host a server, run
   `./.venv/bin/python tools/build_native.py` from the new folder after the
   first launcher start.

Use **Update** in the new launcher for later releases.

If installation is interrupted, check `runtime/launcher-update.log`. When the
launcher reports an interrupted replacement, keep the old installation and
extract a verified release into a separate folder. Follow the same settings
migration steps above. [Recovery steps in Russian](docs/INSTALL.ru.md#если-обновление-прервалось).

### Play with a friend

The following wizard steps apply to the Windows and Proton game clients.

1. **Host.** In **My server → Set up LAN / VPN access**, select the network
   adapter and start the server.
2. **Player.** Choose **On another server** in the setup wizard and select
   the host from the discovered servers. An existing prepared client can
   switch servers through the wizard with the game closed.

Discovery uses IPv4 broadcasts on LAN and direct queries to visible peers
when the local Tailscale client is running. If discovery is unavailable, the
host can export `connection.json` with **My server → Share connection**.
For direct internet play, configure HTTPS, a reachable public IPv4, the two
UDP ports and the access list. [Network guide in Russian](docs/SERVER.ru.md#сеть-и-https).

### Server only

The server needs the compatible game resources even when no client is running
on the host. It does not need Steam or a graphical session.

```sh
./setup.sh --game /path/to/owned/game
./start-server.sh --state data --log-file data/server.log
```

On Windows, use `setup.ps1 -Game 'D:\Games\CompatibleBuild'` followed by
`start-server.ps1`. The portable archive supplies the runtime and native libraries.
See the [dedicated server guide in Russian](docs/SERVER.ru.md#комплект-выделенного-сервера)
for the dedicated Windows and Linux packages and selective Steam download.
The initial account is written to `data/private/initial-login.txt`; players can
also register an email, nickname and password inside the game.

Prepared local play works offline. Remote play needs a network path to the
server. Keep the original game folder available on Linux, where the prepared
client links to its resources.

## What is included

- Native ground physics in Rust on macOS, Linux and Windows. See the [verification scope](docs/NATIVE_PHYSICS.md).
- A 60 Hz simulation; bot decisions run at 15 Hz.
- GUI and TUI launchers, with Russian and English in the GUI.
- Local and remote server profiles, account registration and server backups.
- Bot navigation, combat maneuvers, several battle rules and post-battle results.
- Optional detailed diagnostic logging for reproducing bugs.

This is not a complete reproduction of every feature of the original service.
Internal damage-module coverage is incomplete. Bot decisions and terrain
interactions still need broader testing. See [native physics](docs/NATIVE_PHYSICS.md)
for implementation details and the limits of the recorded performance results.

## Report a problem

Open an [issue](https://github.com/unisequence/Solbreaker/issues/new/choose) with
your release version, client/server OS, map, tank and reproduction steps.
A short replay or the relevant log excerpt helps. Reports in English or
Russian are welcome. Remove passwords and tokens before attaching anything;
do not upload server databases, backups or the game files.

For a diagnostic server run:

```sh
./start-server.sh --state data --log-file data/server.log --diagnostic-log
```

Security reports go through [private vulnerability reporting](SECURITY.md).
Development and contribution notes are in [CONTRIBUTING.md](CONTRIBUTING.md).

## License and credits

Solbreaker's own code is licensed under **AGPL-3.0-only**. See [LICENSE](LICENSE).
The source and Windows release archives include the project sources and build
scripts. Third-party components retain their own licenses, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [licenses](licenses/README.md).

This is an independent community project. Game files remain separately obtained
resources. Compatibility research, library references and AI-assisted development
and artwork are documented in [Sources and credits](docs/SOURCES.md).
