# Sources and credits

## Game compatibility research

The private server's 11.21 battle protocol supports the Steam Windows client `11.21.0.1235_7376187` and the Mac App Store client `11.21.220_7376181`. On Mac, setup checks the bundle version, embedded build string and executable SHA-256. The native `11.22.189_7407163` build supports local sign-in, the garage and replay playback. The server declines live battle entry on that build pending a compatible serializer. [Executable hashes and build profiles](../solbreaker/build_info.py)

The November 2026 compatibility check covered these sources.

- The pinned 11.21 Steam index contains 46,235 files. It has no `entity_defs` directory, `entities.xml`, `Avatar.def` or `Vehicle.def`. [Steam file catalog](../solbreaker/assets/build-11.21.0.1235_7376187-files.json.gz)
- The installed 11.22 Mac bundle contained 46,727 resource files. Searches across 8,529 decoded text, UI and model resources found no entity definitions. The retail DLC index listed 46,461 resource paths. Of its 477 downloadable payloads, 470 were cached locally and the other seven were localized crew voice banks. The file table, names and metadata passed their CRC checks. [DAVA pack format](https://github.com/smile4u/dava.engine/blob/development/Sources/Internal/FileSystem/Private/PackFormatSpec.h)
- Wargaming Game Center served Windows package `11.22.0.6639`. Its CRC-verified index listed 50,755 entries. The only Windows `Data/` paths absent from the Mac bundle were 32 replay streams and their list. Neither index contained an `entity_defs` directory, an Avatar or Vehicle definition, or a protocol schema. [Publisher package manifest](https://wgus-eu.wargaming.net/api/v1/patches_chain?protocol_version=1.11&client_type=full&lang=en&metadata_version=20250723130540&metadata_protocol_version=7.10&chain_id=f4&game_installation=true&game_id=WOTB.WW.PRODUCTION&client_current_version=0) · [BlitzKit's Game Center reader](https://github.com/blitzkit/blitzkit/blob/main/packages/scripts/src/downloadClient/wgc/index.ts)
- Wargaming's Android package `11.22.0.925_7407149` contained 894 `Data/XML` entries. All matched Mac resources in size and CRC32 after accounting for line endings. Its application checksum table listed 3,719 paths also present on Mac. Its external checksum table was empty. The base package contained no entity definitions or live protocol export. [Publisher's Android download](https://eu.wotblitz.com/en/content/blitz-apk-download/)
- Ten stock `11.22.0_apple` Encounter replays contained an Avatar cell snapshot with the owner's vehicle ID and a counted item list. Ten `11.19.0_apple` recordings placed the item count one byte earlier. The 11.22 samples establish the recorded Encounter layout. Implementing the live protocol still requires the build's Avatar and Vehicle definitions, inherited interfaces, ordered property IDs and types, visibility flags, and remote method IDs, argument types and framing. [Blitz replay reader](https://github.com/eigenein/wotbreplay-parser/blob/main/src/models/data/payload.rs) · [BigWorld entity definition reference](https://howarduong.github.io/github.io/doc/html/server_programming_guide/ch02.html)
- The installed game's starter battle button also enters the queue. Wargaming describes the tutorial as five-on-five matches on Mines. Its documented developer API serves game content and player statistics over HTTP. Neither source provides a separate live battle server or an entity definition export. [Tutorial guide](https://wargaming.net/support/en/products/wotb/article/16370/) · [Public API guide](https://developers.wargaming.net/documentation/guide/getting-started/)

A separate comparison used the Mac App Store build `11.21.220_7376181` and 17 distinct Apple Encounter recordings from its release. Every owner Avatar linked to its recorded Vehicle. The serializable base fields ended at the predicted byte in all 17 cases. The recorded cell had ten or eleven four-byte entries where the server represents an empty list, and one scalar differed from the server’s initial value. All 441 Vehicle creation records matched the measured field widths for the initial vehicle information and maximum HP. [Solbreaker battle serializer](../solbreaker/battle.py)

In a subsequent live test, the restored 11.21.220 donor passed Apple's full publisher-signature and resource-seal checks on both architectures. On Apple Silicon the separately signed local client joined a Middleburg Encounter as the Tier X M48 Patton (`usa/M48A1`) with six allied and seven opposing bots. The Wargaming battle HUD showed scores of 1–0 and later 6–3. The local server recorded input from the player-controlled vehicle. [Private Mac app preparation](../solbreaker/macos_client.py) · [Human and bot room setup](../README.md#human-players-and-frozen-combat-bots)

The Titan H-Nd in the Mac 11.22 catalog declares one armor state above half health and a second below it. Wargaming says the second state activates when HP drops to 50%. Solbreaker uses the second state at exactly half health and returns to the first above half. In a two-player server-side Mines match the stock Titan changed state at 750 of 1,500 HP, retained it when healed from 675 to 750, and returned to the original state at 751. [Wargaming's Titan H-Nd description](https://eu.wotblitz.com/en/news/event/auction-2022-week-3/)

## Native Mac replays

The local bot trainer reads the recorder’s movement, visible entity updates
and timestamped game effects from selected native Encounter replays. The
scorecard reader checks the replay identity and extracts aggregate result
counters from the recorded battle-results message. The independent reader
documents the field numbers used for shots, hits, damage and eliminations.
[Battle results schema](https://github.com/eigenein/wotbreplay-parser/blob/main/src/models/battle_results.rs)

The 11.22 Mac App Store bundle contained metadata for 32 publisher recordings. Five identified training rooms with `arenaBonusType=2`, on `amigosville`, `canyon`, `neptune`, `pliego` and `port`. Each directory contained only `meta.json.dvpl`. The 20 complete recordings saved by the Mac client on the test machine all had `arenaBonusType=1`, ten from `11.22.0_apple` and ten from `11.19.0_apple`.

The native client played Wargaming's 7×7 training-room recording on Port Bay. Game Center package `11.22.0.6639` supplies both `data.wotreplay.dvpl` and `meta.json.dvpl` under `Data/replays/port.wotbreplay/`. The two members occupied bytes 3,288,273,471 through 3,289,569,562 inclusive in volume five. Both passed the Game Center and DVPL checksum checks. The decoded metadata matched the Mac copy byte for byte. The private test paired the two decoded members in a standard replay ZIP. The 229-second stream identified build `11.22.0` and contained 51,037 position records across 17 moving entities. Its SHA-256 was `bf6ceeb07b04ae2f2889956edc1798ff7e27cdfbb18b7fc5cf4628f0de10a731`. Live battle admission for this 11.22 build still requires its build-matched protocol. [Publisher package manifest](https://wgus-eu.wargaming.net/api/v1/patches_chain?protocol_version=1.11&client_type=full&lang=en&metadata_version=20250723130540&metadata_protocol_version=7.10&chain_id=f4&game_installation=true&game_id=WOTB.WW.PRODUCTION&client_current_version=0) · [Game Center volume five](https://dl-wotb-gc.wargaming.net/wotb.ww.production/wds_default/patches/11.22.0.6639/wotb_11.22.0.6639_client.wgpkg.005)

The Port stream uses the unsuffixed `11.22.0` version string, while the Encounter samples above use `11.22.0_apple`. Port’s Avatar base snapshot records two training options by name, `allyDamageEnabled=0` and `switchBattleTeams=false`. The 39-byte Avatar cell property block contains the owner’s vehicle ID, which also appears in a separate type-2 Vehicle creation record. Across 14 distinct vehicles, replay record kinds 7 and 8 use nine and six distinct indices respectively. This gives a build-specific example for room options and owner-vehicle linkage. Assigning live property types, visibility and method arguments still requires the entity definitions.

Local resource inspection and client-interface research informed resource codecs, entity and message identifiers, UI adapters, vehicle definitions and client patch locations. The Windows patcher validates relevant instruction windows before patching. The release includes our readers, adapters and an integrity catalog of file names, sizes and hashes. The game executable, textures, maps, sounds and vehicle meshes are obtained separately. Game authorship and applicable terms are recorded in [Blitz and Steam terms](../licenses/BLITZ.md).

The historical TFS ABI and protocol prefixes remain visible in some internal interfaces. Tanks from Scratch and Solbreaker are successive names of this project.

## Libraries and technical references

| Source | Role in Solbreaker |
| --- | --- |
| [Rapier](https://github.com/dimforge/rapier) and [documentation](https://rapier.rs/docs/) | Reference implementation for historical rigid-body fixtures |
| [Bullet / PyBullet](https://github.com/bulletphysics/bullet3) | Geometry queries and Bullet backend |
| [Qt for Python](https://doc.qt.io/qtforpython-6/) | GUI widgets and desktop integration |
| [Textual](https://github.com/Textualize/textual) | Terminal management interface |
| [NumPy](https://numpy.org/doc/) | Numeric arrays and geometry operations |
| [cryptography](https://cryptography.io/en/latest/) | RSA keys and cryptographic primitives |
| [PyYAML](https://pyyaml.org/) and [python-lz4](https://github.com/python-lz4/python-lz4) | YAML resources and LZ4 decoding |
| [Linux IP_PKTINFO documentation](https://man7.org/linux/man-pages/man2/IP_PKTINFO.2const.html) | Datagram address handling, referenced directly in datagram.py |

Exact library versions, authorship metadata and original license texts are collected in [the license inventory](../licenses/manifest.json). These rows identify the components and documented reference used. They do not attribute unverified source-code copying to a particular article or repository.

## Internal-module experiments

Private investigations used Armor Inspector / WOTInspector pages serving Blitz 11.21 viewer data, including data labelled as transferred from Tanks Blitz. The internal_geometry reader preserves explicit source classification, configuration and provenance when loading such external documents. Source URLs, capture timestamps and evidence hashes belong with each imported document. Imported mesh data is excluded from the current source release.

Publication or reuse of viewer content requires a separate assessment of the applicable permissions. [WOTInspector Terms of Service](https://wotinspector.com/en/terms/).

## Artwork and AI assistance

The project icon was generated with OpenAI image_gen using an emblem supplied and selected by the project owner. The prompt, reference description and selected-output hash are recorded in [icon-source.json](../solbreaker/assets/icon-source.json). On 10 November 2026, the project owner confirmed that the supplied logo was also AI-generated. The reference generator was not specified.

The current launcher cover was generated with OpenAI image_gen from a text-only description. It shows the Solbreaker name, dark fractured stone and a narrow lavender light seam. The project owner selected concept 06 on 10 November 2026. No input images were supplied for this generation. The prompt and output SHA-256 are recorded in [launcher-cover-source.json](../solbreaker/assets/launcher-cover-source.json). This replaces the earlier Sheridan screenshot-derived cover.

Development and review used AI coding assistance through Codex and Kimi. The pre-release security review also used Strix with Kimi K3.1 Pro and a separate Terra 6.1 review of two fixes. Those reviews had bounded coverage recorded in private audit evidence. The maintainer reviews and integrates the resulting changes.

## Portable Python

The Windows self-contained package uses CPython 3.12.16 x64 from Astral
python-build-standalone release 20261026. The assembler pins the install-only
archive SHA-256. Original runtime notices were extracted from the matching
PGO full archive, whose SHA-256 is recorded in the license inventory.
The build receipt records every installed wheel and its SHA-256. [Upstream release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261026).
