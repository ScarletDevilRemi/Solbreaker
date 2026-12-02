"""Package seven verified simulator perspectives into an offline browser replay."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from .connection import atomic_write


def build_viewer(recording, *, game=None):
    from .neural_blitz_replay_terrain import terrain_layer

    root = Path(recording)
    manifest = json.loads((root / "manifest.json").read_bytes())
    encoded = []
    for slot in range(7):
        name = f"seat-{slot}.json.gz"
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Recording checksum mismatch for {name}")
        seat = json.loads(gzip.decompress(raw))
        if seat["slot"] != slot or not seat["frames"]:
            raise ValueError(f"Invalid perspective in {name}")
        encoded.append(base64.b64encode(raw).decode("ascii"))
    terrain = terrain_layer(game, manifest["map"], image_pixels=1536) if game else None
    # The map's measured world bounds can differ from the raster bounds.
    # Send both independently so the image and recorded positions align.
    if terrain:
        terrain = {k: terrain[k] for k in ("image", "bounds", "heights")}
    data = json.dumps(dict(manifest=manifest, seats=encoded, terrain=terrain),
                      separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    assets = Path(__file__).with_name("assets")
    html = (assets / "combat-room-replay.html").read_text(encoding="utf-8")
    html = html.replace("__EMBED_CHASE_JS__", (assets / "combat-room-chase.js").read_text(encoding="utf-8"))
    marker = "__EMBED_REPLAY_JSON__"
    if html.count(marker) != 1:
        raise ValueError("Replay viewer template requires one data slot")
    output = root / "index.html"
    atomic_write(output, html.replace(marker, data).encode("utf-8"))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--game", type=Path, help="Installed Blitz game for a local terrain layer")
    args = parser.parse_args(argv)
    print(build_viewer(args.recording, game=args.game))


if __name__ == "__main__":
    main()
