"""Bind displayed Blitz viewport pixels to one living seat and one decision.

A room-rendered frame uses the room ID, vehicle ID and simulator step. A live
owner-window shadow sample uses its room ID, vehicle ID and host-monotonic
presentation time in nanoseconds. Replay samples use a recording ID and playback
timestamp in milliseconds. These clocks cannot be substituted for one another.
"""
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SeatFrame:
    source: str
    session: int | str
    step: int
    entity_id: int
    viewport: Image.Image
    sniper: bool | None
    ring_center_px: tuple[int, int] | None = None


@dataclass(frozen=True)
class TankPixels:
    rows: tuple[int, ...]
    wide: np.ndarray
    scope_rows: tuple[int, ...]
    scope: np.ndarray | None


def replay_frame(manifest, recording_id, time_ms, *, entity_id, ring_center_px=None):
    """Read one exact recorder-view sample from a checksum-verified game capture.

    entity_id is the caller's routing ID for this offline recorder. It supplies
    no live room binding. A measured HUD ring center is optional.
    """
    from .neural_player_view import FORMAT, _bytes, original_rgb

    path = Path(manifest)
    doc = json.loads(_bytes(path, 4 << 20))
    if doc.get('format') != FORMAT:
        raise ValueError('Expected a player-view capture manifest')
    rows = [row for segment in doc['segments'] if segment['source'] == 'replay-playback'
            and segment['recording_id'] == recording_id
            for row in segment['frames'] if row['time_ms'] == time_ms]
    if len(rows) != 1 or 'input' in rows[0]:
        raise ValueError('Expected exactly one recorder-view frame without physical control labels')
    row = rows[0]
    return SeatFrame('replay-playback', recording_id, time_ms, entity_id,
                     original_rgb(path.parent, row), row.get('hud', {}).get('sniper_view'), ring_center_px)


def with_seat_frames(obs, frames, *, source, session, step):
    """Attach exact-time frames. The scope crop requires a measured on-screen ring center."""
    if source in ('live-player', 'owner-window'):
        valid_session = type(session) is int and session > 0
    elif source == 'replay-playback':
        valid_session = isinstance(session, str) and len(session) == 64 and all(c in '0123456789abcdef' for c in session)
    else:
        valid_session = False
    if not valid_session or type(step) is not int or step < 0:
        raise ValueError('Expected a bound game session and a nonnegative decision step')
    if obs.pixels is not None or obs.hud[:, 24:28].any():
        raise ValueError('Frame acquisition requires an observation without prior pixels')
    rows, wide, detail_rows, detail = [], [], [], []
    hud = obs.hud.copy()
    index = {int(eid): i for i, eid in enumerate(obs.entity_ids)}
    for frame in frames:
        if (frame.source, frame.session, frame.step) != (source, session, step):
            raise ValueError('Game frame came from another source, session or decision step')
        row = index.get(frame.entity_id)
        if row is None or row in rows or not obs.alive[row]:
            raise ValueError('Expected one game frame per living observed seat')
        image = frame.viewport
        if image.mode != 'RGB' or min(image.size) < 32 or image.width * image.height > 16_777_216:
            raise ValueError('Expected a bounded RGB game viewport')
        if frame.sniper is not None and type(frame.sniper) is not bool:
            raise ValueError('Expected an observed sniper HUD state or unknown')
        wide.append(np.asarray(image.resize((192, 108), Image.Resampling.BILINEAR)))
        rows.append(row)
        hud[row, 24] = 1
        if frame.ring_center_px is None:
            continue
        x, y = frame.ring_center_px
        if (frame.sniper is not True or any(type(v) is not int for v in (x, y))
                or not 0 <= x < image.width or not 0 <= y < image.height):
            raise ValueError('Scope crop requires an observed sniper ring inside the viewport')
        side = min(144, image.width, image.height)
        left, top = x - side // 2, y - side // 2
        if left < 0 or top < 0 or left + side > image.width or top + side > image.height:
            continue  # Offscreen pixels cannot supply a complete centered crop.
        crop = image.crop((left, top, left + side, top + side))
        detail.append(np.asarray(crop.resize((72, 72), Image.Resampling.BILINEAR)))
        detail_rows.append(row)
        hud[row, 25] = 1
    if not rows:
        return obs
    pixels = TankPixels(tuple(rows), np.stack(wide), tuple(detail_rows), np.stack(detail) if detail else None)
    return replace(obs, hud=hud, pixels=pixels)


def encode_pixels(policy, pixels, seats):
    """Encode only acquired seats/crops using the same shared actor as native control."""
    import torch

    def rgb(data):
        return torch.as_tensor(data, device=policy.device).permute(0, 3, 1, 2).float().div_(255.)

    wide = torch.zeros((seats, 32), device=policy.device)
    wide[list(pixels.rows)] = policy.actor.global_view(policy.actor.wide(rgb(pixels.wide)))
    detail = None
    if pixels.scope is not None:
        detail = torch.zeros((seats, 48), device=policy.device)
        detail[list(pixels.scope_rows), :24] = policy.actor.detail(rgb(pixels.scope))
    return wide, detail
