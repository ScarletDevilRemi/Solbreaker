"""Read exported Blitz player-view RGB frames and synchronized, optional input labels.

An example manifest (the digest must be the SHA-256 of the original image file):

    {"format": "solbreaker-player-view-v1", "segments": [{
      "source": "live-player", "recording_id": "<SHA-256 of the source recording>",
      "frames": [{"time_ms": 120, "image": "frames/001.png", "sha256": "...",
                  "hud": {"sniper_view": true, "opponents": {"1": [0.4, 0.3]}},
                  "input": {"time_ms": 120, "drive": 2, "turn": 1}}]
    }]}

Each segment covers one uninterrupted view of one seat. Start another at a cut,
camera or seat handoff, clock discontinuity, or recording gap. Give all segments
from the same original recording its same recording_id (the SHA-256 of the source
recording or the replay event stream). Split training and evaluation by that ID.
Source can be live-player, replay-playback, or synthetic. Use the displayed frame's presentation
timestamp in milliseconds. Export a clip as PNG/JPEG frames on that clock.

HUD annotations describe what was visible in those pixels. Markers use stable
anonymous slots 1–7 within the segment. Coordinates use the full image with
(0,0) at the top left and (1,1) at the bottom right. An explicit empty marker
list (an empty JSON object) means the HUD was checked and showed none.
Input labels come from synchronized player controls: drive/turn are 0/1/2 for
reverse/neutral/forward and left/neutral/right; fire is 0/1; aim_xy is the
recorded game cursor; target is a selected visible slot or 0 for explicit
deselection. A reticle graphic, shell release, or impact alone does not label
a physical input. Replay playback supports HUD annotations only. Unknown values
have a false validity mask; no labels propagate from one frame to another.
"""
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np


FORMAT = 'solbreaker-player-view-v1'
SOURCES = ('live-player', 'replay-playback', 'synthetic')
_MAX_FRAMES = 2048
_VIEW_SIZE = (160, 90)


def _bytes(path, limit):
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'{path.name} exceeds the player-view size limit')
    return data


def _fields(obj, allowed, required=()):
    if not isinstance(obj, dict) or obj.keys() - set(allowed) or set(required) - obj.keys():
        raise ValueError('Unexpected or missing player-view fields')


def _xy(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in value)):
        raise ValueError('Expected normalized screen coordinates')
    return value


def original_rgb(root, row):
    """Decode a checksum-verified exported frame at its original size as an owned PIL RGB image."""
    from PIL import Image

    root = Path(root).resolve(strict=True)
    name = row['image']
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('Use a relative exported frame path')
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Frame must be a file within the manifest directory')
    data = _bytes(path, 32 << 20)
    if hashlib.sha256(data).hexdigest() != row['sha256']:
        raise ValueError('Exported frame checksum mismatch')
    with Image.open(io.BytesIO(data), formats=('PNG', 'JPEG')) as image:
        if (image.width * image.height > 16_777_216 or getattr(image, 'n_frames', 1) != 1
                or image.getexif().get(274, 1) != 1):
            raise ValueError('Expected a single upright, bounded frame')
        if image.mode not in ('RGB', 'RGBA') or 'transparency' in image.info:
            raise ValueError('Expected an opaque RGB player-view export')
        if image.mode == 'RGBA' and image.getchannel('A').getextrema() != (255, 255):
            raise ValueError('Transparent pixels do not describe a displayed frame')
        return image.convert('RGB')


def _rgb(root, row, include_fovea):
    from PIL import Image

    with original_rgb(root, row) as image:
        original_size = image.size
        fovea = None
        if include_fovea:
            side = min(144, image.width, image.height)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            crop = image.crop((left, top, left + side, top + side))
            fovea = np.asarray(crop.resize((72, 72), Image.Resampling.BILINEAR), dtype=np.uint8)
        image.thumbnail(_VIEW_SIZE, Image.Resampling.BILINEAR)
        return original_size, np.asarray(image, dtype=np.uint8), fovea


def _annotations(row, out, i, source):
    hud = row.get('hud', {})
    _fields(hud, ('sniper_view', 'opponents'))
    if 'sniper_view' in hud:
        if type(hud['sniper_view']) is not bool:
            raise ValueError('sniper_view must be an observed boolean')
        out['sniper_valid'][i] = True
        out['sniper_view'][i] = hud['sniper_view']
    if 'opponents' in hud:
        markers = hud['opponents']
        if not isinstance(markers, dict) or any(not re.fullmatch('[1-7]', k) for k in markers):
            raise ValueError('Expected observed HUD slots 1 through 7')
        out['opponents_valid'][i] = True
        for key, point in markers.items():
            slot = int(key) - 1
            out['opponent_xy'][i, slot] = _xy(point)
            out['opponent_visible'][i, slot] = True
    if 'input' not in row:
        return
    if source == 'replay-playback':
        raise ValueError('Replay playback does not supply original human input labels')
    labels = row['input']
    _fields(labels, ('time_ms', 'aim_xy', 'target', 'drive', 'turn', 'fire'), ('time_ms',))
    if type(labels['time_ms']) is not int or labels['time_ms'] != row['time_ms']:
        raise ValueError('Input labels must match the displayed frame timestamp')
    if 'aim_xy' in labels:
        out['aim_xy'][i] = _xy(labels['aim_xy'])
        out['aim_valid'][i] = True
    for key, maximum in (('target', 7), ('drive', 2), ('turn', 2), ('fire', 1)):
        if key not in labels:
            continue
        value = labels[key]
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError(f'Invalid {key} input label')
        if key == 'target' and value and not out['opponent_visible'][i, value-1]:
            raise ValueError('Selected slot needs a visible HUD marker in the same frame')
        out[key][i] = value
        out[key + '_valid'][i] = True


def iter_segments(manifest_path, *, include_fovea=True):
    """Yield RGB arrays (THWC) and separately masked labels. IDs and digests are metadata.

    The full frame fits within 160×90 with its aspect ratio preserved. The optional
    fovea_rgb uses a centered square from the original at side=min(144, width, height),
    with the top and left boundaries rounded down. Both use Pillow bilinear resizing;
    the center crop is 72×72. Screen coordinates always refer to the full image.
    """
    path = Path(manifest_path).resolve(strict=True)
    doc = json.loads(_bytes(path, 4 << 20))
    _fields(doc, ('format', 'segments'), ('format', 'segments'))
    if doc['format'] != FORMAT or not isinstance(doc['segments'], list) or not doc['segments']:
        raise ValueError('Expected a nonempty player-view v1 manifest')
    for segment in doc['segments']:
        required = ('source', 'frames', 'recording_id')
        _fields(segment, required, required)
        recording_id = segment['recording_id']
        if not isinstance(recording_id, str) or not re.fullmatch('[0-9a-f]{64}', recording_id):
            raise ValueError('Expected the SHA-256 of the original source recording')
        source, frames = segment['source'], segment['frames']
        if (source not in SOURCES or not isinstance(frames, list) or not 1 <= len(frames) <= _MAX_FRAMES):
            raise ValueError('Invalid player-view source or segment length')
        n = len(frames)
        out = dict(source=source, recording_id=recording_id, time_ms=np.empty(n, np.int64),
                   opponent_xy=np.zeros((n, 7, 2), np.float32),
                   opponent_visible=np.zeros((n, 7), bool), aim_xy=np.zeros((n, 2), np.float32))
        if include_fovea:
            out['fovea_rgb'] = np.empty((n, 72, 72, 3), dtype=np.uint8)
        for key in ('sniper_view', 'sniper_valid', 'opponents_valid', 'aim_valid',
                    'drive_valid', 'turn_valid', 'target_valid', 'fire_valid'):
            out[key] = np.zeros(n, bool)
        for key in ('drive', 'turn', 'target', 'fire'):
            out[key] = np.full(n, int(key in ('drive', 'turn')), np.int64)
        for i, row in enumerate(frames):
            _fields(row, ('time_ms', 'image', 'sha256', 'hud', 'input'), ('time_ms', 'image', 'sha256'))
            stamp = row['time_ms']
            if (type(stamp) is not int or not 0 <= stamp < 2**63
                    or (i and stamp <= out['time_ms'][i-1])):
                raise ValueError('Frame timestamps must increase within a segment')
            out['time_ms'][i] = stamp
            _annotations(row, out, i, source)
            size, rgb, fovea = _rgb(path.parent, row, include_fovea)
            if i == 0:
                first_size = size
                out['rgb'] = np.empty((n, *rgb.shape), dtype=np.uint8)
            elif size != first_size:
                raise ValueError('Frame dimensions changed within one continuous view')
            out['rgb'][i] = rgb
            if include_fovea:
                out['fovea_rgb'][i] = fovea
        out['frame_sha256'] = tuple(row['sha256'] for row in frames)
        yield out
