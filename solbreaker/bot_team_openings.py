"""Anonymous allied opening movement, grouped by the owner's original training replay."""
from hashlib import sha256
from pathlib import Path
import re
import struct

from .bot_demonstrations import FRESH_SECONDS, _Match, _append_pose, iter_records, read_capture
from .bot_reference import replay_vehicles
from .practice_catalog import CLASSES, catalog
from .replay_inspector import POSITION_STRUCT, ReplayError

OPENING_SECONDS = 45.


def _opening(meta, data, roster, classes):
    match = _Match(meta)
    observed = {}
    tracks = {}
    restart = set()
    for kind, now, body in iter_records(data):
        if match.start is not None and now > match.start + OPENING_SECONDS:
            break
        was_started = match.start is not None
        match.record(kind, now, body)
        if kind in (4, 5):
            entity, = struct.unpack_from('<I', body)
            observed.pop(entity, None)
            restart.add(entity)
            if kind == 5 and entity in match.teams:
                if roster.get(entity) != (match.teams[entity], match.models[entity]):
                    raise ReplayError('Vehicle create and scorecard team or model disagree')
        if not was_started and match.start is not None:
            if not match.owner_confirmed:
                raise ReplayError('Missing independent owner confirmation before the battle')
            # The spectator is the original recording client. A teammate's
            # current position is observable here, but their camera is unknown.
            for entity, (seen, x, z) in observed.items():
                if entity == match.owner or entity not in match.active or now - seen > FRESH_SECONDS:
                    continue
                public_class = classes.get(match.models[entity])
                if public_class not in CLASSES:
                    raise ReplayError('Unknown installed class for a recorded ally')
                tracks[entity] = dict(team=match.team, map=match.map, vehicle_class=public_class, start=[x, z],
                                      segments=[], context=[], evidence=dict(period_start=now, start_observed_at=seen))
        if kind != 10:
            continue
        entity, _, _, x, _, z, *_ = POSITION_STRUCT.unpack(body)
        if entity not in match.active or match.teams[entity] != match.team:
            continue
        if entity in tracks and match.in_battle and match.owner in match.active:
            # Only messages which arrived before this observed movement sample
            # can contribute peers. The owner is an eligible peer of other tanks.
            nearby = {e: prior for e, prior in observed.items() if e != entity and e in match.active}
            track = tracks[entity]
            if _append_pose(track['segments'], track['context'], nearby, now, x, z, entity in restart):
                restart.discard(entity)
        observed[entity] = (now, x, z)
    # Neither game entity IDs nor nominal/guessed spawn slots leave this reader.
    result = [track for track in tracks.values() if track['segments']]
    return sorted(result, key=lambda track: (*track['start'], track['vehicle_class']))


def extract_ally_openings(paths, training_groups, game):
    """Read friendly opening samples from the specified complete training groups only.

    Preserve the outer match ID when splitting or assigning sample weights. Each
    context row is reconstructed from the original observer's friendly stream.
    """
    wanted = set(training_groups)
    if not wanted or any(not isinstance(s, str) or not re.fullmatch('[a-f0-9]{64}', s) for s in wanted):
        raise ValueError('Expected complete, anonymous training group IDs')
    classes = {cd: entry.vehicle_class for cd, entry in catalog(Path(game)).items() if entry.installed}
    matches = {}
    arenas = set()
    for path in paths:
        meta, data = read_capture(path)
        group = sha256(data).hexdigest()
        if group not in wanted:
            continue
        try:
            arena = int(meta['arenaUniqueId'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ReplayError('Missing numeric arena identity') from exc
        if group in matches or arena in arenas:
            raise ValueError('Duplicate training match')
        arenas.add(arena)
        allies = _opening(meta, data, replay_vehicles(path), classes)
        if not allies:
            raise ReplayError('No verified living allied opening trajectories in a training group')
        matches[group] = {'id': group, 'allies': allies}
    if matches.keys() != wanted:
        raise ValueError('Missing requested training group')
    return {'schema': 1, 'opening_seconds': OPENING_SECONDS, 'matches': [matches[g] for g in sorted(matches)]}
