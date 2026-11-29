"""Anonymous allied movement observed in the owner's original training replay."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import struct

from .bot_demonstrations import FRESH_SECONDS, _Match, _append_pose, iter_records, read_capture
from .bot_reference import replay_vehicles
from .practice_catalog import CLASSES, catalog
from .replay_inspector import POSITION_STRUCT, ReplayError

OPENING_SECONDS = 45.


def _opening(meta, data, roster, classes, *, full_match=False):
    match = _Match(meta)
    observed = {}
    tracks = {}
    restart = set()
    tracers, flashes, ends = {}, defaultdict(list), {}
    for kind, now, body in iter_records(data):
        if not full_match and match.start is not None and now > match.start + OPENING_SECONDS:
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
        if full_match and kind == 8 and match.in_battle and match.owner in match.active:
            entity, index, size = struct.unpack_from('<III', body)
            if entity in tracks and entity in match.active and index == 0 and size == 1:
                flashes[entity].append(now)
            elif entity == match.avatar and index == 29 and size == 37:
                actor, shot = struct.unpack_from('<II', body, 12)
                # Retain other shooters here only to detect ambiguous shot IDs.
                # They never supply a track or a feature.
                seen = (actor, now)
                if shot not in tracers:
                    tracers[shot] = seen
                elif tracers[shot] != seen:
                    tracers[shot] = None
            elif entity == match.avatar and index == 20 and size == 16:
                shot, = struct.unpack_from('<I', body, 12)
                ends.setdefault(shot, now)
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
    if full_match:
        match.validate_complete()
        # A multi-projectile burst may emit several tracers for one visible
        # firing effect. Count the earliest confirmed tracer for that effect.
        by_effect = defaultdict(dict)
        for shot, source in tracers.items():
            if source is None:
                continue
            actor, t = source
            if actor not in tracks or ends.get(shot, -1) < t:
                continue
            if not any(seg[0][0] <= t <= seg[-1][0] for seg in tracks[actor]['segments']):
                continue
            effect = min(flashes[actor], key=lambda at: abs(t - at), default=None)
            if effect is not None and abs(t - effect) <= .2:
                by_effect[actor][effect] = min(t, by_effect[actor].get(effect, t))
        for actor, track in tracks.items():
            track['shots'] = sorted(by_effect[actor].values())
    result = [track for track in tracks.values() if track['segments']]
    return sorted(result, key=lambda track: (*track['start'], track['vehicle_class']))


def extract_ally_openings(paths, training_groups, game, *, full_match=False):
    """Read friendly movement from the original recorder's live observation.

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
        allies = _opening(meta, data, replay_vehicles(path), classes, full_match=full_match)
        if not allies:
            raise ReplayError('No verified living allied opening trajectories in a training group')
        matches[group] = {'id': group, 'allies': allies}
    if matches.keys() != wanted:
        raise ValueError('Missing requested training group')
    return {'schema': 1, **({'scope': 'recorded-live-allies'} if full_match else {'opening_seconds': OPENING_SECONDS}),
            'matches': [matches[g] for g in sorted(matches)]}
