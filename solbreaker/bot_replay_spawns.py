"""Match fresh countdown observations to authored, same-team game scene spawns."""
from dataclasses import replace
import math
import struct

from .bot_demonstrations import FRESH_SECONDS, POSITION_STRUCT, VERSION, _Match, _blob, _check, iter_records
from .dava_scene import active_nodes, scene
from .map_catalog import _LOCAL_SPAWN_ADJUSTMENTS


def countdown_positions(meta, data, public, reference):
    """Only poses received during countdown and still active at the period change."""
    return countdown_observations(meta, data, public, reference)[0]


def _spawn_health(body):
    # Pinned 11.22 Vehicle: _Match already validated the indexed prefix and publicInfo.
    # The final five fields 13..17 have widths 2, 2, 8, 1 and 1. Decode the fixed
    # suffix independently of the result value and the intervening variable fields.
    props = body[42:]
    _, offset = _blob(props, 15)
    _, offset = _blob(props, offset)
    tail = props[offset + 5:]
    _check(props[0] == 18 and len(tail) > 19 and tail[0] == 6
           and [tail[i] for i in (-19, -16, -13, -4, -2)] == [13, 14, 15, 16, 17],
           'Unknown 11.22 Vehicle maximum HP layout')
    return struct.unpack_from('<h', props, 9)[0], struct.unpack_from('<h', tail, len(tail)-18)[0]


def countdown_observations(meta, data, public, reference, *, public_max_hp=None, version=VERSION):
    """Resolve countdown poses and, when requested, corroborated full friendly starting HP."""
    match = _Match(meta, version=version)
    observations = {}
    full_health = {}
    friendly = reference['owner_slot'][0]
    for kind, now, body in iter_records(data, version=version):
        match.record(kind, now, body)
        if match.start is not None:
            break
        if kind in (4, 5):
            entity, = struct.unpack_from('<I', body)
            observations.pop(entity, None)
            full_health.pop(entity, None)
            if public_max_hp is not None and kind == 5 and match.teams.get(entity) == friendly and entity in match.active:
                _check(public.get(entity) == (friendly, match.models[entity]), 'Friendly HP vehicle differs from scorecard')
                current, maximum = _spawn_health(body)
                _check(0 < current == maximum == public_max_hp.get(entity), 'Friendly starting HP differs from scorecard')
                full_health[entity] = maximum
        elif public_max_hp is not None and kind == 7:
            entity, index, size = struct.unpack_from('<III', body)
            if entity in full_health and index in (3, 13):
                _check(size == 2 and struct.unpack_from('<h', body, 12)[0] == full_health[entity],
                       'Friendly HP changed before battle')
        elif kind == 10 and match.periods == [1, 2]:
            entity, _, _, x, _, z, *_ = POSITION_STRUCT.unpack(body)
            if entity in match.active:
                observations[entity] = now, x, z
    _check(match.start is not None and match.periods == [1, 2, 3], 'Missing countdown period transition')
    seats = {side: sorted(e for e, (team, _) in public.items() if team == side) for side in (1, 2)}
    side, slot = reference['owner_slot']
    _check(match.owner == seats[side][slot] and match.team == side, 'Countdown recorder seat disagrees')
    result = {1: [], 2: []}
    for side, entities in seats.items():
        for entity in entities:
            sample = None
            if entity in observations and entity in match.active:
                _check((match.teams[entity], match.models[entity]) == public[entity],
                       'Countdown vehicle and scorecard disagree')
                time, x, z = observations[entity]
                age = match.start - time
                if 0 <= age <= FRESH_SECONDS:
                    sample = (age, x, z)
            result[side].append(sample)
    if public_max_hp is None:
        return result, None
    _check(match.owner_confirmed and len(seats[friendly]) == 7 and all(result[friendly])
           and all(e in full_health for e in seats[friendly]), 'Incomplete live countdown evidence for friendly starting HP')
    health = [dict(team=friendly, slot=i, compact=match.models[e], max_hp=full_health[e],
                   last_pose_age_seconds=result[friendly][i][0]) for i, e in enumerate(seats[friendly])]
    return result, health


def scene_pads(spec):
    """Horizontal game axes are authored as scene X and Y. Exclude performance bot starts."""
    pads = {1: [], 2: []}
    ignored = _LOCAL_SPAWN_ADJUSTMENTS.get(spec.key, {})
    xmin, zmin, xmax, zmax = spec.bounds
    for _, comps in active_nodes(scene(spec.scene_path)['#hierarchy'], spec.state_tag):
        props = comps.get('CustomPropertiesComponent', {}).get('cpc.properties.archive', {})
        if props.get('type') != 'spawnpoint':
            continue
        team = props.get('team')
        pos = comps.get('TransformComponent', {}).get('tc.worldTranslation')
        if type(team) is not int or team not in pads or pos is None or len(pos) < 2:
            continue
        x, z = pos[:2]
        if not (xmin <= x <= xmax and zmin <= z <= zmax):
            continue
        if any(side == team and math.dist((x,z), original) <= .25
               for (side, _), (original, _) in ignored.items()):
            continue
        pads[team].append((x, z))
    return pads


def match_spawns(spec, observations):
    """A side changes only if every seat has one unique nearby pad and no shared pad."""
    candidates = scene_pads(spec)
    teams, details = list(spec.team_spawns), {}
    for side, standard in enumerate(spec.team_spawns, 1):
        rows, chosen, margins, errors, distances = observations[side], [], [], [], []
        fresh = sum(sample is not None for sample in rows)
        complete = fresh == len(rows) == 7
        reason = 'standard_incomplete_countdown'
        if complete:
            reason = 'standard_no_unique_scene_pad'
            for slot, (_, x, z) in enumerate(rows):
                ordered = sorted((math.dist((x,z), pad), pad) for pad in candidates[side])
                # A quarter metre tolerates replay quantization. A distinct
                # runner-up must be at least a metre farther from the vehicle.
                if not ordered or ordered[0][0] > .25 or (len(ordered) > 1 and ordered[1][0] - ordered[0][0] < 1.):
                    break
                distance, pad = ordered[0]
                chosen.append(pad)
                errors.append(distance)
                distances.append(math.dist(pad, standard[slot]))
                if len(ordered) > 1:
                    margins.append(ordered[1][0] - distance)
            if len(set(chosen)) == 7:
                teams[side - 1] = tuple(chosen)
                reason = 'verified_countdown_scene_pads'
        row = dict(source=reason, fresh_seats=fresh)
        if reason == 'verified_countdown_scene_pads':
            row.update(standard_displacements_m=[round(d, 3) for d in distances],
                       max_pad_error_m=round(max(errors), 4),
                       min_runner_up_margin_m=round(min(margins), 3) if margins else None)
        details[str(side)] = row
    # The public map and its default facing targets stay independent of the
    # private initial placement, including in minimap policy features.
    return replace(spec, initial_spawn_slots=tuple(teams)), details
