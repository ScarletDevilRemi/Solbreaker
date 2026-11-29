"""Read a recorder's anonymous scorecard for comparison with simulated matches."""
import json
from pathlib import Path
import struct
import zipfile

from .bot_demonstrations import PACKAGED_VERSION, VERSION
from .replay_inspector import ReplayError, _member


# Native BattleResultsClient finishReason (field 4). The wire code for a
# departure cannot distinguish a player leaving from a disconnect.
_FINISH_REASONS = {1: 'elimination', 2: 'capture', 3: 'timeout', 5: 'departure',
                   6: 'supremacy', 7: 'supremacy_timeout'}


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            break
        byte = data[offset]
        offset += 1
        if shift == 63 and byte > 1:
            break
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError('Invalid replay result integer')


def _fields(data):
    offset = 0
    while offset < len(data):
        tag, offset = _varint(data, offset)
        field, wire = tag >> 3, tag & 7
        if not 0 < field < 2**29:
            raise ValueError('Invalid replay result field number')
        if wire == 0:
            value, offset = _varint(data, offset)
        else:
            if wire == 2:
                size, offset = _varint(data, offset)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError('Unsupported replay result wire type')
            if size > len(data) - offset:
                raise ValueError('Truncated replay result field')
            value = data[offset:offset + size]
            offset += size
        yield field, value


def _result_payload(data, arena_id):
    # The accepted 11.22 envelope is an inert protocol-2 (arena ID, bytes)
    # tuple. Read the specific literal form directly without a pickle VM.
    if len(data) < 14 or data[:3] != b'\x80\x02\x8a':
        raise ValueError('Unrecognized battle result envelope')
    width = data[3]
    index = 4 + width
    if not 1 <= width <= 9 or index + 5 > len(data) or data[index] != ord('T'):
        raise ValueError('Invalid battle result tuple')
    if int.from_bytes(data[4:index], 'little', signed=True) != arena_id:
        raise ValueError('Battle result belongs to a different replay')
    size, = struct.unpack_from('<I', data, index+1)
    start = index+5
    if data[start+size:] != b'\x86q\x01.':
        raise ValueError('Invalid battle result tuple ending')
    return memoryview(data)[start:start+size]


def _decode_result(path, public_max_hp=None, *, version=VERSION):
    with zipfile.ZipFile(path) as archive:
        for name in ('meta.json', 'battle_results.dat'):
            if archive.namelist().count(name) != 1:
                raise ValueError('Expected one metadata and one results member')
        meta = json.loads(archive.read(_member(archive, 'meta.json', 65536)))
        if version not in (VERSION, PACKAGED_VERSION) or meta['version'] != version:
            raise ValueError('Unsupported or mismatched replay scorecard version')
        raw = archive.read(_member(archive, 'battle_results.dat', 4 << 20))
    header = {}
    vehicles = []
    public_damage = {}
    for key, value in _fields(_result_payload(raw, int(meta['arenaUniqueId']))):
        if key == 301:
            row = dict(_fields(value))
            participant = {}
            for k, v in _fields(row[2]):
                if k in (8, 101, 102, 103):
                    participant[k] = v
                elif public_max_hp is not None and k == 125:
                    # A missing or ambiguous value cannot corroborate a friendly spawn.
                    # Other teams' values are unused by the recorded-friendly mode.
                    valid = row[1] not in public_max_hp and type(v) is int and 0 < v <= 32767
                    public_max_hp[row[1]] = v if valid else None
            vehicles.append((row[1], participant[101], participant[102], participant[103]))
            amount = participant.get(8, 0)
            if type(amount) is not int:
                raise ValueError('Invalid participant damage counter')
            public_damage[row[1]] = amount
        elif key in (1, 3, 4, 8):
            header[key] = value
    if not isinstance(header[1], int) or header[1] & 65535 != meta['mapId']:
        raise ValueError('Map differs between replay and results')
    # The project's native result writer uses the same public counter tags.
    owner = {k: v for k, v in _fields(header[8]) if isinstance(v, int)}
    if owner.get(101) != int(meta['dbid']) or owner.get(102) not in (1, 2):
        raise ValueError('Result recorder identity differs from replay metadata')
    if any(account == owner[101] and team != owner[102] for _, account, team, _ in vehicles):
        raise ValueError('Recorder team differs between roster and personal result')
    winner = header.get(3, 0)
    if winner not in (0, 1, 2):
        raise ValueError('Invalid winning team')
    reason = header.get(4)
    if reason is not None and type(reason) is not int:
        raise ValueError('Invalid replay finish reason')
    hp = owner.get(1, 0) & 0xffffffff
    stats = dict(won=winner == owner[102], draw=winner == 0, survived=0 < hp < 2**31,
                 shots=owner.get(4, 0), hits=owner.get(5, 0), penetrations=owner.get(7, 0),
                 damage=owner.get(8, 0), kills=owner.get(18, 0))
    return meta, stats, vehicles, public_damage, _FINISH_REASONS.get(reason, 'unknown')


def _read_result(path, public_max_hp=None, *, version=VERSION):
    try:
        return _decode_result(path, public_max_hp, version=version)
    except (KeyError, TypeError, zipfile.BadZipFile, ReplayError) as exc:
        raise ValueError('Incomplete or malformed native battle results') from exc


def read_scorecard(path, *, version=VERSION):
    """Return anonymous match counters for the requested exact replay version."""
    return _read_result(path, version=version)[1]


def damage_context(damage, scores):
    """Compare one seat to the six players on its team; ties share a rank."""
    total = sum(scores)
    return dict(team_damage=total, damage_rank=1 + sum(v > damage for v in scores),
                team_damage_share=damage / total if total else None)


def _validated_roster(path, *, public_max_hp=None, version=VERSION, participant_scores=False):
    if participant_scores and public_max_hp is None:
        public_max_hp = {}
    meta, stats, vehicles, public_damage, finish_reason = _read_result(path, public_max_hp, version=version)
    teams = {1: [], 2: []}
    owner = None
    owner_entity = None
    public = {}
    for entity, account, team, tank in vehicles:
        if (type(entity) is not int or not 0 < entity <= 0xffffffff or type(team) is not int or team not in teams
                or type(tank) is not int or not 0 < tank <= 0xffff or type(account) is not int):
            raise ValueError('Invalid replay roster')
        if entity in public:
            raise ValueError('Duplicate replay participant')
        public[entity] = (team, tank)
    for entity, account, team, tank in sorted(vehicles):
        if account == int(meta['dbid']):
            if owner is not None or tank != meta['vehicleCompDescriptor']:
                raise ValueError('Ambiguous recorder in replay roster')
            owner = [team, len(teams[team])]
            owner_entity = entity
            if public_damage[entity] != stats['damage']:
                raise ValueError('Recorder damage differs between personal and public scorecards')
        teams[team].append(tank)
    if owner is None or len(teams[1]) != 7 or len(teams[2]) != 7:
        raise ValueError('Expected a 7v7 roster containing the recorder')
    scores = [public_damage[e] for e, _, team, _ in vehicles if team == owner[0]]
    reference = dict(map=meta['mapName'], teams=teams, owner_slot=owner, owner_stats=stats, finish_reason=finish_reason,
                     owner_context=damage_context(stats['damage'], scores))
    if participant_scores:
        reference['participant_scores'] = dict(
            owner_hp=public_max_hp.get(owner_entity),
            others=[(public_damage[entity], public_max_hp.get(entity)) for entity in public if entity != owner_entity])
    return public, reference


def archived_damage_ranks(damage, maximum_hp, other_seats):
    """Midrank against the other recorded seats, with an optional vehicle-HP adjustment."""
    if len(other_seats) != 13:
        raise ValueError('Expected thirteen other recorded seats')

    def compare(values):
        # Each value is the signed difference from a peer. A tie contributes half.
        return sum((difference > 0) + 0.5 * (difference == 0) for difference in values) / len(other_seats)

    damage_rank = compare(damage - peer_damage for peer_damage, _ in other_seats)
    hp_rank = None
    if maximum_hp and all(peer_hp for _, peer_hp in other_seats):
        hp_rank = compare(damage * peer_hp - peer_damage * maximum_hp for peer_damage, peer_hp in other_seats)
    return dict(damage_percentile=damage_rank, damage_per_hp_percentile=hp_rank)


def replay_vehicles(path):
    """Game entity to (team, vehicle compact ID) from a validated 7v7 scorecard."""
    return _validated_roster(path)[0]


def reference_roster(path, *, version=VERSION, participant_scores=False):
    """Return the matched team lineups and recorder scorecard for one exact build."""
    return _validated_roster(path, version=version, participant_scores=participant_scores)[1]


def summarize(paths):
    """Aggregate complete match outcomes without treating every frame as independent."""
    rows = [read_scorecard(Path(p)) for p in paths]
    if not rows:
        raise ValueError('At least one replay is required')
    return {'matches': len(rows),
            **{key: sum(row[key] for row in rows) for key in rows[0]}}
