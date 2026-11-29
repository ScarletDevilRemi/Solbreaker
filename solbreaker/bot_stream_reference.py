"""Measure observed game movement and score events when a recording has no result file."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import zipfile

from .bot_demonstrations import PACKAGED_VERSION, _Match, _blob, _check, _vehicle_info, iter_records, read_capture
from .bot_reference import _fields
from .bot_replay_loadouts import recorded_equipment
from .bot_replay_spawns import countdown_observations


def _announced_roster(update, *, descriptors=None):
    packet, end = _blob(update, 1)
    wrapper = list(_fields(packet))
    _check(end == len(update) and len(wrapper) == 1 and wrapper[0][0] == 1, 'Unknown roster update')
    roster = {}
    accounts = {}
    identified_accounts = set()
    for key, body in _fields(wrapper[0][1]):
        if key != 1:
            continue
        fields = {}
        for field, value in _fields(body):
            if field in (1, 2, 4, 7):
                _check(field not in fields, 'Duplicate vehicle identity field')
                fields[field] = value
        entity, descriptor, team, account = (fields.get(k) for k in (1, 2, 4, 7))
        _check(type(entity) is int and 0 < entity <= 0xffffffff and entity not in roster and team in (1, 2)
               and isinstance(descriptor, (memoryview, bytes)) and len(descriptor) >= 2,
               'Ambiguous vehicle in initial roster')
        _check(type(account) is int and account >= 0 and account not in identified_accounts,
               'Missing or duplicate account in initial roster')
        if account:
            identified_accounts.add(account)
        roster[entity] = (team, int.from_bytes(descriptor[:2], 'little'))
        accounts[entity] = account
        if descriptors is not None:
            raw = bytes(descriptor)
            if descriptors.setdefault(entity, raw) != raw:
                descriptors[entity] = None  # Multiple announcements disagree about this seat's equipment.
    _check(Counter(team for team, _ in roster.values()) == {1: 7, 2: 7}, 'Incomplete initial 7v7 roster')
    return roster, accounts


def _packaged_descriptors(equipment, seats, announced):
    """Keep the module bytes corroborated by the roster and every Vehicle creation.

    The 11.22.0 packaged recordings also use a 15-byte vehicle descriptor
    followed by five zero bytes. The normal installed-game resolver still
    validates the module combination, collision geometry and starting rack.
    """
    evidence = {}
    for team, entities in seats.items():
        line = equipment['teams'][team]
        evidence[team] = []
        for slot, entity in enumerate(entities):
            raw = line[slot]
            if raw is None:
                confidence = 'missing_or_conflicting_vehicle_creation'
            elif announced.get(entity) != raw:
                line[slot] = None
                confidence = 'conflicting_roster_descriptor'
            elif len(raw) == 20 and raw[14:] == bytes(6):
                line[slot] = raw[:15]
                confidence = 'corroborated_packaged_20_zero_extension'
            elif len(raw) == 15 and raw[14] == 0:
                confidence = 'corroborated_15_bytes'
            else:
                line[slot] = None
                confidence = 'unsupported_packaged_descriptor'
            evidence[team].append(confidence)
    equipment['descriptor_evidence'] = evidence


class _VisibleDamage:
    """Pair the vehicle HP update with its public attribution on the same entity."""

    def __init__(self):
        self.hp = {}
        self.pending = {}
        self.total = 0
        self.events = 0
        self.unmatched = 0

    def record(self, kind, when, body, match):
        if kind == 5:
            vehicle = _vehicle_info(body)
            if vehicle is not None:
                entity = vehicle[0]
                self.hp[entity] = max(0, struct.unpack_from('<h', body, 51)[0])
                self.pending.pop(entity, None)
            return
        if kind == 4:
            entity, = struct.unpack('<I', body)
            self.hp.pop(entity, None)
            self.pending.pop(entity, None)
            return
        if kind not in (7, 8):
            return
        entity, index, length = struct.unpack_from('<III', body)
        if kind == 7 and index == 3 and length == 2 and entity in self.hp:
            after = max(0, struct.unpack_from('<h', body, 12)[0])
            if match.in_battle:
                self.pending[entity] = (when, self.hp[entity], after)
            self.hp[entity] = after
        elif kind == 8 and index == 1 and length == 7:
            after, source, _ = struct.unpack_from('<hIB', body, 12)
            change = self.pending.pop(entity, None)
            if not match.in_battle or source != match.owner or match.teams.get(entity) != 3 - match.team:
                return
            if (change is None or not 0 <= when - change[0] <= .2
                    or change[2] != max(0, after)):
                self.unmatched += 1
                return
            amount = max(0, change[1] - change[2])
            self.total += amount
            self.events += int(amount > 0)


def stream_reference(meta, data):
    """Validate the recorded player and return anonymous movement, lineup and observed damage."""
    version = meta.get('version')
    match = _Match(meta, version=version)
    damage = _VisibleDamage()
    roster = accounts = None
    announced = {} if version == PACKAGED_VERSION else None
    round_finish = None
    period_result = {}
    for kind, when, body in iter_records(data, version=version):
        match.record(kind, when, body)
        damage.record(kind, when, body, match)
        if kind != 8:
            continue
        entity, method, size = struct.unpack_from('<III', body)
        if entity != match.avatar:
            continue
        if method == 4:
            _check(size == 2 and round_finish is None, 'Ambiguous round finish message')
            winner, reason = struct.unpack_from('<bB', body, 12)
            _check(winner in (0, 1, 2), 'Unknown winning team')
            round_finish = (when, winner, reason)
        elif method == 48 and body[12:13] == b'\1':
            table, ids = _announced_roster(body[12:], descriptors=announced)
            _check(roster is None or (table == roster and ids == accounts), 'Initial roster changed in this game')
            roster, accounts = table, ids
        elif method == 48 and body[12:13] == b'\3' and match.end == when:
            payload, _ = _blob(body[12:], 1)
            period_info = dict(_fields(payload))[3]
            for field, value in _fields(period_info):
                if field in (5, 6):
                    _check(field not in period_result, 'Duplicate result in final period')
                    period_result[field] = value
    record = match.result(sha256(data).hexdigest())
    record['map_id'] = match.map_id
    _check(roster == {eid: (team, match.models[eid]) for eid, team in match.teams.items()},
           'Initial roster and observed vehicles disagree')
    _check(type(meta.get('dbid')) in (int, str) and accounts[match.owner] > 0
           and accounts[match.owner] == int(meta['dbid'])
           and match.models[match.owner] == meta.get('vehicleCompDescriptor') and match.arena > 0,
           'Recorder account or vehicle differs from the initial roster')
    seats = {team: sorted(eid for eid, (side, _) in roster.items() if side == team) for team in (1, 2)}
    slot = seats[match.team].index(match.owner)
    reference = dict(map=match.map, teams={team: [match.models[eid] for eid in ids] for team, ids in seats.items()},
                     owner_slot=[match.team, slot])
    reference['equipment'] = recorded_equipment(meta, data, roster, reference, version=version)
    if announced is not None:
        _packaged_descriptors(reference['equipment'], seats, announced)
    reference['countdown'], _ = countdown_observations(meta, data, roster, reference, version=version)
    observed = dict(visible_damage=damage.total, visible_damage_events=damage.events,
                    unmatched_attributions=damage.unmatched, confirmed_shots=len(record['shots']),
                    period_seconds=match.end-match.start, outcome=None)
    if round_finish is not None:
        when, winner, reason = round_finish
        _check(when == match.end and period_result.get(5, winner) == winner
               and period_result.get(6, reason) == reason, 'Round finish and final period disagree')
        observed['outcome'] = dict(won=winner == match.team, draw=winner == 0, finish_reason_code=reason)
    return match.arena, record, reference, observed


def independent_references(original_paths, split, paths):
    """Validate the original split, then reject overlapping streams or alternate points of view."""
    from .bot_replay_evaluation import _arena_identity, _partition_groups
    expected = set(_partition_groups(split))
    arenas, groups = set(), set()
    for path in original_paths:
        meta, data = read_capture(path)
        group = sha256(data).hexdigest()
        arena = _arena_identity(meta, data)
        if group not in expected or group in groups or arena in arenas:
            raise ValueError('Original split or recording identities disagree')
        groups.add(group)
        arenas.add(arena)
    if not groups or expected != groups:
        raise ValueError('Supply every original recording used in the frozen split')
    for path in paths:
        meta, data = read_capture(path)
        arena, record, reference, observed = stream_reference(meta, data)
        if arena in arenas or record['id'] in groups:
            raise ValueError('Independent inputs overlap an existing recording or game')
        arenas.add(arena)
        groups.add(record['id'])
        yield record, reference, observed


def main(argv=None):
    from .bot_position_agreement import compare
    from .bot_replay_evaluation import _frozen_inputs, _manifest_paths, _position_input
    from .bot_training_cli import _check_outputs
    from .connection import atomic_write
    from .replay_inspector import ReplayError
    from .resource_source import resolve_resource_root
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True, help='Original replay manifest')
    parser.add_argument('--report', type=Path, required=True, help='Original training split report')
    parser.add_argument('--independent-inputs', type=Path, required=True, help='Separate Encounter replay manifest')
    parser.add_argument('--position-policy', type=Path, required=True, help='Frozen minimap position model')
    parser.add_argument('--position-report', type=Path, help='Training receipt linking this model to the original split')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        original, split, _, _, split_hash = _frozen_inputs(args.inputs, args.report, include_report_digest=True)
        independent = _manifest_paths(args.independent_inputs)
        _check_outputs([args.output], [args.inputs, args.report, args.independent_inputs,
                                      args.position_policy, args.position_report, *original, *independent])
        policy, model_hash, receipt_hash = _position_input(args.position_policy, args.position_report,
                                                          args.report, split, expected_report_digest=split_hash)
        records, observations = [], []
        for record, _, observed in independent_references(original, split, independent):
            records.append(record)
            observations.append(dict(group=record['id'], map=record['map'], **observed))
        groups = [r['id'] for r in records]
        result = compare(resolve_resource_root(args.game), policy, dict(matches=records),
                         dict(train=[], tune=[], test=[], independent=groups))
        result.update(model_sha256=model_hash, split_report_sha256=split_hash,
                      training_receipt_sha256=receipt_hash,
                      independence_scope='All evaluation streams and game identities are disjoint from the supplied '
                      'original split. A supplied training receipt must identify this model and split.',
                      observed=observations, score_scope='Visible attributed HP losses and corroborated firing events. '
                      'An unavailable final scorecard can contain additional damage.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(args.output, (json.dumps(result, indent=2, allow_nan=False) + '\n').encode())
    except (OSError, ValueError, KeyError, TypeError, ReplayError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result['summary']['independent'], indent=2) if 'independent' in result['summary']
          else 'No independent recording contained a complete prediction window.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
