"""Resolve replay-public game modules and the recorder's pre-battle ammunition."""
from dataclasses import replace
import struct

from .armor import battle_geometry_issue, load_battle_vehicle
from .bot_demonstrations import VERSION, _Match, _check, _period, _vehicle_info, iter_records
from .progression import descriptor_configuration
from .tech_tree import lookup_vehicle


def recorded_equipment(meta, data, public, reference, *, version=VERSION):
    """Return anonymous, slot-ordered evidence. Ignore shell changes after the countdown."""
    identity = _Match(meta, version=version)
    descriptors, rack, selected = {}, {}, None
    periods = []
    for kind, at, body in iter_records(data, version=version):
        if kind in (0, 1):
            identity.record(kind, at, body)
        elif kind == 5:
            entry = _vehicle_info(body, full_descriptor=True)
            if entry is None:
                continue
            entity, name, team, _, raw = entry
            _check(public.get(entity) == (team, int.from_bytes(raw[:2], 'little')),
                   'Replay vehicle type or team differs from the scorecard')
            if entity == identity.owner:
                _check(name == identity.owner_name and team == identity.team,
                       'Recorder Vehicle and Avatar disagree')
            if entity not in descriptors:
                descriptors[entity] = raw
            elif raw != descriptors[entity]:
                descriptors[entity] = None  # An ambiguous selection cannot be applied.
        elif kind == 8:
            _check(len(body) >= 12, 'Truncated entity method')
            entity, method, size = struct.unpack_from('<III', body)
            _check(len(body) == size + 12, 'Invalid entity method size')
            if entity != identity.avatar:
                continue
            if method == 48 and body[12:13] == b'\3':
                periods.append(_period(body[12:]))
            elif 3 not in periods:
                if method == 7 and size == 5 and body[12] == 0:
                    selected, = struct.unpack_from('<I', body, 13)
                elif method == 17 and size == 12 and body[12] == 10:
                    compact, count = struct.unpack_from('<IH', body, 13)
                    rack[compact] = count
    _check(periods == [1, 2, 3, 4], 'Incomplete Encounter period sequence')
    by_team = {team: sorted(e for e, (side, _) in public.items() if side == team) for team in (1, 2)}
    team, slot = reference['owner_slot']
    _check(identity.team == team and identity.owner == by_team[team][slot],
           'Scorecard and Avatar disagree on the recorder seat')
    return dict(teams={team: [descriptors.get(e) for e in entities] for team, entities in by_team.items()},
                rack=rack, selected=selected)


def _definition(game, stock, raw):
    if raw is None:
        return stock, 'stock_missing_or_ambiguous'
    if len(raw) != 15 or raw[-1] or raw[:2] != stock.descriptor[:2]:
        return stock, 'stock_unknown_descriptor'
    normalized = raw
    confidence = 'verified'
    if raw[8:10] == bytes(2) and stock.descriptor[8:10] != bytes(2):
        # Some pinned captures send a zero radio ID. Only substitute the
        # installed radio if this tank has one legal choice in its catalog.
        research = lookup_vehicle(game, stock.nation, stock.name)
        if {m.ident for m in research.modules if m.slot == 'radio'} != {stock.radio.ident}:
            return stock, 'stock_ambiguous_radio'
        normalized = raw[:8] + stock.descriptor[8:10] + raw[10:]
        confidence = 'verified_except_single_catalog_radio'
    if normalized == stock.descriptor:
        return stock, confidence
    try:
        _, config, _ = descriptor_configuration(game, normalized.hex())
        definition = load_battle_vehicle(game, stock.nation, stock.name, config)
        if definition.descriptor != normalized or battle_geometry_issue(game, definition):
            return stock, 'stock_unavailable_configuration'
    except (OSError, ValueError):
        return stock, 'stock_unavailable_configuration'
    return definition, confidence


def resolve_slot(game, stock, raw, *, rack=None, selected=None):
    definition, modules = _definition(game, stock, raw)
    ammunition = None
    ammo_status = 'stock_other_rack_unobserved'
    if rack is not None:
        ammo_status = 'stock_incomplete_or_unsupported_rack'
        w = definition.weapon
        allowed = {s.compact_id for s in w.ammunition}
        supported = {s.compact_id: s for s in w.shells}
        if (not modules.startswith('stock_') and set(rack) == allowed and selected in supported
                and all(type(n) is int and n >= 0 and (not n or cd in supported) for cd, n in rack.items())
                and rack[selected] > 0 and sum(rack.values()) <= w.ammo):
            # The arena chooses the first non-empty XML shot at initialization.
            # Explicit selection changes only its priority and retains all other
            # supported rounds. Verify the exact selected shell in the room.
            if w.shells[0].compact_id != selected:
                config = replace(definition.configuration, shell=supported[selected].tag)
                prior = definition
                definition = load_battle_vehicle(game, stock.nation, stock.name, config)
                if (definition.descriptor != prior.descriptor or
                        definition.weapon.shells[0].compact_id != selected):
                    raise ValueError('Recorded ammunition selection failed to load')
            pairs = tuple(n for pair in sorted(rack.items()) for n in pair)
            ammunition = pairs, selected
            ammo_status = 'verified_starting_rack_and_shell'
    details = dict(modules=modules, ammunition=ammo_status, modules_changed=definition.descriptor != stock.descriptor,
                   gun_changed=definition.gun.ident != stock.gun.ident,
                   stock_start_damage=stock.weapon.shells[0].damage,
                   configured_start_damage=definition.weapon.shells[0].damage,
                   stock_hp=stock.health, configured_hp=definition.health)
    return definition, ammunition, details
