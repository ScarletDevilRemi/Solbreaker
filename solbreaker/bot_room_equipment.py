"""Installed game loadouts for NPCs selected for a local Encounter strategy."""
from dataclasses import replace

from .bot_elo_matches import CONSUMABLES, DEVICES, _ammunition
from .consumables import resolve_loadout
from .loadout_effects import apply_definition
from .loadouts import COMPATIBLE, CONSUMABLE, OPTIONAL_DEVICE, load_catalog
from .vehicle_data import initial_ammunition


def _slots(items, count):
    selected = tuple(items)[:count]
    return selected + (None,) * (3 - len(selected))


def _rack(weapon):
    try:
        return _ammunition(weapon)[0]
    except ValueError:
        # Unusual guns may have one or two roles, multiple rounds of one
        # role, or a declared round that the game server cannot simulate.
        supported = {s.compact_id for s in weapon.shells}
        available = [s for s in weapon.ammunition if s.compact_id in supported]
        default = weapon.shells[0].compact_id
        if not available or default not in {s.compact_id for s in available}:
            return (default, weapon.ammo)
        weights = [s.default_portion or 0. for s in available]
        total = sum(weights)
        portions = tuple(w / total for w in weights) if total else ()
        return tuple(initial_ammunition(tuple(s.compact_id for s in available), weapon.ammo, default, portions))


def _gear(game, definition):
    from .armor import load_battle_vehicle
    # A roster assembled from a human fallback may already carry the human's
    # passives. Start from the same research modules and the NPC's own items.
    if definition.crew_mastery is not None:
        definition = load_battle_vehicle(game, definition.nation, definition.name, definition.configuration)
    catalog = load_catalog(game)
    nation, name, clip = definition.nation, definition.name, definition.weapon.clip
    active_slots, provision_slots = catalog.vehicle_slots(nation, name)
    preset = catalog.equipment_slots(catalog.vehicle_preset(nation, name))
    by_tag = {item.tag: item for item in catalog.optional_devices}
    devices = []
    for pair, tag in zip(preset, DEVICES, strict=True):
        item = by_tag.get(tag)
        track_supported = tag not in ('toolbox', 'protectedModules') or definition.track_spec is not None
        eligible = (track_supported and item is not None and item.ident in pair and
                    catalog.compatibility(OPTIONAL_DEVICE, item.ident, nation, name, clip=clip) == COMPATIBLE)
        devices.append(tag if eligible else None)

    provisions = {item.tag: item for item in catalog.provisions
                  if (item.script == 'Stimulator' or item.tag in ('largeHPStock', 'improved_fuel'))
                  and catalog.provision_compatibility(item.ident, nation, name, clip=clip) == COMPATIBLE}
    rations = sorted((float(dict(item.parameters)['bonusValues/crewLevelIncrease']), item.tag)
                     for item in provisions.values() if item.script == 'Stimulator')
    food = [tag for _, tag in reversed(rations)]
    choices = [*food[:1], 'improved_fuel', 'largeHPStock', *food[1:]]
    active = {item.tag: item for item in catalog.consumables}
    can_repair = definition.track_spec is not None or definition.gun_spec is not None
    selected = [tag for tag in CONSUMABLES if (tag == 'berserk' or can_repair)
                and tag in active and catalog.compatibility(CONSUMABLE, active[tag].ident,
                nation, name, clip=clip) == COMPATIBLE]
    loadout = dict(devices=tuple(devices), unlocked=sum(1 << i for i, tag in enumerate(devices) if tag),
                   provisions=_slots((tag for tag in choices if tag in provisions), provision_slots),
                   consumables=_slots(selected, active_slots))
    equipped = apply_definition(game, definition, loadout)
    return equipped, _rack(equipped.weapon), resolve_loadout(game, equipped, loadout)


def equip_roster(game, roster, scene_settings):
    """Freeze gear once for the owner and mirror. Each arena creates its own live item timers."""
    selected = {}
    rows = []
    for row in roster:
        if row.shells:
            rows.append(row)
            continue
        key = row.definition.descriptor
        if key not in selected:
            selected[key] = _gear(game, row.definition)
        definition, shells, consumables = selected[key]
        rows.append(replace(row, definition=definition, shells=shells, consumables=consumables))
    # Game scene metadata describes the original, unmodified research modules.
    # Keep the exact supplied settings when replacing the recipe's passive stats.
    settings = tuple((selected[d.descriptor][0] if d.descriptor in selected else d, values)
                     for d, values in scene_settings)
    return tuple(rows), settings
