"""Offline Tier X practice fittings, sampled from anonymous 11.22 replay inventories."""
from functools import lru_cache
import json
from pathlib import Path

from .loadout_effects import BATTLE_DEVICES
from .loadouts import COMPATIBLE, OPTIONAL_DEVICE, load_catalog


@lru_cache(maxsize=1)
def _profiles():
    path = Path(__file__).with_name('assets')/'tier-x-practice-fittings.json'
    with path.open() as handle:
        table = json.load(handle)
    if table['schema'] != 1:
        raise ValueError('Unsupported Tier X fitting table')
    return table['tanks']


def _food_key(item):
    if item.script == 'Stimulator':
        return 'food_' + dict(item.parameters)['bonusValues/crewLevelIncrease']
    return item.tag


@lru_cache(maxsize=512)
def _resolve(game, nation, name, clip, has_tracks):
    catalog = load_catalog(game)
    profile = _profiles().get(f'{nation}/{name}')
    if profile is None:
        raise ValueError(f'Missing Tier X practice profile for {nation}/{name}')
    slots = catalog.equipment_slots(catalog.vehicle_preset(nation, name))
    devices = []
    for choices, pair in zip(profile['device_order'], slots, strict=True):
        for ident in choices:
            if ident not in pair:
                continue
            item = catalog.lookup(OPTIONAL_DEVICE, ident)
            # These two effects are applied by the arena's visibility subsystem.
            if item.tag not in BATTLE_DEVICES and item.tag not in ('coatedOptics', 'camouflageNet'):
                continue
            if not has_tracks and item.tag in ('protectedModules', 'toolbox', 'reinforcedCaterpillars'):
                continue
            if catalog.compatibility(OPTIONAL_DEVICE, ident, nation, name, clip=clip) == COMPATIBLE:
                devices.append(item.tag)
                break
        else:
            raise ValueError(f'No verified equipment for {nation}/{name} slot {len(devices)+1}')
    available = {}
    for item in catalog.provisions:
        # Both items are installable but have no simulated benefit in this build.
        if item.tag in ('safety_set', 'desertPower'):
            continue
        if catalog.provision_compatibility(item.ident, nation, name, clip=clip) == COMPATIBLE:
            available[_food_key(item)] = item.tag
    _, count = catalog.vehicle_slots(nation, name)
    for choices in profile['provision_choices']:
        if len(choices) == count and all(key in available for key in choices):
            return tuple(devices), tuple(available[key] for key in choices)
    raise ValueError(f'No compatible observed provision combination for {nation}/{name}')


def resolve_fitting(game, definition):
    """Choose once per installed configuration. Return fresh mapping of immutable slot tuples."""
    if definition.tier != 10:
        raise ValueError('Replay practice fittings are for Tier X only')
    devices, provisions = _resolve(Path(game), definition.nation, definition.name,
                                   definition.weapon.clip, definition.track_spec is not None)
    return dict(devices=devices, unlocked=(1 << len(devices))-1, provisions=provisions)
