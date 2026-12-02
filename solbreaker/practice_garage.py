"""Equip a named local practice account's owned Tier X vehicles while its server is stopped."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path

from .bot_room_equipment import _active_items, _rack
from .camouflage import compatible_paints, equip_missing_camouflage
from .catalog import equipment_slot_credits, supply_credits
from .consumables import resolve_loadout
from .garage import AMMO_AUTO_RESUPPLY, default_loadout
from .loadout_effects import apply_definition
from .loadouts import load_catalog, native_inventory
from .progression import ProgressionService
from .storage import AccountStore, account_access


def _fill_empty(current, preferred, slots=3):
    """Retain each occupied slot; fill open positions once without duplicating a chosen item."""
    result = list(current)
    available = [tag for tag in preferred if tag and tag not in current]
    for i, tag in enumerate(current):
        if i < slots and tag is None and available:
            result[i] = available.pop(0)
    return result


def _counts(shells):
    return {cd: n for cd, n in zip(shells[::2], shells[1::2], strict=True) if n}


def _plan(service, vehicle):
    from .tier_x_fittings import resolve_fitting
    game = service.game
    raw = service._decode(vehicle['descriptor'], vehicle['shells'])
    fitting = resolve_fitting(game, raw)
    catalog = load_catalog(game)
    current = vehicle.get('loadout', default_loadout())
    active_slots, provision_slots = catalog.vehicle_slots(raw.nation, raw.name)
    devices = [current['devices'][i] if current['unlocked'] & (1 << i) else tag
               for i, tag in enumerate(fitting['devices'])]
    if len(devices) != 9 or any(tag is None for i, tag in enumerate(devices) if not current['unlocked'] & (1 << i)):
        raise ValueError('Incomplete installed device profile')
    planned = dict(devices=devices, unlocked=511,
                   provisions=_fill_empty(current['provisions'], fitting['provisions'], provision_slots),
                   consumables=_fill_empty(current['consumables'], _active_items(catalog, raw, active_slots), active_slots))
    # Use the same battle-entry path to reject an incompatible combined loadout before spending.
    apply_definition(game, raw, planned)
    rack = list(_rack(raw.weapon)) if _counts(vehicle['shells']) == _counts(raw.inventory['shells']) else list(vehicle['shells'])
    premium = {s.compact_id for s in raw.weapon.ammunition if s.price_gold}
    signed = [(-v if i % 2 == 0 and v in premium else v) for i, v in enumerate(rack)]
    return raw, current, planned, rack, signed


def _equip(service, account, vehicle, plan):
    raw, current, planned, rack, signed = plan
    garage, game, inv = service.garage, service.game, vehicle['id']
    catalog = load_catalog(game)
    for i, tag in enumerate(planned['devices']):
        if not current['unlocked'] & (1 << i):
            garage.unlock_device_slot(account, inv, i, credits_cost=equipment_slot_credits(raw.tier, i // 3),
                                      device_tag=tag, require_previous_levels=True)
    for category in ('consumables', 'provisions'):
        old, new = current[category], planned[category]
        if new != old:
            entries = {item.tag: item for item in getattr(catalog, category)}
            cost = sum(supply_credits(entries[tag], raw.tier) for previous, tag in zip(old, new, strict=True)
                       if previous is None and tag is not None)
            garage.set_loadout(account, inv, category, new, allowed_tags=entries,
                               expected_values=old, credits_cost=cost)
    if _counts(rack) != _counts(vehicle['shells']):
        service.exchange_ammo_loadout(account, inv, signed)
    paint_options = {}
    if (raw.nation, raw.name) == ('usa', 'M48A1') and 'skin_Lucky_Forward' in compatible_paints(game, vehicle['type_cd']):
        paint_options['paint'] = 'skin_Lucky_Forward'
    equip_missing_camouflage(garage, account, inv, game, **paint_options)
    actual = service._owned_vehicle(garage.snapshot(account), inv)
    if actual['loadout'] != planned or _counts(actual['shells']) != _counts(rack):
        raise ValueError('Saved garage does not match the verified fitting')
    equipment, _ = native_inventory(game, [actual])
    states = resolve_loadout(game, raw, actual['loadout'])
    ids = [s.compact_id for s in states if s]
    if ids != [cd for cd in equipment['eqs'][inv] if cd]:
        raise ValueError('Native garage and arena consumable IDs differ')
    return dict(inventory_id=inv, type_cd=vehicle['type_cd'], vehicle=f'{raw.nation}/{raw.name}',
                before=dict(shells=vehicle['shells'], consumables=current['consumables'],
                            provisions=current['provisions'], devices=current['devices'], unlocked=current['unlocked']),
                after=dict(shells=actual['shells'], consumables=planned['consumables'], provisions=planned['provisions'],
                           devices=planned['devices'], unlocked=planned['unlocked'], camouflage=actual.get('camouflage',0),
                           camouflage_slots=actual.get('camouflage_slots'), native_garage_kit_ids=equipment['eqs'][inv],
                           ammo_auto_resupply=bool(actual['ammo_settings'] & AMMO_AUTO_RESUPPLY),
                           arena_kit_ids=ids, arena_kit_actions=[s.action for s in states if s],
                           rounds=[dict(id=s.compact_id, tag=s.tag, premium=bool(s.price_gold), kind=s.kind,
                                        count=_counts(actual['shells']).get(s.compact_id, 0)) for s in raw.weapon.ammunition]))


def provision(state, account_id, *, expected_nickname=None):
    """One paid, retryable pass. A completed inventory is preserved on all later calls."""
    state = Path(state).resolve()
    game = Path(json.loads((state / 'manifest.json').read_bytes())['game'])
    private = state / 'private'
    if type(account_id) is not int or account_id < 1:
        raise ValueError('A local practice account ID is required')
    if not (private / 'accounts.sqlite3').is_file():
        raise ValueError('Prepare the local garage before using its practice fitting')
    with account_access(private), closing(AccountStore(private)) as store:
        player = store.get(account_id)
        if expected_nickname is not None and player.nickname != expected_nickname:
            raise ValueError('The expected practice driver does not match this account')
        service = ProgressionService(store, game)
        garage = service.garage
        if not garage._initialized(account_id):
            raise ValueError('Enter the local garage once before fitting practice vehicles')
        # A separate completion marker preserves even later deliberate removal of an item.
        # Normal paid garage calls are themselves target-state operations if interrupted mid-tank.
        store.db.execute('''CREATE TABLE IF NOT EXISTS practice_tier_x_fittings (
            account_id INTEGER NOT NULL, inventory_id INTEGER NOT NULL, PRIMARY KEY(account_id,inventory_id),
            FOREIGN KEY(account_id,inventory_id) REFERENCES garage_vehicles(account_id,inventory_id) ON DELETE CASCADE)''')
        completed = {r[0] for r in store.db.execute(
            'SELECT inventory_id FROM practice_tier_x_fittings WHERE account_id=?', (account_id,))}
        initial = garage.snapshot(account_id)
        owned = [v for v in initial['vehicles'] if service.resolve_type(v['type_cd']).tier == 10]
        changed, skipped = [], []
        for vehicle in owned:
            if vehicle['id'] in completed:
                continue
            try:
                plan = _plan(service, vehicle)
            except ValueError as exc:
                skipped.append(dict(inventory_id=vehicle['id'], type_cd=vehicle['type_cd'], reason=str(exc)))
                continue
            changed.append(_equip(service, account_id, vehicle, plan))
            with store.db:
                store.db.execute('INSERT INTO practice_tier_x_fittings VALUES (?,?)', (account_id, vehicle['id']))
        after = store.get(account_id)
        selected = garage.snapshot(account_id)['selected_id']
        if selected != initial['selected_id']:
            raise ValueError('Practice fitting unexpectedly changed the selected tank')
        return dict(account_id=account_id, nickname=player.nickname, tier_x_owned=len(owned), equipped=changed,
                    previously_completed=sum(v['id'] in completed for v in owned), unsupported=skipped,
                    selected_before=initial['selected_id'], selected_after=selected,
                    credits_before=player.progress['credits'], credits_after=after.progress['credits'],
                    gold_before=player.progress['gold'], gold_after=after.progress['gold'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--account-id', required=True, type=int)
    parser.add_argument('--nickname', '--expected-nickname', help='also require this nickname on the chosen account')
    parser.add_argument('--report', type=Path, help='write a new JSON receipt outside the private database')
    args = parser.parse_args()
    try:
        # Reserve before spending credits; an invalid destination must leave the garage alone.
        handle = (os.fdopen(os.open(args.report, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w')
                  if args.report is not None else None)
        try:
            report = provision(args.state, args.account_id, expected_nickname=args.nickname)
            if handle is not None:
                json.dump(report, handle, indent=2)
                handle.write('\n')
        finally:
            if handle is not None:
                handle.close()
        print(f"Tier X garage: {len(report['equipped'])} fitted, {report['previously_completed']} previously completed, "
              f"{len(report['unsupported'])} unsupported. Credits spent: {report['credits_before']-report['credits_after']}.")
        for item in report['unsupported']:
            print(f"Skipped inventory {item['inventory_id']}: {item['reason']}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
