"""Build anonymous Tier X practice presets from explicitly supplied local Blitz replays."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solbreaker.bot_demonstrations import (PACKAGED_VERSION, VERSION, _blob, _period, _vehicle_info,
                                          iter_records, read_capture)
from solbreaker.bot_reference import _read_result
from solbreaker.dvpl import read
from solbreaker.loadouts import load_catalog
from solbreaker.tech_tree import load_tech_tree
from solbreaker.tier_x_fittings import _food_key


def equipment(body):
    info = _vehicle_info(body)
    if not info:
        return None
    props = body[42:]
    _, offset = _blob(props, 15)
    _, offset = _blob(props, offset)
    offset += 5
    # In the pinned 11.22 full Vehicle snapshot, indexed fields 6..9 are
    # byte vectors and field 10 is a counted vector of 14-byte records.
    for field in range(6, 10):
        if props[offset:offset+1] != bytes([field]):
            return None
        _, offset = _blob(props, offset+1)
    if props[offset:offset+1] != b'\x0a' or offset+1 >= len(props):
        return None
    offset += 2 + 14 * props[offset+1]
    if props[offset:offset+2] != b'\x0b\x09' or props[offset+11:offset+12] != b'\x0c':
        return None
    return info[0], info[4], tuple(props[offset+2:offset+11])


def read_seats(path, meta, data, catalog):
    version = meta['version']
    _, _, results, _, _ = _read_result(path, version=version)
    tanks = {entity: tank for entity, _, _, tank in results}
    owner = meta['vehicleCompDescriptor']
    avatar = None
    loadouts, provisions = {}, []
    countdown = True
    for kind, _, body in iter_records(data, version=version):
        if kind == 0:
            avatar, entity_type, size = struct.unpack_from('<IHI', body)
            name, offset = _blob(body, 10)
            if (entity_type != 1 or size != len(body)-10 or name.decode() != meta['playerName']
                    or struct.unpack_from('<Q', body, offset)[0] != int(meta['arenaUniqueId'])):
                raise ValueError('Avatar and scorecard disagree')
        elif kind == 5:
            sample = equipment(body)
            if sample:
                entity, compact, ids = sample
                if tanks.get(entity) != compact:
                    raise ValueError('Vehicle and scorecard disagree')
                if compact in catalog and all(a in pair for a,pair in zip(ids, catalog[compact]['pairs'])):
                    if loadouts.setdefault(entity, ids) != ids:
                        raise ValueError('Conflicting full equipment selections')
        elif kind == 8 and countdown:
            entity, method, size = struct.unpack_from('<III', body)
            if entity != avatar or len(body) != size+12:
                continue
            if method == 48 and body[12:13] == b'\x03' and _period(body[12:]) >= 3:
                countdown = False
            elif method == 17 and size == 12 and body[12] == 13:
                cd, = struct.unpack_from('<I', body, 13)
                provisions.append(cd >> 8 if cd & 255 == 0xfd else None)
    full = len(provisions) == 3 and None not in provisions and len(set(provisions)) == 3
    return ([(tanks[e], ids) for e, ids in loadouts.items()],
            (owner, provisions) if full and owner in catalog else None)


def game_catalog(game):
    catalog = load_catalog(game)
    by_tank = {}
    for root in sorted((game/'Data/XML/item_defs/vehicles').iterdir()):
        source = root/'list.xml.dvpl'
        if not source.is_file():
            continue
        listings = ET.fromstring(read(source))
        for tank in load_tech_tree(game, root.name):
            if tank.tier == 10:
                pairs = catalog.equipment_slots(catalog.vehicle_preset(tank.nation, tank.name))
                tags = listings.find(tank.name).findtext('tags', '').split()
                role = next(tag for tag in tags if tag in ('heavyTank','mediumTank','lightTank','AT-SPG','SPG'))
                by_tank[tank.type_cd] = dict(key=tank.key, role=role, pairs=pairs)
    return by_tank, catalog


def sort_votes(votes):
    return [key for key, count in sorted(votes.items(), key=lambda kv: (-kv[1],kv[0]))]


def build(game, directory):
    tanks, catalog = game_catalog(game)
    gear, food = defaultdict(Counter), defaultdict(Counter)
    by_id = {item.ident:item for item in catalog.provisions}
    # Compare national foods between tanks using the actual crew bonus, retaining
    # the exact national item when resolving each vehicle against its own catalog.
    arenas, stats = set(), Counter()
    for path in sorted(directory.glob('*.wotbreplay')):
        meta, data = read_capture(path)
        stats['files'] += 1
        if meta['version'] not in (VERSION, PACKAGED_VERSION) or meta['arenaBonusType'] != 1:
            stats['other_modes_or_versions'] += 1
            continue
        arena = int(meta['arenaUniqueId'])
        if arena in arenas:
            stats['additional_perspectives'] += 1
            continue
        seats, provisions = read_seats(path, meta, data, tanks)
        arenas.add(arena)
        stats['matches'] += 1
        for tank, ids in seats:
            gear[tank][ids] += 1
        if provisions and all(v in by_id for v in provisions[1]):
            tank, ids = provisions
            items = tuple(sorted(_food_key(by_id[v]) for v in ids))
            if len(set(items)) == 3:
                food[tank][items] += 1
    entries = {}
    for ident, row in tanks.items():
        peers = [k for k,v in tanks.items() if v['role'] == row['role']]
        def aggregate(samples, pool):
            return sum((samples[k] for k in pool), Counter())
        exact = gear[ident]
        peer_votes = aggregate(gear, peers)
        ranked = []
        for i,pair in enumerate(row['pairs']):
            def vote(votes, item):
                return sum(n for ids,n in votes.items() if ids[i] == item)
            ranked.append(sorted((item for item in pair if item is not None),
                                 key=lambda v: (-vote(exact,v),-vote(peer_votes,v),v)))
        choices = dict.fromkeys(k for votes in (food[ident],aggregate(food,peers),aggregate(food,tanks))
                                for k in sort_votes(votes))
        entries[row['key']] = dict(device_seats=exact.total(), provision_recorders=food[ident].total(),
                                   device_order=ranked, provision_choices=list(choices))
    if not arenas or not any(gear.values()) or not any(food.values()):
        raise ValueError('No Tier X loadout evidence in this directory')
    stats['equipment_seats'] = sum(v.total() for v in gear.values())
    stats['provision_recorders'] = sum(v.total() for v in food.values())
    return dict(schema=1, sample=dict(sorted(stats.items())), tanks=dict(sorted(entries.items())))


def write_table(table, destination):
    # One line per tank makes changes to the shipped preset reviewable.
    with destination.open('w', encoding='utf-8') as stream:
        stream.write('{\n  "schema": 1,\n  "sample": ' + json.dumps(table['sample']) + ',\n  "tanks": {\n')
        rows = (f'    {json.dumps(key)}: {json.dumps(value, separators=(",", ":"))}'
                for key, value in table['tanks'].items())
        stream.write(',\n'.join(rows) + '\n  }\n}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--replays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    table = build(args.game, args.replays)
    write_table(table, args.output)
    print(table['sample'])
