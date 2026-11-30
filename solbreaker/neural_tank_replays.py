"""Four-second recorder-motion examples from build-matched Blitz Encounter streams.

Files contain game telemetry. The exported tensors contain no screen pixels, enemy
observations, button labels, or final scorecard. Target units are game metres.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import hmac
import io
import json
import math
import os
from pathlib import Path
import plistlib
import struct
from tempfile import NamedTemporaryFile, TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import BadZipFile

import numpy as np

from .bot_demonstrations import read_capture
from .bot_stream_reference import stream_reference
from .dvpl import read
from .practice_catalog import CLASSES, catalog
from .replay_inspector import ReplayError
from .tech_tree import lookup_vehicle
from .vehicle_data import COMPONENT_TAG


FORMAT = 'solbreaker-tank-replay-motion-v1'
HORIZON = 4.
MAX_ARCHIVE = 96 << 20
HUD_FIELDS = ('elapsed/420', 'world_x/512', 'world_z/512', 'previous_1s_dx/35',
              'previous_1s_dz/35', 'previous_4s_dx/140', 'previous_4s_dz/140',
              'nearest_reported_ally_dx/100', 'nearest_reported_ally_dz/100',
              'nearby_reported_allies_mean_dx/75', 'nearby_reported_allies_mean_dz/75',
              'nearby_reported_allies_count/6')
CARD_FIELDS = (*CLASSES, 'tier/10', 'hull_front/400', 'hull_sides/400', 'hull_rear/400',
               'turret_front/400', 'turret_sides/400', 'turret_rear/400')


def _json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(data):
    return sha256(data).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def _armor(part):
    keys = (part.findtext('primaryArmor') or '').split()
    if len(keys) != 3:
        return None
    values = []
    for name in keys:
        material = part.find('armor/' + name)
        if material is None:
            return None
        value = float(material.findtext('value') or material.text)
        if not math.isfinite(value) or value < 0:
            raise ValueError('Invalid nominal garage card')
        values.append(value)
    return values


class GarageCards:
    """Stable compact-ID indexing and nominal garage fields from the installed build."""
    def __init__(self, game):
        self.game = Path(game)
        info = plistlib.loads((self.game.parent/'Info.plist').read_bytes())
        if info['CFBundleShortVersionString'] != '11.22.0':
            raise ValueError('Expected installed Blitz 11.22.0')
        self.rows = {}
        for index, (compact, vehicle) in enumerate(sorted(catalog(self.game).items())):
            xml = ET.fromstring(read(self.game/'Data/XML/item_defs/vehicles'/vehicle.nation/
                                     (vehicle.model + '.xml.dvpl')))
            turrets = {}
            for node in xml.findall('turrets0/*'):
                if COMPONENT_TAG.fullmatch(node.tag):
                    if (node.text or '').strip() == 'shared':
                        raise ValueError('Unsupported shared turret card')
                    turrets[node.tag] = _armor(node)
            self.rows[compact] = dict(index=index, nation=vehicle.nation, model=vehicle.model,
                tier=vehicle.tier, vehicle_class=vehicle.vehicle_class, hull=_armor(xml.find('hull')), turrets=turrets)
        if len(self.rows) != 762:
            raise ValueError('Unexpected 11.22 compact vehicle index')
        self.schema = dict(version=info['CFBundleShortVersionString'], build=info['CFBundleVersion'],
                           fields=CARD_FIELDS, reserved_zero_fields=[11, 23], vehicles=self.rows)
        self.sha256 = _digest(_json_bytes(self.schema))

    def owner(self, compact, raw):
        row = self.rows[compact]
        values = np.zeros(24, np.float32)
        known = np.zeros(24, bool)
        if row['vehicle_class'] in CLASSES:
            values[CLASSES.index(row['vehicle_class'])] = 1
            known[:4] = True
        if row['tier'] is not None:
            values[4], known[4] = row['tier']/10, True
        if row['hull'] is not None:
            values[5:8], known[5:8] = np.array(row['hull'])/400, True
        if (raw is not None and len(raw) == 15 and raw[-1] == 0
                and int.from_bytes(raw[:2], 'little') == compact):
            turret_id, = struct.unpack_from('<H', raw, 10)
            research = lookup_vehicle(self.game, row['nation'], row['model'])
            tags = [m.tag for m in research.modules if m.slot == 'turret' and m.ident == turret_id]
            if len(tags) == 1 and row['turrets'].get(tags[0]) is not None:
                values[8:11], known[8:11] = np.array(row['turrets'][tags[0]])/400, True
        return row['index'], values, known


def _motion(segment, contexts, start):
    """Choose observed decision timestamps; interpolate the label or past lags within this life segment."""
    poses = np.asarray(segment, dtype=np.float64)
    times, positions = poses[:, 0], poses[:, 1:]
    if (poses.shape != (len(contexts), 3) or not np.isfinite(poses).all() or
            np.any(np.diff(times) <= 0) or np.any(np.diff(times) > .5)):
        raise ValueError('Invalid continuous owner time series')
    if times[-1] - times[0] < 2 * HORIZON:
        return None
    indices = np.searchsorted(times, np.arange(times[0] + HORIZON, times[-1] - HORIZON + 1e-9, 1.))
    indices = indices[times[indices] + HORIZON <= times[-1]]
    if not len(indices):
        return None
    now, here = times[indices], positions[indices]
    def at(offset):
        return np.stack([np.interp(now + offset, times, axis) for axis in positions.T], axis=1)
    previous = here - at(-HORIZON)
    target = at(HORIZON) - here
    hud = np.zeros((len(now), 48), np.float32)
    known = np.zeros_like(hud, dtype=bool)
    hud[:, 0] = (now-start)/420
    hud[:, 1:3] = here/512
    hud[:, 3:5] = (here-at(-1.))/35
    hud[:, 5:7] = previous/140
    known[:, :7] = True
    for j, idx in enumerate(indices):
        ally = contexts[idx]
        if ally is not None:
            x, z, cx, cz, count = ally
            hud[j, 7:9] = (np.array([x, z])-here[j])/100
            known[j, 7:9] = True
            hud[j, 11], known[j, 11] = count/6, True
            if count:
                hud[j, 9:11] = (np.array([cx, cz])-here[j])/75
                known[j, 9:11] = True
    hud[:, 12:24] = known[:, :12]
    known[:, 12:28] = True
    return dict(hud=hud, hud_known=known, time_s=(now-start).astype(np.float32),
                target_dxz=target.astype(np.float32), velocity_dxz=previous.astype(np.float32),
                target_valid=np.ones(len(now), bool))


def _assigned(rows):
    """Hold a complete vehicle model and its recorders aside, then split whole remaining recorders."""
    owners = defaultdict(set)
    for row in rows:
        owners[row['owner']].add(row['compact_id'])
    if len(owners) < 3:
        raise ValueError('Need at least three independent eligible recorders')
    def rank(key):
        return _digest(('tank-replay-partition-v1/' + str(key)).encode())
    ordered = sorted(owners, key=rank)
    # Reserve a model represented by at least two streams when possible. The
    # fixed ranking uses identity/coverage only and never examines future motion.
    candidates = []
    for model, count in Counter(r['compact_id'] for r in rows).items():
        with_model = {owner for owner, types in owners.items() if model in types}
        if len(owners) - len(with_model) >= 3 and len(with_model) <= max(1, len(owners)//4):
            candidates.append((count < 2, rank(model), model, with_model))
    family, excluded = None, set()
    if candidates:
        _, _, family, excluded = min(candidates)
    available = [owner for owner in ordered if owner not in excluded]
    each = max(1, len(available)//6)
    partitions = {o:'test' if i < each else 'validation' if i < 2*each else 'train'
                  for i, o in enumerate(available)}
    for row in rows:
        owner = row['owner']
        row['split'] = ('family' if row['compact_id'] == family else 'family_reserve'
                        ) if owner in excluded else partitions[owner]
    return family


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _snapshot(source):
    files = []
    for path in sorted(source.glob('*.wotbreplay')):
        if path.is_file() and not path.is_symlink():
            files.append((path, _stamp(path.stat())))
    return files


def _archive_bytes(path, expected):
    with path.open('rb') as handle:
        if expected != _stamp(os.fstat(handle.fileno())) or expected[2] > MAX_ARCHIVE:
            raise ValueError('File changed or exceeds archive limit')
        archive = handle.read(MAX_ARCHIVE+1)
        if len(archive) != expected[2] or expected != _stamp(os.fstat(handle.fileno())):
            raise ValueError('File changed during snapshot')
    return archive


def _manifest(root):
    raw = (root/'manifest.json').read_bytes()
    summary = json.loads((root/'summary.json').read_bytes())
    doc = json.loads(raw)
    if (doc.get('format') != FORMAT or summary.get('manifest_sha256') != _digest(raw)
            or summary.get('card_schema_sha256') != doc['card_schema_sha256']):
        raise ValueError('Dataset manifest verification failed')
    return doc, summary


def _token(key, kind, ident):
    return hmac.digest(bytes.fromhex(key), _json_bytes([kind, int(ident)]), 'sha256').hex()


_SIDECAR = 'expansion-identities.json'


def _save_identities(root, ledger):
    """An exclusive atomic link publishes one complete private namespace, including on concurrent bootstrap."""
    key = ledger['key']
    envelope = dict(ledger=ledger, hmac_sha256=hmac.digest(bytes.fromhex(key), _json_bytes(ledger), 'sha256').hex())
    with NamedTemporaryFile(dir=root, prefix='.identity-', mode='wb') as tmp:
        tmp.write(_json_bytes(envelope)); tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, root/_SIDECAR)
        except FileExistsError:
            pass


def _read_identities(root, manifest, summary):
    path = root/_SIDECAR
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError('Replay identity sidecar must be private to the current user')
    envelope = json.loads(path.read_bytes())
    ledger = envelope['ledger']
    key = bytes.fromhex(ledger['key'])
    valid = hmac.digest(key, _json_bytes(ledger), 'sha256').hex()
    if (len(key) != 32 or not hmac.compare_digest(valid, envelope['hmac_sha256']) or
            ledger['manifest_sha256'] != summary['manifest_sha256'] or
            set(ledger['identities']) != {row['recording_id'] for row in manifest['cases']}):
        raise ValueError('Frozen replay identity sidecar disagrees with its dataset')
    return ledger


def prepare_expansion(reference_dir, original_source_dir):
    """Bootstrap stable pseudonyms for a legacy manifest from its exact original archive bytes."""
    root, source = Path(reference_dir).resolve(), Path(original_source_dir).resolve()
    manifest, summary = _manifest(root)
    if (root/_SIDECAR).exists():
        _read_identities(root, manifest, summary)
        return root/_SIDECAR
    if 'reference_manifest_sha256' in manifest:
        raise ValueError('Expanded datasets need their original private identity sidecar')
    cases = {row['recording_id']:row for row in manifest['cases']}
    wanted = {row['archive_sha256']:row['stream_sha256'] for row in manifest['sources']
              if row['status']=='decoded' and row['stream_sha256'] in cases}
    if set(wanted.values()) != set(cases):
        raise ValueError('Reference source receipts do not cover every accepted game')
    key = os.urandom(32).hex()
    identities = {}
    for path, stamp in _snapshot(source):
        try:
            archive = _archive_bytes(path, stamp)
        except (OSError, ValueError):
            continue
        group = wanted.get(_digest(archive))
        if group is None or group in identities:
            continue
        meta, data = read_capture(io.BytesIO(archive))
        arena, record, ref, _ = stream_reference(meta, data)
        team, slot = ref['owner_slot']
        if record['id'] != group or ref['teams'][team][slot] != cases[group]['compact_id']:
            raise ValueError('Original replay disagrees with its pinned source')
        identities[group] = [_token(key, 'recorder', meta['dbid']), _token(key, 'arena', arena)]
    if set(identities) != set(cases):
        raise ValueError('Need the original archive bytes for every accepted frozen replay')
    per_owner = defaultdict(list)
    for group, (owner, arena) in identities.items():
        per_owner[owner].append(group)
        if cases[group]['arena_group'] != _digest(_json_bytes(['unique-verified-arena', group])):
            raise ValueError('Original arena grouping disagrees with its reference')
    if len({a for _,a in identities.values()}) != len(identities):
        raise ValueError('Original arenas are not distinct')
    for groups in per_owner.values():
        old = _digest(_json_bytes(['recorder', sorted(groups)]))
        if any(cases[g]['recorder_group'] != old for g in groups):
            raise ValueError('Original recorder grouping disagrees with its reference')
    ledger = dict(key=key, manifest_sha256=summary['manifest_sha256'], identities=identities,
                  protected_owners=[], protected_arenas=[])
    _save_identities(root, ledger)
    _read_identities(root, manifest, summary)
    return root/_SIDECAR


class InsufficientNewGames(ValueError):
    """The cohort did not reach the requested number of newly eligible training games."""


def _extend(candidates, reference, ledger):
    protected_owners = set(ledger['protected_owners'])
    protected_arenas = set(ledger['protected_arenas'])
    owner_groups, known_arenas = {}, set()
    family = reference['held_out_model_compact_id']
    for row in reference['cases']:
        owner, arena = ledger['identities'][row['recording_id']]
        owner_groups[owner] = row['recorder_group']
        known_arenas.add(arena)
        if row['split'] != 'train':
            protected_owners.add(owner)
            protected_arenas.add(arena)
    for row in candidates:
        row['owner'] = _token(ledger['key'], 'recorder', row['owner'])
        row['arena'] = _token(ledger['key'], 'arena', row['arena'])
        if row['compact_id'] == family:
            protected_owners.add(row['owner'])
    # Alternate POVs connect recorders to the same arena. Propagate exclusions
    # before choosing any additions, independent of the incoming filename order.
    while True:
        before = len(protected_owners) + len(protected_arenas)
        for row in candidates:
            if row['owner'] in protected_owners or row['arena'] in protected_arenas:
                protected_owners.add(row['owner'])
                protected_arenas.add(row['arena'])
        if before == len(protected_owners) + len(protected_arenas):
            break
    ledger['protected_owners'] = sorted(protected_owners)
    ledger['protected_arenas'] = sorted(protected_arenas)
    multiplicity = Counter(row['arena'] for row in candidates)
    accepted, excluded = [], {}
    for row in candidates:
        owner, arena = row.pop('owner'), row.pop('arena')
        group = row['recording_id']
        if owner in protected_owners or arena in protected_arenas:
            excluded[group] = 'Frozen evaluation recorder, vehicle family or linked arena'
        elif arena in known_arenas or multiplicity[arena] > 1:
            excluded[group] = 'Duplicate arena across distinct streams'
        else:
            row.update(split='train', arena_group=arena, recorder_group=owner_groups.get(owner, owner))
            ledger['identities'][group] = [owner, arena]
            accepted.append(row)
    return accepted, excluded


def _collect(source, dest, cards, reference_root=None, min_new_games=1):
    files = _snapshot(source)
    sources, candidates, errors = [], [], Counter()
    seen_streams = set()
    prior_archives = set()
    if reference_root is not None:
        reference, previous = _manifest(reference_root)
        if reference['card_schema_sha256'] != cards.sha256:
            raise ValueError('Reference vehicle-card schema differs from the installed game')
        ledger = _read_identities(reference_root, reference, previous)
        sources.extend(reference['sources'])
        errors.update(previous['excluded'])
        seen_streams = {s['stream_sha256'] for s in sources if 'stream_sha256' in s}
        prior_archives = {s['archive_sha256'] for s in sources if 'archive_sha256' in s}
    for path, expected in files:
        receipt = {}
        try:
            archive = _archive_bytes(path, expected)
            receipt['archive_sha256'] = _digest(archive)
            if receipt['archive_sha256'] in prior_archives:
                continue
            meta, data = read_capture(io.BytesIO(archive))
            group = receipt['stream_sha256'] = _digest(data)
            if group in seen_streams:
                raise ValueError('Duplicate event stream')
            seen_streams.add(group)
            arena, record, ref, _ = stream_reference(meta, data)
            team, slot = ref['owner_slot']
            compact = ref['teams'][team][slot]
            if compact not in cards.rows or cards.rows[compact]['model'] != meta.get('playerVehicleName'):
                raise ValueError('Recorder type differs from installed catalog')
            raw = ref['equipment']['teams'][team][slot]
            model, static, known = cards.owner(compact, raw)
            start = record['evidence']['period_start']
            sequences = [_motion(seg, ctx, start) for seg,ctx in zip(record['segments'], record['context'], strict=True)]
            sequences = [s for s in sequences if s is not None]
            if not sequences:
                raise ValueError('No continuous four-second prediction windows')
            arrays = {k:np.concatenate([s[k] for s in sequences]) for k in sequences[0]}
            arrays['offsets'] = np.array([0, *np.cumsum([len(s['time_s']) for s in sequences])], np.int32)
            arrays.update(owner_model=np.int32(model), owner_static=static, owner_known=known)
            sample = dest/(group+'.npz')
            np.savez_compressed(sample, **arrays)
            candidates.append(dict(recording_id=group, owner=int(meta['dbid']), arena=arena, compact_id=compact,
                                   rows=len(arrays['time_s']), segments=len(sequences), file_sha256=_digest(sample.read_bytes())))
            receipt['status'] = 'decoded'
        except (ReplayError, OSError, ValueError, BadZipFile, KeyError, struct.error, EOFError, RuntimeError) as exc:
            message = str(exc)
            if not isinstance(exc, (ReplayError, ValueError)) or len(message)>120:
                message = type(exc).__name__
            receipt['status'] = message
            errors[message] += 1
        sources.append(receipt)
    if reference_root is None:
        arenas = Counter(row['arena'] for row in candidates)
        excluded = {r['recording_id']:'Duplicate arena across distinct streams'
                    for r in candidates if arenas[r['arena']] > 1}
        rows = [r for r in candidates if r['recording_id'] not in excluded]
        owners = defaultdict(list)
        for row in rows:
            owners[row['owner']].append(row['recording_id'])
        for row in rows:
            row['owner'] = _digest(_json_bytes(['recorder', sorted(owners[row['owner']])]))
            row['arena_group'] = _digest(_json_bytes(['unique-verified-arena',row['recording_id']]))
            del row['arena']
        family = _assigned(rows)
        for row in rows:
            row['recorder_group'] = row.pop('owner')
    else:
        new_rows, excluded = _extend(candidates, reference, ledger)
        if len(new_rows) < min_new_games:
            raise InsufficientNewGames(f'Need {min_new_games} new eligible games; found {len(new_rows)}')
        rows = list(reference['cases']) + new_rows
        family = reference['held_out_model_compact_id']
        for row in reference['cases']:
            group = row['recording_id']
            raw = _sample_bytes(reference_root, group, row['file_sha256'])
            (dest/(group+'.npz')).write_bytes(raw)
    for receipt in sources:
        group = receipt.get('stream_sha256')
        if receipt['status'] == 'decoded' and group in excluded:
            (dest/(group+'.npz')).unlink()
            receipt['status'] = excluded[group]
            errors[receipt['status']] += 1
    rows.sort(key=lambda row:row['recording_id'])
    manifest = dict(format=FORMAT, sources=sources, cases=rows, held_out_model_compact_id=family,
                    card_schema_sha256=cards.sha256, horizon_seconds=HORIZON, cadence_seconds=1,
                    hud_fields=list(HUD_FIELDS), hud_known_channels=[12,23], pixel_available_channels=[24,27],
                    unknown_reserved_channels=[28,47], target='future owner world X/Z displacement in game metres')
    if reference_root is not None:
        manifest['reference_manifest_sha256'] = previous['manifest_sha256']
    _write(dest/'manifest.json', manifest)
    splits = {}
    for split in sorted({r['split'] for r in rows}):
        members = [r for r in rows if r['split'] == split]
        splits[split] = dict(games=len(members), recorders=len({r['recorder_group'] for r in members}),
                             segments=sum(r['segments'] for r in members), windows=sum(r['rows'] for r in members))
    summary = dict(format=FORMAT, source_files_at_start=len(files), accepted=len(rows), excluded=dict(errors),
                   splits=splits, card_schema_sha256=cards.sha256, manifest_sha256=_digest((dest/'manifest.json').read_bytes()),
                   build=cards.schema['build'], genuine_pixel_frames=0, genuine_button_labels=0)
    if reference_root is not None:
        summary['new_train_games'] = len(new_rows)
        ledger['manifest_sha256'] = summary['manifest_sha256']
        _save_identities(dest, ledger)
    _write(dest/'summary.json', summary)
    return summary


def build_dataset(source_dir, game_resources, output_dir, *, reference_dir=None, min_new_games=1):
    """Freeze a fresh private dataset. Each manifest binds the numeric output files and archive bytes."""
    source, out = Path(source_dir).resolve(), Path(output_dir).resolve()
    if not source.is_dir() or out == source or out.is_relative_to(source):
        raise ValueError('Supply a replay source directory and separate output directory')
    if type(min_new_games) != int or min_new_games < 1:
        raise ValueError('Minimum new games must be a positive integer')
    reference = Path(reference_dir).resolve() if reference_dir is not None else None
    if reference is not None and (out == reference or out.is_relative_to(reference)):
        raise ValueError('Choose an expansion output outside the reference dataset')
    if out.exists():
        raise FileExistsError('Choose a new dataset output directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    cards = GarageCards(game_resources)
    if reference is not None:
        prepare_expansion(reference, source)
    with TemporaryDirectory(dir=out.parent) as stage:
        dest = Path(stage)/'dataset'
        dest.mkdir()
        summary = _collect(source, dest, cards, reference, min_new_games)
        dest.rename(out)
    return summary


def _sample_bytes(root, group, expected):
    if len(group)!=64 or any(c not in '0123456789abcdef' for c in group):
        raise ValueError('Invalid recording digest')
    raw = (root/(group+'.npz')).read_bytes()
    if _digest(raw) != expected:
        raise ValueError('Dataset recording verification failed')
    return raw


def load_sequences(output_dir, split):
    """Yield contiguous same-seat sequences. Zero velocity is the stationary target baseline."""
    root = Path(output_dir)
    if split not in {'train', 'validation', 'test', 'family', 'family_reserve'}:
        raise ValueError('Unknown dataset split')
    manifest, _ = _manifest(root)
    for case in manifest['cases']:
        if case['split'] != split:
            continue
        group = case['recording_id']
        raw = _sample_bytes(root, group, case['file_sha256'])
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            arrays = {k:archive[k] for k in archive.files}
        ids = np.full(14, -1, np.int64)
        static = np.zeros((14,24), np.float32)
        known = np.zeros((14,24), bool)
        ids[0], static[0], known[0] = arrays.pop('owner_model'), arrays.pop('owner_static'), arrays.pop('owner_known')
        offsets = arrays.pop('offsets')
        for start, end in zip(offsets[:-1], offsets[1:]):
            data = {k:v[start:end] for k,v in arrays.items()}
            n = int(end-start)
            data.update(model_ids=np.broadcast_to(ids,(n,14)).copy(),
                        static=np.broadcast_to(static,(n,14,24)).copy(),
                        known=np.broadcast_to(known,(n,14,24)).copy(),
                        recording_id=group, recorder_group=case['recorder_group'], arena_group=case['arena_group'])
            yield data


def movement_baselines(sequences):
    """Mean 4s endpoint error in game metres, giving each recording equal weight."""
    games = defaultdict(lambda: [0, 0., 0.])
    for seq in sequences:
        label = seq['target_dxz'][seq['target_valid']]
        prior = seq['velocity_dxz'][seq['target_valid']]
        row = games[seq['recording_id']]
        row[0] += len(label)
        row[1] += float(np.linalg.norm(label, axis=1).sum(dtype=np.float64))
        row[2] += float(np.linalg.norm(label - prior, axis=1).sum(dtype=np.float64))
    games = [row for row in games.values() if row[0]]
    if not games:
        raise ValueError('No valid four-second targets for baseline evaluation')
    return dict(games=len(games), windows=sum(row[0] for row in games),
                stationary_m=math.fsum(row[1]/row[0] for row in games)/len(games),
                constant_velocity_m=math.fsum(row[2]/row[0] for row in games)/len(games))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--game', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference', type=Path, help='Frozen dataset whose evaluation partitions stay fixed')
    parser.add_argument('--min-new-games', type=int, default=1, help='Minimum eligible additions for an expansion')
    args = parser.parse_args()
    print(json.dumps(build_dataset(args.source, args.game, args.output,
                                   reference_dir=args.reference, min_new_games=args.min_new_games), indent=2))
