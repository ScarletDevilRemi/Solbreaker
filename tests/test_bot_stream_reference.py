"""Independent, synthetic 11.22 Encounter recordings without a final scorecard."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import zipfile

from solbreaker.battle import pb_blob, pb_int
from solbreaker.bot_demonstrations import PACKAGED_VERSION, VERSION, _parse, iter_records
from solbreaker.bot_position_policy import PositionPolicy, WIDTH
from solbreaker.bot_replay_loadouts import recorded_equipment, resolve_slot
from solbreaker.bot_replay_spawns import countdown_observations
from solbreaker.bot_stream_reference import independent_references, main, stream_reference
from solbreaker.mercury import packed_blob
from solbreaker.replay_inspector import MAGIC, ReplayError
from tests.test_bot_demonstrations import blob, period, position, record, update
from tests.test_bot_replay_loadouts import vehicle


def descriptor(eid):
    return struct.pack('<H', eid + 1000) + bytes(13)


def member(eid, *, account=None, raw=None):
    return (pb_int(1, eid) + pb_blob(2, descriptor(eid) if raw is None else raw) + pb_int(4, 1 if eid < 107 else 2)
            + pb_int(7, 70000 + eid if account is None else account))


def announce(entries):
    rows = b''.join(pb_blob(1, row) for row in entries)
    return update(50, 48, b'\1' + packed_blob(pb_blob(1, rows)))


def name(eid):
    return f'SyntheticMember{eid}'.encode()


def recording(*, arena=111, owner=100, version=PACKAGED_VERSION, rows=(), entries=None, skip=(),
              end=10, final_fields=b'', descriptors=None):
    meta = dict(version=version, arenaUniqueId=str(arena), arenaBonusType=1, mapId=4,
                mapName='sample', playerName=name(owner).decode(), dbid=70000+owner,
                vehicleCompDescriptor=1000+owner)
    base = blob(name(owner)) + struct.pack('<QI', arena, 4)
    cell = struct.pack('<BI', 1 if owner < 107 else 2, owner)
    ids = range(100, 114)
    raw = {eid:descriptor(eid) for eid in ids}
    raw.update(descriptors or {})
    if entries is None:
        entries = [member(eid, raw=raw[eid]) for eid in ids]
    records = [(0, 0, struct.pack('<IHI', 50, 1, len(base)) + base),
               (1, .1, bytes(36) + struct.pack('<I', len(cell)) + cell),
               (8, .2, period(1)), (8, .3, announce(entries))]
    for eid in ids:
        if eid not in skip:
            records.append((5, .4, vehicle(eid, name(eid), 1 if eid < 107 else 2, raw[eid])))
    finish = update(50, 48, b'\3' + packed_blob(pb_blob(3, pb_int(1,4)+final_fields)))
    records.extend([(8, 1, period(2)), (10, 2.75, position(owner, 1, 2)), (8, 3, period(3)),
                    (10, 3.25, position(owner, 2, 2)), (8, end, finish), *rows])
    header = struct.pack('<III', MAGIC, 0, 0) + b'\0' + blob(version.encode()) + b'\0'
    return meta, header + b''.join(record(*row) for row in sorted(records, key=lambda row:row[1]))


def archive(path, sample):
    meta, stream = sample
    with zipfile.ZipFile(path, 'w') as out:
        out.writestr('meta.json', json.dumps(meta))
        out.writestr('data.wotreplay', stream)
    return path


def hp(at, eid, value):
    return 7, at, update(eid, 3, struct.pack('<h', value))


def attribution(at, eid, remaining, source=100):
    return 8, at, update(eid, 1, struct.pack('<hIB', remaining, source, 0))


class StreamReferenceTests(unittest.TestCase):
    def test_packaged_module_suffix_requires_corroboration_and_known_size(self):
        # Retain nonzero module bytes, including independent chassis/gun words.
        core = descriptor(100)[:2] + struct.pack('<6HB', 5, 13, 0, 7, 17, 31, 0)
        padded = core + bytes(5)
        bad = {102:descriptor(102)+bytes(6), 103:descriptor(103)+bytes(4)+b'X',
               104:descriptor(104)[:-1]+b'X'+bytes(5)}
        raws = {100:padded, **bad}
        _, _, ref, _ = stream_reference(*recording(descriptors=raws))
        eq = ref['equipment']
        self.assertEqual(eq['teams'][1][:5], [core, descriptor(101), None, None, None])
        self.assertEqual(eq['descriptor_evidence'][1][:5],
                         ['corroborated_packaged_20_zero_extension', 'corroborated_15_bytes',
                          *(['unsupported_packaged_descriptor']*3)])
        different = core[:12]+bytes([41])+core[13:]+bytes(5)
        announced = [member(100, raw=different), *map(member, range(101,114))]
        for opts, expected in ((dict(entries=announced), 'conflicting_roster_descriptor'),
                               (dict(rows=[(8, 5, announce(announced))]), 'conflicting_roster_descriptor'),
                               (dict(rows=[(5, 5, vehicle(100, name(100), 1, different))]),
                                'missing_or_conflicting_vehicle_creation')):
            with self.subTest(reason=expected):
                _, _, ref, _ = stream_reference(*recording(descriptors={100:padded}, **opts))
                self.assertIsNone(ref['equipment']['teams'][1][0])
                self.assertEqual(ref['equipment']['descriptor_evidence'][1][0], expected)
        _, _, apple, _ = stream_reference(*recording(version=VERSION, descriptors={100:padded}))
        self.assertEqual(apple['equipment']['teams'][1][0], padded)
        self.assertNotIn('descriptor_evidence', apple['equipment'])
        installed = SimpleNamespace(descriptor=core, gun=SimpleNamespace(ident=31), health=123,
                                    weapon=SimpleNamespace(shells=[SimpleNamespace(damage=25.)]))
        for raw, status in ((eq['teams'][1][0], 'verified'), (apple['equipment']['teams'][1][0], 'stock_unknown_descriptor')):
            selected, _, info = resolve_slot(None, installed, raw)
            self.assertIs(selected, installed)
            self.assertEqual(info['modules'], status)

    def test_observed_damage_excludes_other_attackers_friendlies_and_unmatched_events(self):
        rows = [hp(4, 107, 75), attribution(4.02, 107, 75),
                hp(4.1, 108, 65), attribution(4.11, 108, 65, 101),
                hp(4.2, 102, 55), attribution(4.21, 102, 55),
                hp(4.3, 107, 50), attribution(4.6, 107, 50),
                hp(5, 107, 45), attribution(5.01, 107, 44),
                attribution(5.1, 109, 90), hp(6, 107, -12), attribution(6.01, 107, -12),
                hp(6.5, 110, 100), attribution(6.51, 110, 100),
                (8, 7, update(100, 0, b'\1')),
                (8, 7.01, update(50, 29, struct.pack('<II29x', 100, 123))),
                (8, 7.5, update(50, 20, struct.pack('<I12x', 123))),
                (8, 8, update(50, 29, struct.pack('<II29x', 100, 124)))]
        meta, stream = recording(rows=rows)
        arena, moves, ref, obs = stream_reference(meta, stream)
        self.assertEqual(arena, 111)
        self.assertEqual(moves['id'], sha256(stream).hexdigest())
        self.assertEqual((obs['visible_damage'], obs['visible_damage_events'], obs['unmatched_attributions']),
                         (70, 2, 3))
        self.assertEqual((obs['confirmed_shots'], obs['period_seconds']), (1, 7.))
        self.assertEqual(ref['owner_slot'], [1, 0])
        self.assertEqual(ref['teams'][2], list(range(1107, 1114)))
        self.assertEqual(ref['equipment']['teams'][1][0], descriptor(100))
        self.assertEqual(ref['countdown'][1][0], (.25, 1., 2.))
        report = json.dumps([moves, obs])
        self.assertNotIn(name(100).decode(), report)
        self.assertNotIn(str(meta['dbid']), report)

    def test_damage_cannot_cross_period_or_visibility_boundaries(self):
        rows = [hp(.7, 107, 90), attribution(.71, 107, 90),
                hp(2.96, 107, 60), attribution(3.02, 107, 60),
                (4, 4, struct.pack('<I', 108)),
                hp(4.2, 108, 80), hp(4.3, 108, 50), attribution(4.31, 108, 50),
                (5, 5, vehicle(108, name(108), 2, descriptor(108))),
                hp(5.1, 108, 55), attribution(5.11, 108, 55),
                hp(10.2, 108, 0), attribution(10.21, 108, 0)]
        *_, obs = stream_reference(*recording(rows=rows))
        self.assertEqual((obs['visible_damage'], obs['visible_damage_events']), (45, 1))
        self.assertEqual(obs['unmatched_attributions'], 2)

    def test_recorder_outcome_requires_an_explicit_unambiguous_finish(self):
        def terminal(winner, reason, at=10):
            return 8, at, update(50, 4, struct.pack('<bB',winner,reason))
        fields = pb_int(5,2) + pb_int(6,1)
        for winner, reason in ((2,1),(0,3),(1,2)):
            _, _, _, obs = stream_reference(*recording(owner=113, rows=[terminal(winner,reason)],
                                                       final_fields=pb_int(5,winner)+pb_int(6,reason)))
            self.assertEqual(obs['outcome'], dict(won=winner==2, draw=winner==0, finish_reason_code=reason))
        for evidence in (b'', fields):
            self.assertIsNone(stream_reference(*recording(final_fields=evidence))[-1]['outcome'])
        for rows, final in (([terminal(1,1)],fields), ([terminal(2,2)],fields),
                            ([terminal(2,1,9.99)],fields), ([terminal(-1,1)],b''),
                            ([terminal(2,1),terminal(2,1)],fields), ([terminal(2,1)],fields+pb_int(6,1))):
            with self.subTest(terminal=rows, period=final), self.assertRaises(ReplayError):
                stream_reference(*recording(rows=rows,final_fields=final))

    def test_initial_roster_fields_and_cross_checks_fail_closed(self):
        valid = [member(eid) for eid in range(100,114)]
        no_account = pb_int(1,101)+pb_int(4,1)+pb_blob(2,descriptor(101))
        for entries in (valid[:-1], [*valid[:-1], valid[0]], [member(100)+pb_int(1,100), *valid[1:]],
                        [member(100)+pb_int(4,2), *valid[1:]], [valid[0],no_account,*valid[2:]],
                        [*valid[:5],member(105,account=70107),*valid[6:]]):
            with self.subTest(size=len(entries)), self.assertRaises((ValueError, ReplayError)):
                stream_reference(*recording(entries=entries))
        meta, data = recording()
        for changed in (dict(dbid=123), dict(vehicleCompDescriptor=1155), dict(mapId=8),
                        dict(arenaUniqueId='1234'), dict(arenaBonusType=2), dict(playerName='Another recorder')):
            with self.subTest(metadata=changed), self.assertRaises((ValueError, ReplayError)):
                stream_reference(dict(meta, **changed), data)
        mismatch = pb_int(1,107)+pb_blob(2,descriptor(108))+pb_int(4,2)+pb_int(7,70107)
        with self.assertRaises((ValueError, ReplayError)):
            stream_reference(*recording(entries=[*valid[:7], mismatch, *valid[8:]]))
        with self.assertRaises((ValueError, ReplayError)):
            stream_reference(*recording(rows=[(8, 5, announce([*valid[:7], mismatch, *valid[8:]]))]))
        with self.assertRaises((ValueError, ReplayError)):
            stream_reference(*recording(skip=(113,)))
        # Source streams may carry a zero public account ID for several other seats.
        _, _, ref, _ = stream_reference(*recording(entries=[
            member(100), member(101,account=0), member(102,account=0), *valid[3:]]))
        self.assertEqual(ref['owner_slot'], [1, 0])
        for substream in (data[:-1], data + record(8, 11., b'\0'), data + record(4, 11., b'\1')):
            with self.subTest(size=len(substream)), self.assertRaises((ValueError, ReplayError)):
                stream_reference(meta, substream)

    def test_packaged_version_is_explicit_for_existing_readers(self):
        meta, stream = recording()
        public = {eid:(1 if eid<107 else 2,1000+eid) for eid in range(100,114)}
        calls = [lambda **opts:list(iter_records(stream, **opts)), lambda **opts:_parse(meta,stream,**opts),
                 lambda **opts:recorded_equipment(meta,stream,public,{'owner_slot':[1,0]},**opts),
                 lambda **opts:countdown_observations(meta,stream,public,{'owner_slot':[1,0]},**opts)]
        for call in calls:
            with self.assertRaises(ReplayError):
                call()
            self.assertTrue(call(version=PACKAGED_VERSION))
        with self.assertRaisesRegex(ReplayError, 'version'):
            stream_reference(dict(meta, version=VERSION), stream)
        with self.assertRaises(ReplayError):
            stream_reference(*recording(version='11.23.0'))
        self.assertEqual(stream_reference(*recording(version=VERSION))[-1]['visible_damage'], 0)

    def test_alternate_views_and_original_split_completeness(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = recording(version=VERSION)
            old = archive(root/'original', original)
            other = archive(root/'other', recording(arena=222))
            alt_old = archive(root/'alternate-original', recording(arena=111,owner=113))
            alt_new = archive(root/'alternate-independent', recording(arena=222,owner=113))
            group = sha256(original[1]).hexdigest()
            split = dict(train=[group],tune=[],test=[])
            record, _, _ = next(independent_references([old], split, [other]))
            self.assertNotEqual(record['id'], group)
            for sources, partition, external in (([old],split,[old]),([old],split,[alt_old]),
                    ([old],split,[other,other]), ([old],split,[other,alt_new]),([],split,[other]),
                    ([old],dict(train=[group,'missing'],tune=[],test=[]),[other])):
                with self.subTest(external=[p.name for p in external]), self.assertRaises(ValueError):
                    list(independent_references(sources,partition,external))

    def test_independent_cli_reports_separate_partition_and_no_instance_identifiers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_capture = recording(version=VERSION)
            motion = [(10, 3.5+i*.25, position(113, 2.5+i*.5, 2.)) for i in range(145)]
            new_capture = recording(arena=777,owner=113,rows=motion,end=41)
            old = archive(root/'private-local-old.wotbreplay', old_capture)
            new = archive(root/'private-external-new.wotbreplay', new_capture)
            sources, external, split, model, out = [root/p for p in ('original.json','external.json','split.json','model.json','out.json')]
            sources.write_text(json.dumps([str(old)]))
            external.write_text(json.dumps([str(new)]))
            split.write_text(json.dumps({'split':{'train':[sha256(old_capture[1]).hexdigest()],'tune':[],'test':[]}}))
            PositionPolicy([0.]*WIDTH).save(model)
            receipt = root/'position-report.json'
            proof = dict(model_sha256=sha256(model.read_bytes()).hexdigest(),
                         input_sha256={'split_report':sha256(split.read_bytes()).hexdigest()})
            receipt.write_text(json.dumps(proof))
            args = ['--inputs',str(sources),'--independent-inputs',str(external),'--report',str(split),
                    '--position-policy',str(model),'--position-report',str(receipt),'--game',str(root),'--output']
            spec = SimpleNamespace(map_id=4, bounds=(-200.,-200.,200.,200.),
                                   team_spawns=(((0.,-40.),),((0.,40.),)), capture_point=SimpleNamespace(position=(10.,0.,20.)))
            with patch('solbreaker.resource_source.resolve_resource_root',return_value=root), patch(
                    'solbreaker.bot_position_agreement.load_map_spec',return_value=spec), patch(
                    'solbreaker.bot_position_agreement.MapTerrain',return_value=SimpleNamespace(height=lambda x,z:0.)), redirect_stdout(StringIO()):
                self.assertEqual(main([*args,str(out)]), 0)
                alias = root/'second-name'
                alias.hardlink_to(new)
                for target in (old,new,model,sources,external,split,receipt,alias):
                    with self.subTest(output=target.name), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                        main([*args,str(target)])
                spec.map_id = 8
                with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                    main([*args,str(out)])
                self.assertIn('map identity',err.getvalue())
                spec.map_id = 4
                for bad in ({**proof,'model_sha256':'wrong'}, {**proof,'input_sha256':{'split_report':'wrong'}}):
                    receipt.write_text(json.dumps(bad))
                    with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                        main([*args,str(out)])
                    self.assertIn('training receipt',err.getvalue().lower())
            report = json.loads(out.read_bytes())
            self.assertEqual(report['matches'][0]['partition'], 'independent')
            self.assertGreater(report['summary']['independent']['windows'], 0)
            self.assertAlmostEqual(report['summary']['independent']['mean_match_error_m']['constant_velocity'], 0.)
            self.assertEqual(report['observed'][0]['group'], sha256(new_capture[1]).hexdigest())
            self.assertEqual(report['model_sha256'], sha256(model.read_bytes()).hexdigest())
            self.assertEqual(report['split_report_sha256'], sha256(split.read_bytes()).hexdigest())
            self.assertEqual(report['training_receipt_sha256'], sha256(json.dumps(proof).encode()).hexdigest())
            self.assertNotIn(str(root), out.read_text())
            self.assertNotIn(name(113).decode(), out.read_text())
