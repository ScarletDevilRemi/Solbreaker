import json
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree.ElementTree import fromstring

import numpy as np

from solbreaker import neural_tank_replays as data
from tests.test_bot_demonstrations import position
from tests.test_bot_stream_reference import archive, member, recording


class ReplayTankTests(unittest.TestCase):
    def test_past_interpolation_is_independent_of_every_later_observation(self):
        # Neither t-1 nor t-4 coincides with a recorded pose. Both interpolation
        # brackets land before (or at) this actual decision, despite irregular cadence.
        time = np.arange(0, 15., .31)
        path = np.stack([time, time*time*.1, time], axis=1)
        original = data._motion(path, [None]*len(time), 0)
        t = time[np.searchsorted(time,4.)]
        changed = path.copy()
        changed[time>t, 1:] = 0.
        changed = data._motion(changed, [None]*len(time), 0)
        np.testing.assert_array_equal(original['hud'][0], changed['hud'][0])
        np.testing.assert_array_equal(original['velocity_dxz'][0], changed['velocity_dxz'][0])
        self.assertFalse(np.array_equal(original['target_dxz'][0], changed['target_dxz'][0]))

    def test_only_past_inputs_and_completed_motion_in_one_lifetime(self):
        time = np.arange(0, 12.25, .25)
        path = np.stack([time, 2*time, time], axis=1)
        context = [None]*len(path)
        context[16] = [9., 6., None, None, 0]
        a = data._motion(path, context, 0)
        changed = path.copy()
        changed[time > 4, 1] = 8.
        b = data._motion(changed, context, 0)
        np.testing.assert_array_equal(a['hud'][0], b['hud'][0])
        np.testing.assert_array_equal(a['velocity_dxz'][0], [8, 4])
        np.testing.assert_array_equal(a['target_dxz'][0], [8, 4])
        np.testing.assert_array_equal(b['target_dxz'][0], [0, 4])
        self.assertTrue(a['hud_known'][0, 11])  # zero reported allies within 75m is known
        self.assertFalse(a['hud_known'][0, 9])
        self.assertFalse(a['hud'][0, 24:28].any())  # no visual input
        self.assertIsNone(data._motion(path[:21], context[:21], 0))
        with self.assertRaisesRegex(ValueError, 'continuous'):
            data._motion(np.vstack([path[:21], path[28:]]), context[:21]+context[28:], 0)
        stopped = path.copy()
        stopped[:, 1:] = 0
        hold = data._motion(stopped, context, 0)
        self.assertTrue(hold['target_valid'].all())
        self.assertFalse(hold['target_dxz'].any())

    def test_nominal_primary_keys_and_declared_zero(self):
        xml = fromstring('<hull><primaryArmor>b a c</primaryArmor><armor>'
                         '<a>30</a><b><value>12.5</value></b><c>0</c></armor></hull>')
        self.assertEqual(data._armor(xml), [12.5,30,0])
        xml.remove(xml.find('armor'))
        self.assertIsNone(data._armor(xml))

    def test_baselines_are_equal_recording_weight(self):
        def seq(group, errors):
            target = np.array([[e,0] for e in errors], np.float32)
            return dict(recording_id=group, target_dxz=target, target_valid=np.ones(len(target), bool),
                        velocity_dxz=2*target)
        metrics = data.movement_baselines([seq('a',[1]), seq('a',[1, 1]), seq('b',[9])])
        self.assertEqual(metrics, dict(games=2,windows=4,stationary_m=5.,constant_velocity_m=5.))

    def test_immutable_snapshot_recorder_splits_and_numeric_file_binding(self):
        class Cards:
            schema = {'build':'synthetic'}
            sha256 = '1'*64
            rows = {1100+i:{'model':'fixture'+str(i)} for i in range(8)}

            @staticmethod
            def owner(compact, raw):
                self.assertEqual(int.from_bytes(raw[:2], 'little'), compact)
                return compact-1100, np.ones(24, np.float32), np.ones(24, bool)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dest = root/'incoming', root/'frozen'
            src.mkdir()
            for n, (arena_id, owner) in enumerate([(1000,100), (1001,101), (1002,102), (1003,103),
                                                    (1004,104), (1005,104), (1006,105), (1006,106)]):
                rows = [(10, 3.5+i*.25, position(owner, i*.5, 1)) for i in range(62)]
                meta, stream = recording(arena=arena_id, owner=owner, rows=rows, end=21)
                meta['playerVehicleName'] = Cards.rows[1000+owner]['model']
                archive(src/f'input{n}.wotbreplay', (meta,stream))
            shutil.copyfile(src/'input0.wotbreplay',src/'duplicate.wotbreplay')
            with patch.object(data, 'GarageCards', return_value=Cards()):
                summary = data.build_dataset(src, root/'fake-game', dest)
                with self.assertRaises(FileExistsError):
                    data.build_dataset(src, root/'fake-game', dest)
            self.assertEqual(summary['accepted'], 6)
            self.assertEqual(summary['excluded']['Duplicate arena across distinct streams'], 2)
            self.assertEqual(summary['excluded']['Duplicate event stream'], 1)
            self.assertEqual(len(list(src.glob('*.wotbreplay'))), 9)
            manifest = json.loads((dest/'manifest.json').read_bytes())
            self.assertFalse('SyntheticMember' in json.dumps(manifest))
            held = {r['compact_id'] for r in manifest['cases'] if r['split']=='family'}
            train = [r for r in manifest['cases'] if r['split']=='train']
            self.assertTrue(held.isdisjoint(r['compact_id'] for r in train))
            groups = {r['recorder_group'] for r in train}
            self.assertTrue(groups.isdisjoint(r['recorder_group'] for r in manifest['cases'] if r['split']!='train'))
            seq = next(data.load_sequences(dest, 'train'))
            self.assertEqual(seq['model_ids'].shape, (len(seq['hud']),14))
            self.assertEqual(seq['known'].shape[1:], (14,24))
            self.assertTrue((seq['model_ids'][:,1:] == -1).all())
            self.assertFalse(seq['known'][:,1:].any())
            self.assertFalse('rgb' in seq)
            (dest/(train[0]['recording_id']+'.npz')).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'verification'):
                list(data.load_sequences(dest, 'train'))

    def test_pinned_expansion_quarantines_held_authors_alternate_povs_and_family(self):
        class Cards:
            schema = {'build':'synthetic'}
            sha256 = '1'*64
            rows = {1100+i:{'model':'fixture'+str(i)} for i in range(14)}
            def owner(self, compact, raw):
                return compact-1100, np.ones(24,np.float32), np.ones(24,bool)

        def put(src, arena_id, seat, author):
            entries = [member(eid, account=900000+author if eid==seat else None) for eid in range(100,114)]
            poses = [(10,3.5+i*.25,position(seat,i*.5,1)) for i in range(55)]
            meta,stream = recording(arena=arena_id,owner=seat,entries=entries,rows=poses,end=20)
            meta.update(playerVehicleName=Cards.rows[1000+seat]['model'], dbid=900000+author)
            archive(src/f'{arena_id}-{seat}.wotbreplay', (meta,stream))
            return sha256(stream).hexdigest()

        with TemporaryDirectory() as tmp, patch.object(data,'GarageCards',return_value=Cards()):
            root=Path(tmp)
            orig, more, ref = root/'original',root/'additions',root/'ref'
            orig.mkdir(); more.mkdir()
            for seat in range(100,106):
                put(orig,1000+seat,seat,seat)
            base=data.build_dataset(orig,'synthetic',ref)
            raw_manifest=(ref/'manifest.json').read_bytes()
            cases=json.loads(raw_manifest)['cases']
            train=next(r for r in cases if r['split']=='train')
            validate=next(r for r in cases if r['split']=='validation')
            family=next(r for r in cases if r['split']=='family')
            with self.assertRaisesRegex(ValueError,'original archive'):
                data.prepare_expansion(ref,more)
            sidecar=data.prepare_expansion(ref,orig)
            self.assertEqual(sidecar.stat().st_mode&0o777,0o600)
            self.assertEqual(raw_manifest, (ref/'manifest.json').read_bytes())
            train_seat=train['compact_id']-1000
            held_seat=validate['compact_id']-1000
            same_train=put(more,2000,train_seat,train_seat)
            new_train=put(more,2001,108,108)
            put(more,2002,held_seat,held_seat)
            put(more,1000+held_seat,109,109)  # same held arena, different author and bytes
            put(more,2003,109,109)  # that author's other game must also stay out
            put(more,2004,family['compact_id']-1000,35000)  # unseen recorder, frozen model
            with self.assertRaises(data.InsufficientNewGames):
                data.build_dataset(more,'synthetic',root/'too-early',reference_dir=ref,min_new_games=3)
            self.assertFalse((root/'too-early').exists())
            next_root=root/'expanded'
            summary=data.build_dataset(more,'synthetic',next_root,reference_dir=ref,min_new_games=2)
            self.assertEqual(summary['new_train_games'],2)
            doc=json.loads((next_root/'manifest.json').read_bytes())
            self.assertEqual(doc['reference_manifest_sha256'],base['manifest_sha256'])
            new={r['recording_id']:r for r in doc['cases']}
            for case in cases:
                group=case['recording_id']
                self.assertEqual(new[group],case)
                self.assertEqual((ref/(group+'.npz')).read_bytes(),(next_root/(group+'.npz')).read_bytes())
            self.assertEqual(set(new)-{r['recording_id'] for r in cases},{same_train,new_train})
            self.assertEqual(new[same_train]['recorder_group'],train['recorder_group'])
            newer=root/'later'; newer.mkdir()
            later_train=put(newer,3001,108,108)
            put(newer,3002,109,109)  # previous quarantine survives without the original inputs
            final=root/'final'
            data.build_dataset(newer,'synthetic',final,reference_dir=next_root,min_new_games=1)
            chained={r['recording_id']:r for r in json.loads((final/'manifest.json').read_bytes())['cases']}
            self.assertEqual(set(chained)-set(new),{later_train})
            self.assertEqual(chained[later_train]['recorder_group'],new[new_train]['recorder_group'])
            self.assertEqual(raw_manifest, (ref/'manifest.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
