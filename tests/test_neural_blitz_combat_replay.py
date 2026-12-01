import gzip
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from solbreaker import neural_blitz_combat_replay as replay


def fixture():
    tanks, ai, spawns, entries = {}, {}, {}, []
    for i in range(14):
        team, slot = 1+i//7, i%7
        eid = 200+i
        tanks[eid] = NS(entity_id=eid, team=team, pose=NS(position=(eid,3,4), yaw=.4),
                        gun=NS(yaw=.15, pitch=.05), health=100, alive=True, shots=0)
        ai[eid] = NS(visible=set(), known={})
        spawns[eid] = team, slot
        entries.append(dict(team=team, slot=slot, vehicle='toy', nation='test', max_hp=100, tier=10))
    calls = []
    def submit(tank, now):
        tank.shots += 1
        return 99
    arena = NS(spawn_slots=spawns, vehicles=tanks, training_bots=ai,
               step_count=0, STEP=1/60, started=20., finished_at=0.,
               map_spec=NS(bounds=(-50,-50,50,50)), terrain=NS(height=lambda x,z: x+z),
               base_capture=NS(point=NS(position=(0,0,0),radius=8), view=lambda: ((0,0),False)),
               _fire_vehicle=submit, drain_events=lambda: ('original',), emit=lambda *a,**k:calls.append((a,k)))
    director = NS(arena=arena,_perceive=lambda due,now:None)
    recorder = replay._Recorder(1)
    recorder.start(director, entries)
    return recorder, director, arena, calls


class CombatReplayTests(unittest.TestCase):
    def test_separate_viewpoints_expiry_dead_observers_and_hidden_events(self):
        rec, director, arena, calls = fixture()
        a = arena.training_bots[200]
        a.visible.add(207)
        a.known[207] = ((15,3,4),20.05)
        a.known[208] = ((90,9,2),20.05)  # shared information only
        director._perceive([200],20.05)
        arena.vehicles[207].pose.position = (42,6,99)
        arena.step_count=6
        self.assertEqual(arena.drain_events(),('original',))
        self.assertEqual(len(rec.frames[0][-1]['actors']),8)
        self.assertEqual(rec.frames[0][-1]['actors'][-1][1:4],[15,3,4])
        self.assertEqual(len(rec.frames[1][-1]['actors']),7)
        arena.emit('shot',207,shot=99,at=20.1,secret=[1,2,3])
        self.assertEqual(rec.events[0][-1],dict(t=.1,kind='shot',actor_id=207,shot_id=99))
        self.assertEqual(rec.events[1],[])
        arena.emit('impact',208,200,applied_damage=4,shot=101,point=[1,4,7])
        self.assertEqual(rec.events[0][-1],dict(t=.1,kind='impact',actor_id=None,target_id=200,damage=4))
        arena.emit('health',200,208,health=10)
        self.assertTrue(all(row.get('target_id')!=208 for seat in rec.events for row in seat))
        self.assertEqual(len(calls),3)
        arena.vehicles[200].alive=False
        arena.step_count=12
        arena.drain_events()
        self.assertEqual(len(rec.frames[0][-1]['actors']),7)
        a.visible.clear()
        director._perceive([200],20.2)
        arena.vehicles[200].alive=True
        arena.step_count=18
        arena.drain_events()
        self.assertEqual(len(rec.frames[0][-1]['actors']),7)

    def test_seven_complete_streams_decisions_and_exact_per_seat_native_counts(self):
        rec, _, arena, calls = fixture()
        arena.step_count=6
        self.assertEqual(arena._fire_vehicle(arena.vehicles[203],20.1),99)
        arena.emit('shot',203,shot=3,at=20.1)
        arena.drain_events()
        row=dict(ticks=6,seconds=.1,arm='scratch',combat_activity={'1':{'accepted_submissions':1}})
        slots=[dict(shots=int(i==3)) for i in range(7)]
        receipt=dict(native=dict(slots={'1':slots}))
        traj=dict(timestamps=np.array([0.]), mask=np.zeros((1,7,8),bool), alive=np.ones((1,7),bool),
                  actions=np.zeros((1,7),int))
        traj['mask'][:,:,0]=True
        with TemporaryDirectory() as tmp:
            output=Path(tmp)
            files=rec.finish(output,row,receipt,traj)
            self.assertEqual(set(files),set(replay.SEATS))
            s=json.loads(gzip.decompress((output/replay.SEATS[3]).read_bytes()))
            self.assertEqual([f['t'] for f in s['frames']],[0.,.1])
            self.assertEqual(s['decisions'],[dict(t=0.,action=0,alive=True,visible_slots=[])])
            self.assertEqual([e['kind'] for e in s['events']],['accepted_submission','shot'])
            traj['actions'][0,3]=1
            with self.assertRaisesRegex(ValueError,'outside personal visibility'):
                rec.finish(output,row,receipt,traj)
            traj['actions'][0,3]=0
            slots[3]['shots']=2
            with self.assertRaisesRegex(ValueError,'vehicle scorecard'):
                rec.finish(output,row,receipt,traj)

    def test_requires_prespecified_sealed_arm_before_game(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'eval').mkdir()
            (root/'game').mkdir()
            (root/'eval'/'plan.json').write_text(json.dumps(dict(format=replay.EVAL_FORMAT,
                opponent='stock',greedy_neural=True,arms=['stock'],cases=[{'map':'fort'}])))
            with patch.object(replay,'resolve_resource_root',side_effect=Path):
                for arm,idx in [('scratch',0),('stock',-1),('stock',1)]:
                    with self.assertRaisesRegex(ValueError,'case index'):
                        replay._record(root/'eval',root/'out',arm=arm,case_index=idx,game=root/'game')
            self.assertFalse((root/'out').exists())

    def test_resume_rechecks_seat_files_and_sealed_verification_before_reuse(self):
        from tests.test_neural_blitz_combat_eval import receipt
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            game, src, out = root/'game', root/'evaluation', root/'replay'
            for directory in (game, src, out):
                directory.mkdir()
            case = {'map':'fort', 'seed':500000001, 'lineup':0,'candidate_side':1}
            plan = dict(format=replay.EVAL_FORMAT, opponent='stock', greedy_neural=True,
                        arms=['stock'], cases=[case], models={})
            pin = replay._digest(plan)
            row = receipt('stock', case, 0, 'timeout', pin=pin)
            selection = dict(format=replay.FORMAT, case_index=0, arm='stock', case=case,
                             policy_sha256=None, protocol_sha256=pin, receipt_sha256=row['receipt_sha256'])
            files = {}
            for name in replay.SEATS:
                raw = name.encode()
                (out/name).write_bytes(raw)
                files[name] = sha256(raw).hexdigest()
            verification = {k:row[k] for k in replay.VERIFICATION_FIELDS}
            manifest = dict(selection, files=files, verification=verification)
            for path, data in ((src/'plan.json',plan),(src/'room-0000.json',row),
                               (out/'selection.json',selection),(out/'manifest.json',manifest)):
                path.write_text(json.dumps(data))
            def resume():
                return replay._record(src,out,arm='stock',case_index=0,game=game)
            with (patch.object(replay,'resolve_resource_root',side_effect=Path),
                  patch.object(replay,'_worker_environment',return_value=nullcontext()),
                  patch.object(replay,'_play',side_effect=AssertionError('unexpected new native room'))):
                self.assertEqual(resume(),manifest)
                (out/'manifest.json').write_text(json.dumps(dict(manifest,verification=dict(verification,ticks=1))))
                with self.assertRaisesRegex(ValueError,'changed'):
                    resume()
                (out/'manifest.json').write_text(json.dumps(manifest))
                (out/replay.SEATS[6]).write_bytes(b'broken')
                with self.assertRaisesRegex(ValueError,'changed'):
                    resume()
