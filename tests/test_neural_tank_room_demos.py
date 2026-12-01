from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from solbreaker.bot_elo_series import _save
from solbreaker.neural_tank_room_demos import (
    FORMAT, DrivingObserver, _check, _counts, _labels, _schedule, expand_cards, load_room)
from tests.test_neural_tank_room_view import FixtureCards, fixture


class NativeDriveFixture:
    def _active_control_flags(self, seat, now):
        return seat.effective_flags

    def _drive_vehicles(self, vehicles, dt, now):
        for seat in vehicles:
            if seat.alive:
                self._active_control_flags(seat, now)
                x, y, z = seat.pose.position
                seat.pose.position = x + 1, y, z
        return 123


def example():
    original, _ = fixture()
    arena = NativeDriveFixture()
    arena.__dict__.update(vars(original))
    arena.step_count = 0
    arena.vehicles[200] = SimpleNamespace(descriptor=(1002).to_bytes(2,'little'))
    for e in range(100,107):
        arena.vehicles[e].entity_id = e
        arena.vehicles[e].flags = 2
        arena.vehicles[e].effective_flags = 0
    ai = arena.training_bots[100]
    def perceive(due, now):
        if arena.step_count >= 7:
            ai.visible.add(200)
            ai.known[200] = ((0.,0.,0.), now)
        return 678
    director = SimpleNamespace(arena=arena,_perceive=perceive)
    obs = DrivingObserver(director,1,FixtureCards())
    for tick in range(1,14):
        now = arena.started + tick/60
        arena.step_count = tick
        tank = arena.vehicles[100]
        if tick == 7:
            arena.vehicles[101].alive = False
        if tick == 13:
            arena.vehicles[101].alive = True
        assert director._perceive([],now) == 678
        # Chosen after observation and consumed by the same tick's physical drive.
        tank.effective_flags = 9 if tick == 1 else 6
        assert arena._drive_vehicles([arena.vehicles[i] for i in range(100,107)],1/60,now) == 123
        assert '_active_control_flags' not in vars(arena)
    return obs.arrays()


class DrivingDemonstrationTests(unittest.TestCase):
    def test_exact_input_phase_deaths_and_recurrent_resets(self):
        data = example()
        _check(data)
        self.assertEqual(data['tick'].tolist(),[1,7,13])
        np.testing.assert_allclose(data['hud'][:,0,1]*512,[0,6,12])
        self.assertEqual(data['flags'][:,0].tolist(),[9,6,6])
        self.assertEqual(data['actions'][:,0].tolist(),[[2,2],[0,0],[0,0]])
        self.assertEqual(data['alive'][:,1].tolist(),[True,False,True])
        self.assertEqual(data['reset'][:,1].tolist(),[True,False,True])
        self.assertEqual(data['actions'][1,1].tolist(),[-1,-1])
        self.assertFalse(data['label_mask'][1,1].any())
        self.assertFalse(data['hud'][...,24:28].any())

    def test_later_seen_public_card_cannot_leak_into_earlier_frames(self):
        data = example()
        ids, cards, known = expand_cards(data, slice(None))
        self.assertEqual(ids[:,0,7].tolist(),[-1,1,1])
        self.assertFalse(known[0,0,7].any())
        self.assertTrue(known[1,0,7].any())
        self.assertFalse(cards[0,0,7].any())
        self.assertTrue(np.all(ids[1,1]==-1))
        # Inactive HUD consumers have no usable friendly or opposing cards.
        self.assertFalse(known[1,1].any())

    def test_conflicting_keys_are_masked_only_on_the_affected_axis(self):
        flags = np.array([0,1,2,4,8,3,13,15],np.uint8)
        actions, mask = _labels(flags,np.array([False]+[True]*7))
        self.assertEqual(actions.tolist(),[[-1,-1],[2,1],[0,1],[1,0],[1,2],[-1,1],[2,-1],[-1,-1]])
        np.testing.assert_array_equal(mask,actions!=-1)

    def test_sides_match_the_same_openings_and_splits_are_separate(self):
        cases = _schedule(('a','b'),('c',),('d',),19)
        self.assertEqual([c['split'] for c in cases],['train']*8+['validation']*2+['test']*2)
        for left,right in zip(cases[::2], cases[1::2]):
            self.assertEqual(dict(left,side=2),right)
        with self.assertRaises(ValueError):
            _schedule(('a',),('b',),('a',),19)

    def test_reader_rejects_moved_receipt_or_corrupt_archive(self):
        data=example()
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            plan=dict(format=FORMAT,cases=[dict(split='train',side=2)],card_schema_sha256=FixtureCards.sha256)
            _save(out/'plan.json',plan)
            archive=out/'room-00000.npz'
            np.savez_compressed(archive,**data)
            receipt=dict(plan_sha256=sha256((out/'plan.json').read_bytes()).hexdigest(),
                         case=plan['cases'][0],card_schema_sha256=FixtureCards.sha256,
                         trajectory_sha256=sha256(archive.read_bytes()).hexdigest(),counts=_counts(data))
            _save(out/'room-00000.json',receipt)
            loaded,smoke=load_room(out,0)
            self.assertEqual(loaded,receipt)
            np.testing.assert_array_equal(smoke['actions'],data['actions'])
            _save(out/'plan.json',dict(plan,marker='different origin'))
            with self.assertRaisesRegex(ValueError,'frozen plan'):
                load_room(out,0)
            _save(out/'plan.json',plan)
            archive.write_bytes(archive.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'trajectory'):
                load_room(out,0)
