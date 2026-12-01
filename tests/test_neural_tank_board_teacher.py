from pathlib import Path
from hashlib import sha256
from dataclasses import replace
from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from solbreaker.neural_aim_lesson import COLS, ROWS, _tiles
from solbreaker.neural_tank_board_teacher import BoardTeacher, Frame, clear_patch, disk_coverage, run


HALF = ('.......','.CCC...','.CCC...','.......','.......')
FULL = ('.......','.CCC...','.CCC...','.CCC...','.......')


def begin(panel):
    obj = BoardTeacher()
    decision = obj.step(Frame(0,panel,False,begin=True))
    assert decision.edge=='zoom_in'
    return obj


class BoardLessonTests(unittest.TestCase):
    def test_maximum_filled_rectangle_stays_out_of_holes_background_and_unknowns(self):
        ring=('CCCCCCC','CCCCCCC','CCCXCCC','CCCCCCC','CCCCCCC')
        rect=clear_patch(ring)
        self.assertEqual(rect.area,15)
        self.assertFalse(rect.contains(2,3))
        self.assertEqual(rect.center,(2,1))
        for bad in ('.......','XXXXXXX','???????'):
            panel=(bad,)*5
            self.assertIsNone(clear_patch(panel))
            decision=begin(panel).step(Frame(100,panel,True,True,(2,3),1))
            self.assertEqual((decision.edge,decision.button_label),('abstain',None))
        rng=np.random.default_rng(740011)
        for _ in range(12):
            tiles=_tiles(rng)
            panel=tuple(''.join('C' if tile else '.' for tile in row) for row in tiles)
            best=max((y2-y)*(x2-x) for y in range(ROWS) for y2 in range(y+1,ROWS+1)
                     for x in range(COLS) for x2 in range(x+1,COLS+1) if tiles[y:y2,x:x2].all())
            self.assertEqual(clear_patch(panel).area,best)

    def test_entire_disk_and_strict_eighty_percent(self):
        rect=clear_patch(HALF)
        exact=disk_coverage(HALF,rect.center,1.)
        self.assertEqual((exact.clear,exact.total,exact.above_eighty_percent),(4,5,False))
        border=('CCC....','CCC....','.......','.......','.......')
        rect=clear_patch(border)
        edge=disk_coverage(border,rect.center,1.)
        self.assertEqual((edge.clear,edge.total),(4,5))
        self.assertEqual(begin(HALF).step(Frame(100,HALF,True,True,clear_patch(HALF).center,1.)).edge,'wait')
        d=begin(FULL).step(Frame(100,FULL,True,True,clear_patch(FULL).center,1.))
        self.assertEqual((d.reason,d.button_label),('above_eighty_percent',1))

    def test_thin_singleton_and_clear_cells_on_other_side_of_rectangle(self):
        panel=('.......','...C...','..CCC..','...C...','.......')
        rect=clear_patch(panel)
        self.assertEqual((rect.area,rect.center),(3,(2,3)))
        self.assertEqual(disk_coverage(panel,rect.center,1.).clear,5)
        self.assertEqual(begin(panel).step(Frame(50,panel,True,True,rect.center,1.)).edge,'press')
        single=('.......',)*4+('......C',)
        rect=clear_patch(single)
        self.assertEqual((rect.area,rect.center),(1,(4,6)))
        for radius,total,decision in [(1.,5,'wait'),(.9,1,'press')]:
            coverage=disk_coverage(single,rect.center,radius)
            self.assertEqual((coverage.clear,coverage.total),(1,total))
            self.assertEqual(begin(single).step(Frame(50,single,True,True,rect.center,radius)).edge,decision)

    def test_plateau_requires_actual_contraction_continuity_and_visible_current_patch(self):
        obj=begin(HALF)
        center=clear_patch(HALF).center
        def decision(t,r,panel=HALF):
            return obj.step(Frame(t,panel,True,True,center,r))
        for n in range(6):
            self.assertEqual(decision(100+n*100,1.).edge,'wait')
        self.assertEqual(decision(700,1.8).edge,'wait')
        decision(800,1.02)
        self.assertIsNone(decision(900,None).button_label)
        for t in [1000,1100,1200,1300,1400,1500]:
            self.assertEqual(decision(t,1.).edge,'wait')
        self.assertEqual(decision(1600,1.6).edge,'wait')
        for t,r in [(1700,1.01),(1800,1.04),(1900,1.00),(2000,1.02)]:
            self.assertEqual(decision(t,r).edge,'wait')
        self.assertEqual(decision(2100,1.01).reason,'observed_plateau')

        obj=begin(HALF)
        for t,r in [(100,2.),(200,1.),(300,1.5),(400,1.),(500,1.4),(600,1.),(700,1.4)]:
            self.assertNotEqual(decision(t,r).edge,'press')
        unknown=('.???...',*HALF[1:])
        d=decision(800,1.,unknown)
        self.assertEqual((d.reason,d.button_label),('unresolved_cell_inside_ring',None))
        changed=('.......','.XXX...','.......','.......','.......')
        self.assertEqual(decision(900,1.,changed).reason,'no_certified_patch')
        for t in (1100,1400,1700,2000,2300):
            self.assertEqual(decision(t,1.).edge,'wait')

    def test_press_edge_waits_for_matching_event_and_release_before_reentry(self):
        obj=begin(FULL)
        center=clear_patch(FULL).center
        self.assertEqual(obj.step(Frame(100,FULL,True,True,(0,0),1.)).edge,'select_tile')
        self.assertEqual(obj.step(Frame(200,FULL,True,False,center,1.)).reason,'cooldown')
        self.assertIsNone(obj.step(Frame(300,FULL,True,None,center,1.)).button_label)
        self.assertEqual(obj.step(Frame(400,FULL,True,True,center,1.)).edge,'press')
        for t,ack in [(500,None),(600,99)]:
            self.assertEqual(obj.step(Frame(t,FULL,True,True,center,1.,acknowledged_entry=ack)).edge,'wait')
        self.assertEqual(obj.step(Frame(700,FULL,True,acknowledged_entry=1)).edge,'zoom_out')
        self.assertEqual(obj.step(Frame(800,FULL,True,begin=True,acknowledged_entry=1)).edge,'wait')
        self.assertEqual(obj.step(Frame(900,FULL,False,begin=True)).edge,'idle')
        self.assertEqual(obj.step(Frame(1000,FULL,False,begin=True)).edge,'idle')
        obj.step(Frame(1100,FULL,False))
        self.assertEqual(obj.step(Frame(1200,FULL,False,begin=True)).entry,2)
        self.assertEqual(obj.step(Frame(1300,FULL,True,True,center,1.)).edge,'press')
        self.assertEqual(obj.step(Frame(1400,FULL,True,acknowledged_entry=1)).edge,'wait')
        self.assertEqual(obj.step(Frame(1500,FULL,True,acknowledged_entry=2)).edge,'zoom_out')

    def test_fixture_receipt_comes_from_measured_sequences(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'example'
            report=run(out)
            self.assertTrue((out/'examples.json').is_file())
            self.assertEqual(report['generated_counts'],dict(boards=32,exactly_one_press=32,
                                                            matched_exit=32,known_clear_center=32))
            reasons=report['measured_fixture_reasons']
            self.assertEqual(reasons['exact_eighty_then_settled']['observed_plateau'],1)
            self.assertNotIn('above_eighty_percent',reasons['exact_eighty_then_settled'])
            self.assertNotIn('matching_toy_event',reasons['grey_background'])
            self.assertNotIn('matching_toy_event',reasons['unknown_neighbor'])
            self.assertNotIn('observed_plateau',reasons['dropout_resets_settling'])
            self.assertEqual(reasons['visible_cooldown']['cooldown'],2)
            raw=(out/'demonstrations.json').read_bytes()
            self.assertEqual(sha256(raw).hexdigest(),report['demonstrations_sha256'])
            doc=json.loads(raw)
            frames=[s for e in doc['episodes'] for s in e['steps']]
            counts=report['demonstration_counts']
            self.assertEqual(len(frames),counts['frames'])
            self.assertEqual(sum(s['valid']['button'] and s['action']['button']==0 for s in frames),
                             counts['known_button_wait'])
            self.assertEqual(sum(not s['valid']['button'] for s in frames),counts['unknown_button'])
            self.assertEqual(counts['known_button_press'],counts['episodes_with_acknowledged_click_and_exit'])
            self.assertTrue(all('action' not in s['observation'] for s in frames))

    @unittest.skipUnless(find_spec('torch'), 'optional toy readout dependency')
    def test_readout_uses_only_observations_and_masks_uncertain_labels(self):
        from solbreaker.neural_tank_board_readout import action_labels, features
        obj=begin(FULL)
        f=Frame(100,FULL,True,True,clear_patch(FULL).center,None)
        history=(None,)*5+(f,)
        before=features(f,history)
        later=replace(f,time_ms=7825)
        np.testing.assert_array_equal(before,features(later,history[:-1]+(later,)))
        self.assertEqual(action_labels(obj.step(f)),(-1,-1))
        ready=replace(f,time_ms=200,ring_radius=1.)
        self.assertFalse(np.array_equal(before,features(ready,history[:-1]+(ready,))))
        self.assertEqual(action_labels(obj.step(ready)),(1,0))
        ack=replace(ready,time_ms=300,acknowledged_entry=1)
        self.assertEqual(action_labels(obj.step(ack)),(-1,2))


if __name__=='__main__':
    unittest.main()
