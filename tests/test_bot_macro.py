import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from solbreaker.bot_macro import FEATURES, PublicMap, WaypointPolicy, reflected
from solbreaker.learned_bot import MovementContext
from solbreaker.train_bot_macro import TravelMatch, augmented, fit, samples, train


def spec():
    return SimpleNamespace(team_spawns=(((-100.,-5.),(-100.,5.)),((100.,5.),(100.,-5.))),
                           bounds=(-200.,-160.,200.,160.),capture_point=SimpleNamespace(position=(20.,0.,30.)))


def example(i, n=55):
    t=np.arange(n, dtype=float)
    x=-100.+2.*t+.02*np.square(np.maximum(t-i-10.,0.))
    z=2.+np.sin(t/10.)*i
    record=dict(id=f'group-{i}',segments=[np.column_stack((t,x,z)).tolist()],
                context=[[None]*n],evidence={'period_start':0.})
    return samples(record, PublicMap.from_spec(spec(),1),SimpleNamespace(height=lambda x,z: .05*z))


class PublicWaypointTests(unittest.TestCase):
    def test_frame_and_boundaries(self):
        friendly=PublicMap.from_spec(spec(),1);opposing=PublicMap.from_spec(spec(),2)
        np.testing.assert_array_equal(friendly.axes, -opposing.axes)
        h=[(float(i),0.) for i in range(7)]
        x=friendly.encode(h,10.,MovementContext(heights=lambda x,z:.1*z, ally=(5.,2.)))
        np.testing.assert_allclose(x[:2], [.1,0.])
        self.assertEqual(x.shape,(len(FEATURES),))
        self.assertLess(x[13], 0.)
        np.testing.assert_array_equal(reflected(reflected(x[None]))[0],x)
        with self.assertRaises(ValueError):
            friendly.encode(h[:6],10.,MovementContext())

    def test_weighting_never_moves_other_actors_into_validation(self):
        owner,a,b=example(1),example(2),example(3)
        group=augmented(owner,[a,b])
        self.assertEqual(group.ident,owner.ident)
        self.assertAlmostEqual(group.weights[:len(owner.moves)].sum(),.65)
        self.assertAlmostEqual(group.weights[len(owner.moves):].sum(),.35)
        groups={f'group-{i}':example(i) for i in range(6)}
        split={'train': ['group-0','group-1','group-2'], 'tune':['group-3'], 'test':['group-4','group-5']}
        model, report=train(groups,split,{'group-1':[a,b]},evaluate_test=False)
        self.assertEqual(report['test'],{})
        self.assertEqual(report['ally_training_windows']['group-1'],len(a.moves)+len(b.moves))
        hidden=groups['group-4'];groups['group-4']=TravelMatch(hidden.ident,hidden.features,hidden.moves*-10.,hidden.flags)
        other,_=train(groups,split,{'group-1':[a,b]},evaluate_test=False)
        self.assertEqual(model.to_dict(),other.to_dict())

    def test_bounded_model_and_numeric_roundtrip(self):
        model=fit([example(1),example(2)],8,.2,True)
        f=PublicMap.from_spec(spec(),1);h=[(-98.+i,2.) for i in range(7)]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'macro.json';path.write_text(json.dumps(model.to_dict()))
            new=WaypointPolicy.load(path)
            np.testing.assert_allclose(model.goal(h,10.,f,MovementContext()),new.goal(h,10.,f,MovementContext()))
            p=new.to_dict();p['projection'][0][0]=float('inf');path.write_text(json.dumps(p))
            with self.assertRaises(ValueError):
                WaypointPolicy.load(path)
