from dataclasses import replace
from importlib.util import find_spec
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(find_spec('torch') and find_spec('PIL'), 'optional neural and game image dependencies')
class TankScopeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from PIL import Image
        from solbreaker.neural_tank_scope import SeatFrame
        from solbreaker.neural_tank_scope_owner import recorder_observation
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.obs = recorder_observation(200, None)
        self.im = Image.new('RGB', (220,170), (170,48,66))
        self.frame = SeatFrame('live-player', 899, 60, 200, self.im, True, (110,85))

    def bind(self, frames):
        from solbreaker.neural_tank_scope import with_seat_frames
        return with_seat_frames(self.obs, frames, source='live-player', session=899, step=60)

    def test_ring_requires_scoped_corner_cue_and_measured_dot_geometry(self):
        from PIL import Image, ImageDraw
        from solbreaker.neural_tank_scope_hud import displayed_scope
        # Abstract display fixture, independent of a map, vehicle or physical camera.
        w, h = 1280, 720
        y, x = np.mgrid[:h, :w]
        edge = np.minimum(x, w-1-x)/w + y/h*.12
        light = np.clip(edge*5,0,1)[...,None]
        rgb = (np.array([28,43,61])*(1-light) + 185*light).astype(np.uint8)
        scoped = Image.fromarray(rgb)
        chase = Image.new('RGB',(w,h),(90,110,75))
        self.assertIsNone(displayed_scope(scoped))
        centre, radius = (621,327), 46
        for im in (scoped, chase):
            draw = ImageDraw.Draw(im)
            for angle in np.arange(32)*np.pi/16:
                px = round(centre[0]+radius*np.cos(angle))
                py = round(centre[1]+radius*np.sin(angle))
                draw.ellipse((px-1,py-1,px+1,py+1),fill=(82,239,23))
        self.assertIsNone(displayed_scope(chase))
        measured = displayed_scope(scoped)
        self.assertEqual(measured['center_px'], list(centre))
        self.assertEqual(measured['aligned_dots'],32)

    def test_large_displayed_sight_does_not_establish_sniper_mode(self):
        from PIL import Image, ImageDraw
        from solbreaker.neural_tank_scope_hud import displayed_dispersion_ring, displayed_scope

        im = Image.new('RGB', (1280, 720), (90, 110, 75))
        centre = (630, 355)
        radius = 141
        draw = ImageDraw.Draw(im)
        for angle in np.arange(32)*np.pi/16:
            x = round(centre[0]+radius*np.cos(angle))
            y = round(centre[1]+radius*np.sin(angle))
            draw.ellipse((x-1, y-1, x+1, y+1), fill=(82, 239, 23))
        measured = displayed_dispersion_ring(im)
        self.assertEqual(measured['center_px'], list(centre))
        self.assertAlmostEqual(measured['radius_px'], radius, delta=1)
        self.assertIsNone(displayed_scope(im))

    def test_own_frame_and_detail_flow_through_recurrent_actor(self):
        import torch
        from solbreaker.neural_tank_policy import TankPolicy
        from solbreaker.neural_tank_room_view import tank_actor_step

        obs = self.bind([self.frame])
        self.assertEqual(obs.hud[:,24:28].sum(0).tolist(), [1,1,0,0])
        self.assertFalse(self.obs.hud[:,24:28].any())
        self.assertEqual(obs.pixels.scope.shape,(1,72,72,3))
        policy = TankPolicy(seed=17)
        before = tank_actor_step(policy,self.obs)
        after = tank_actor_step(policy,obs)
        self.assertFalse(torch.equal(before[0][0],after[0][0]))
        self.assertFalse(torch.equal(before[3][0][0],after[3][0][0]))
        torch.testing.assert_close(before[0][1:],after[0][1:])
        # Direct Tensor actor API and sparse seat encoder agree.
        zeros = torch.zeros
        with torch.inference_mode():
            wide, crops = zeros(7,3,108,192), zeros(7,2,3,72,72)
            wide[0]=torch.from_numpy(obs.pixels.wide[0]).permute(2,0,1)/255.
            crops[0,0]=torch.from_numpy(obs.pixels.scope[0]).permute(2,0,1)/255.
            ref=policy.actor(wide,crops,torch.from_numpy(obs.hud),zeros(7,13,2),torch.from_numpy(obs.public),
                torch.from_numpy(obs.visible),zeros(7,192),torch.from_numpy(obs.model_ids),
                torch.from_numpy(obs.static),torch.from_numpy(obs.known))
        torch.testing.assert_close(after[0][0],ref[0][0])
        for a,b in zip(after[3],ref[3],strict=True):
            torch.testing.assert_close(a[0],b[0])

    def test_wrong_source_seat_or_tick_is_rejected_and_missing_frame_is_explicit(self):
        self.assertIs(self.bind([]),self.obs)
        for change in (dict(source='replay-playback'),dict(source='owner-window'),
                       dict(session=977),dict(step=59),dict(entity_id=-1),dict(entity_id=900)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.bind([replace(self.frame,**change)])
        with self.assertRaises(ValueError):
            self.bind([self.frame,self.frame])
        for center in (None,(0,0)):
            obs=self.bind([replace(self.frame,ring_center_px=center)])
            self.assertEqual(obs.hud[0,24:28].tolist(),[1,0,0,0])
        with self.assertRaisesRegex(ValueError,'sniper'):
            self.bind([replace(self.frame,sniper=None)])

    def test_tank_display_fit_preserves_all_other_policy_and_critic_weights(self):
        import torch
        from solbreaker.neural_display_shading import DisplayExamples, fit_display_shading, score_display_shading
        from solbreaker.neural_tank_policy import TankPolicy
        patches=np.full((4,17,17,3),124,np.uint8)
        patches[::2,:,:,1:]=32
        examples=DisplayExamples(patches,np.array([True,False,True,False]),0,dict(recording_ids=['a'*64],frame_sha256=['b'*64]))
        policy=TankPolicy(seed=17)
        original={k:v.clone() for k,v in policy.state_dict().items()}
        report=fit_display_shading(policy,examples,epochs=12)
        self.assertEqual(report['action_labels'],0)
        self.assertNotEqual(report['encoder_sha256_before'],report['encoder_sha256_after'])
        for k,v in policy.state_dict().items():
            if not k.startswith(('actor.detail.0.','actor.detail.2.','actor.detail.4.')):
                self.assertTrue(torch.equal(v,original[k]), k)
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'continued.npz'
            policy.save(dest)
            self.assertEqual(score_display_shading(TankPolicy.load(dest),examples,report),report['training_after'])

    def test_private_owner_capture_binds_current_client_map_vehicle_and_server_period(self):
        from datetime import datetime, timezone
        import json
        from solbreaker.neural_tank_scope_owner import active_owner

        data = 'dac5' * 8
        uid = int(data[:15], 16)
        started = dict(event='shared_requested', arena_id=data, accounts=[2], entities=[200,201], map_key='fort',
                       player_vehicles={'2':200})
        period = dict(event='arena_period', arena_id=data, period=3, time=datetime.now(timezone.utc).isoformat())
        game = (f'AvatarGameLogic: arenaUniqueID {uid}\nAvatarGameLogic::onBecomePlayer\n'
                'Battle started on map: fort\n[info] BattlePlayerInfo::SetVehicleId\n'
                '[battle] vehicleId: 0 -> 200\nobserverMode: 0 -> 0\nBattleController::LoadGameScene ends\n')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server, client = root/'server.log',root/'blitz-logs_fixture.txt'
            server.write_text('\n'.join(map(json.dumps,[started,period]))+'\n')
            client.write_text(game)
            self.assertEqual(active_owner(server,root,2),dict(session=uid,entity_id=200,map='fort',account=2))
            for alternate in (game+'observerMode: 0 -> 1',game+'BattleController::OnLeaveBattle',
                              game.replace(' -> 200',' -> 402'),game.replace(' -> 200',' -> 201'),
                              game.replace(str(uid),'5')):
                client.write_text(alternate)
                self.assertIsNone(active_owner(server,root,2))
            client.write_text(game)
            self.assertIsNone(active_owner(server,root,44))
            for mapping in (None, {'2':201}, {'3':200}, {'2':True}):
                server.write_text('\n'.join(map(json.dumps,[dict(started,player_vehicles=mapping),period]))+'\n')
                self.assertIsNone(active_owner(server,root,2))
            legacy = dict(started)
            del legacy['player_vehicles']
            server.write_text('\n'.join(map(json.dumps,[legacy,period]))+'\n')
            self.assertIsNone(active_owner(server,root,2))
            server.write_text('\n'.join(map(json.dumps,[started,period]))+'\n')
            with server.open('a') as f:
                f.write(json.dumps(dict(period,period=4)))
            self.assertIsNone(active_owner(server,root,2))
