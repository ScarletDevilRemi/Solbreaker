"""Collect game-button demonstrations in native Blitz rooms from a frozen Win-seeking bot."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import neural_tank_room_demos as driving
from .neural_tank_controls import HEADS, CLASSES, INPUT_SECONDS, TRAVERSE_FRACTIONS
from .neural_tank_room_view import TankRoomView

FORMAT = 'solbreaker-tank-control-demonstrations-v1'
INTERVAL_FORMAT = 'solbreaker-tank-control-demonstrations-interval-v1'
SOURCES = ('neural_tank_control_demos.py', 'neural_tank_controls.py', 'neural_tank_policy.py',
           'neural_tank_game_hud.py')
PROTOCOL = dict(format=FORMAT, axes=HEADS, classes=CLASSES, game_hud=True,
                unsupported_labels=['zoom', 'map_goal', 'target_nomination', 'human_weakpoint_choice'],
                public_input='Own game HUD, allied and personally visible game markers immediately after perception, before teacher action; no client pixels.',
                label_clock='Actions during the sampled native tick only; intervening ticks excluded. Zoom unobserved.',
                aim_labels='Nearest discrete manual game joint command for the teacher-requested local angles during this tick, bounded to the 0.1 s control span.',
                item_labels='Accepted manual shell/consumable slot at this tick; conflicting or unsupported slot masked.',
                fire_labels='Teacher fire button submission at this tick, before ordinary game acceptance; automatic follow-on rounds excluded.')
INTERVAL_PROTOCOL = dict(format=INTERVAL_FORMAT,
    label_clock='Drive/traverse on the decision tick. One-shot buttons during the following 6 native ticks (100 ms), including the decision tick.',
    item_labels='Accepted equipped slots, masked when unavailable at the initial observation, conflicting, or dependent on newly observed contacts/injury. Automated items excluded.',
    fire_labels='One teacher fire submission against an initially and currently visible opponent, initially loaded. Death, partial last interval or inaccessible context masks the label.')


def _joint_fractions(gun, yaw, pitch):
    """Translate the teacher's in-game joint command to this actor's two joystick axes."""
    if gun.point is None and not gun.angles_requested:
        return (0., 0.)
    low, high = gun.yaw_limits
    desired = gun.desired_yaw
    if (low, high) == (-math.pi, math.pi):
        dx = math.remainder(desired-yaw, math.tau)
    else:
        dx = max(low, min(high, desired))-yaw
    low, high = gun.pitch_limits(yaw)
    dy = max(low, min(high, gun.desired_pitch))-pitch
    x = dx / (gun.yaw_rate*INPUT_SECONDS) if gun.yaw_rate > 0 else 0.
    y = dy / (gun.pitch_rate*INPUT_SECONDS) if gun.pitch_rate > 0 else 0.
    scale = max(1., abs(x), abs(y))
    return x/scale, y/scale


def _classes(fractions):
    return np.abs(fractions[...,None] - np.asarray(TRAVERSE_FRACTIONS)).argmin(axis=-1)


def _actions(data):
    alive = data['alive']
    labels = np.full((*alive.shape, len(HEADS)), -1, np.int8)
    labels[..., :2] = np.where(alive[...,None], _classes(data['joint_fractions']), -1)
    labels[..., 2:4], _ = driving._labels(data['flags'], data['consumed'])
    labels[..., 4] = np.where(alive, data['buttons'][...,0], -1)
    labels[..., 6:8] = np.where(alive[...,None], data['buttons'][...,1:], -1)
    return labels, labels >= 0


def _slot_event(row, index, slot):
    previous = row[index]
    row[index] = slot if previous == 0 or previous == slot else -1


class ControlObserver(driving.DrivingObserver):
    def __init__(self, director, team, cards):
        super().__init__(director, team, cards)
        self.view = TankRoomView(director, team, cards, game_hud=True)
        self.columns.update(public=[], joint_fractions=[], buttons=[])
        self.active = {}
        self.sample_tick = None
        arena = director.arena
        perceive = director._perceive
        aim = arena._aim
        fire = arena._fire_vehicle
        shell = arena.select_vehicle_shell
        activate = arena._activate_consumable

        def perception(due, now):
            self.active.clear()
            self.sample_tick = None
            value = perceive(due, now)
            if self.pending is not None:
                self.sample_tick, obs = self.pending
                self.active = {int(e):i for i,e in enumerate(obs.entity_ids) if obs.alive[i]}
                self.columns['joint_fractions'].append(np.zeros((7,2), np.float32))
                self.columns['buttons'].append(np.zeros((7,3), np.int8))
            return value

        def sampled_seat(tank):
            return self.active.get(tank.entity_id) if self.sample_tick == arena.step_count else None

        def aim_command(tank, dt, previous_yaw=None):
            i = sampled_seat(tank)
            if i is None:
                return aim(tank, dt, previous_yaw)
            gun = tank.gun
            yaw, pitch = gun.yaw, gun.pitch
            value = aim(tank, dt, previous_yaw)
            self.columns['joint_fractions'][-1][i] = _joint_fractions(gun, yaw, pitch)
            return value

        def submit(tank, now):
            i = sampled_seat(tank)
            if i is not None:
                self.columns['buttons'][-1][i,0] = 1
            return fire(tank, now)

        def select(tank, setting, shell_id):
            accepted = shell(tank, setting, shell_id)
            i = sampled_seat(tank)
            if i is not None and accepted:
                rack = (tank.loadout_shells or ())[::2]
                slot = rack.index(shell_id)+1 if setting == 0 and shell_id in rack else -1
                _slot_event(self.columns['buttons'][-1][i], 1, slot if slot <= 3 else -1)
            return accepted

        def use(tank, item, at, **kwargs):
            accepted = activate(tank, item, at, **kwargs)
            i = sampled_seat(tank)
            if i is not None and accepted:
                slot = next((s for s,state in enumerate(tank.consumables[:3], 1) if state is item), -1)
                _slot_event(self.columns['buttons'][-1][i], 2, slot)
            return accepted

        director._perceive = perception
        arena._aim = aim_command
        arena._fire_vehicle = submit
        arena.select_vehicle_shell = select
        arena._activate_consumable = use

    def append(self, tick, obs, flags, consumed):
        self.columns['public'].append(obs.public)
        self._append_observation(tick, obs, flags, consumed)

    def arrays(self):
        data = super().arrays()
        data['actions'], data['label_mask'] = _actions(data)
        return data


class IntervalObserver(ControlObserver):
    """Capture button pulses between recurrent decisions without copying future observations."""
    def __init__(self, director, team, cards):
        super().__init__(director, team, cards)
        arena = director.arena
        perceive, fixed = director._perceive, arena._fixed_step
        fire, shell, supply = arena._fire_vehicle, arena.select_vehicle_shell, arena._activate_consumable
        self.columns.update(interval_events=[], interval_buttons=[])
        self.window = None

        def perception(due, now):
            value = perceive(due, now)
            if self.pending is not None:
                if self.window is not None:
                    raise RuntimeError('Previous native action interval was not closed')
                tick, obs = self.pending
                self.window = (tick, obs, {int(e):i for i,e in enumerate(obs.entity_ids) if obs.alive[i]})
                self.columns['interval_buttons'].append(np.zeros((7,3), np.int8))
                self.columns['interval_events'].append(np.zeros((7,3), np.uint8))
            return value

        def event(tank, head):
            if self.window is None:
                return None
            tick, obs, seats = self.window
            i = seats.get(tank.entity_id)
            if i is None or not tick <= arena.step_count < tick+6:
                return None
            counts = self.columns['interval_events'][-1][i]
            counts[head] += 1
            return i, obs, self.columns['interval_buttons'][-1][i]

        def seen(tank, obs, i):
            ai = arena.training_bots[tank.entity_id]
            return ai.target_id in ai.visible and ai.target_id in obs.marker_eids[i,6:]

        def submit(tank, now):
            row = event(tank, 0)
            if row is not None:
                i, obs, values = row
                valid = obs.hud[i,30] == 1 and seen(tank, obs, i) and values[0] == 0
                values[0] = 1 if valid else -1
            return fire(tank, now)

        def select(tank, setting, shell_id):
            accepted = shell(tank, setting, shell_id)
            row = event(tank, 1) if accepted else None
            if row is not None:
                i, obs, values = row
                rack = (tank.loadout_shells or ())[::2]
                slot = rack.index(shell_id)+1 if shell_id in rack else -1
                valid = setting == 0 and 1 <= slot <= 3 and obs.hud[i,39+slot] > 0 and seen(tank, obs, i)
                _slot_event(values, 1, slot if valid else -1)
                if values[0] == 1:
                    # The deployed button order is select, then fire.
                    values[0] = -1
            return accepted

        def use(tank, item, at, **kwargs):
            accepted = supply(tank, item, at, **kwargs)
            row = event(tank, 2) if accepted and not item.spec.automatic else None
            if row is not None:
                i, obs, values = row
                slot = next((j for j,x in enumerate(tank.consumables[:3],1) if x is item), -1)
                ready = 1 <= slot <= 3 and obs.hud[i,42+slot] == 1
                if item.spec.tag == 'berserk':
                    meaningful = seen(tank, obs, i)
                else:
                    # The two fitted recovery items repair modules or recover crew.
                    # A newly acquired injury or fire alone cannot be inferred here.
                    meaningful = bool(obs.hud[i,46] or (item.spec.tag == 'largeRecoverkit' and obs.hud[i,47]))
                _slot_event(values, 2, slot if ready and meaningful else -1)
            return accepted

        def end_tick(now):
            result = fixed(now)
            if self.window is not None:
                tick, _, seats = self.window
                if arena.step_count == tick+5 or arena.finished_at:
                    buttons = self.columns['interval_buttons'][-1]
                    for eid,i in seats.items():
                        if arena.step_count != tick+5 or not arena.vehicles[eid].alive:
                            buttons[i] = -1
                    self.window = None
            return result

        director._perceive = perception
        arena._fixed_step = end_tick
        arena._fire_vehicle = submit
        arena.select_vehicle_shell = select
        arena._activate_consumable = use

    def arrays(self):
        if self.window is not None:
            raise RuntimeError('Unfinished native action interval')
        data = super().arrays()
        data['buttons'] = data.pop('interval_buttons')
        data['actions'], data['label_mask'] = _actions(data)
        return data


def _counts(data):
    actions, mask = data['actions'], data['label_mask']
    counts = dict(frames=len(actions), living_seat_frames=int(data['alive'].sum()), labels=int(mask.sum()),
                per_head={name:np.bincount(actions[...,i][mask[...,i]], minlength=n).tolist()
                          for i,(name,n) in enumerate(zip(HEADS, CLASSES, strict=True))})
    if 'interval_events' in data:
        counts['observed_events'] = dict(zip(('fire','ammo','supply'), data['interval_events'].sum(axis=(0,1)).tolist(), strict=True))
    return counts


def _check(data):
    n = len(data['tick'])
    extras = dict(public=((n,7,13,16),np.float32), joint_fractions=((n,7,2),np.float32),
                  buttons=((n,7,3),np.int8), actions=((n,7,8),np.int8), label_mask=((n,7,8),bool))
    interval = 'interval_events' in data
    if interval:
        extras['interval_events'] = ((n,7,3),np.uint8)
    if any(data[k].shape != shape or data[k].dtype != dtype for k,(shape,dtype) in extras.items()):
        raise ValueError('Invalid native control demonstration shape')
    original = {k:v for k,v in data.items() if k not in extras}
    original['actions'], original['label_mask'] = driving._labels(data['flags'], data['consumed'])
    driving._check(original)
    if (not np.isfinite(data['public']).all() or data['public'][~data['visible']].any()
            or not np.isfinite(data['joint_fractions']).all() or (np.abs(data['joint_fractions']) > 1.).any()
            or ((data['buttons'][...,0]<(-1 if interval else 0)) | (data['buttons'][...,0]>1)).any()
            or ((data['buttons'][...,1:] < -1) | (data['buttons'][...,1:] > 3)).any()
            or data['buttons'][~data['alive']].any() or data['joint_fractions'][~data['alive']].any()):
        raise ValueError('Invalid native control demonstration input or receipt')
    if interval and (data['interval_events'][~data['alive']].any() or
                     ((data['buttons'] > 0) & (data['interval_events'] == 0)).any()):
        raise ValueError('Interval labels disagree with recorded button events')
    labels, mask = _actions(data)
    if not np.array_equal(labels, data['actions']) or not np.array_equal(mask, data['label_mask']):
        raise ValueError('Controls disagree with native game button receipts')


def load_room(root, index):
    root = Path(root)
    plan_bytes = (root/'plan.json').read_bytes()
    plan = json.loads(plan_bytes)
    if plan['format'] not in (FORMAT, INTERVAL_FORMAT) or type(index) is not int or not 0 <= index < len(plan['cases']):
        raise ValueError('Invalid native control demo plan or index')
    receipt = json.loads((root/f'room-{index:05d}.json').read_bytes())
    path = root/f'room-{index:05d}.npz'
    if path.stat().st_size > 80 << 20:
        raise ValueError('Oversized native control demonstration')
    blob = path.read_bytes()
    if (receipt['case'] != plan['cases'][index] or receipt['plan_sha256'] != sha256(plan_bytes).hexdigest()
            or receipt['card_schema_sha256'] != plan['card_schema_sha256']
            or receipt['trajectory_sha256'] != sha256(blob).hexdigest()):
        raise ValueError('Unbound native control demonstration')
    with ZipFile(BytesIO(blob)) as z:
        if len(z.infolist()) != 15+int(plan['format'] == INTERVAL_FORMAT) or sum(s.file_size for s in z.infolist()) > 80 << 20:
            raise ValueError('Invalid control demonstration archive dimensions')
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        data = {k:archive[k] for k in archive.files}
    _check(data)
    if receipt['counts'] != _counts(data):
        raise ValueError('Control demonstration label count mismatch')
    return receipt, data


def record(task):
    return driving._record(task, observer_type=ControlObserver, check=_check, counts=_counts)


def record_interval(task):
    return driving._record(task, observer_type=IntervalObserver, check=_check, counts=_counts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('game', 'baselines-from', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    for split in ('training','validation','test'):
        p.add_argument('--'+split+'-maps', nargs='+', required=True)
    p.add_argument('--seed', type=int, default=2026120109)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--action-interval', action='store_true', help='Record one-shot buttons across all six ticks per observation.')
    args = p.parse_args(argv)
    print(json.dumps(driving.collect(args.game, args.baselines_from, args.output, args.training_maps,
                    args.validation_maps, args.test_maps, seed=args.seed, workers=args.workers, controls=True,
                    interval=args.action_interval), indent=2))


if __name__ == '__main__':
    main()
