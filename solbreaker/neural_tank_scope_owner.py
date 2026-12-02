"""Read a bounded private Blitz owner-window frame and score it in shadow mode."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import plistlib
import re
import subprocess
import time

import numpy as np
from PIL import Image
import torch

from .neural_tank_policy import FAST_HEADS, TankPolicy
from .neural_tank_room_view import TankRoomObservation, tank_actor_step
from .neural_tank_scope import SeatFrame, with_seat_frames
from .neural_tank_scope_hud import displayed_scope


def active_owner(server_log, game_logs, account):
    """Read normal session/period logs, exposing only the current owner's identity."""
    shared = None
    period = None
    for line in Path(server_log).read_text().splitlines():
        if not line.startswith('{') or not line.endswith('}'):
            continue
        row = json.loads(line)
        event = row.get('event')
        if event in ('started', 'stopped'):
            shared = period = None
        elif event == 'shared_requested' and account in row['accounts']:
            shared, period = row, None
        elif shared and event == 'arena_period' and row['arena_id'] == shared['arena_id']:
            period = row
        elif shared and event == 'training_finished' and row['result']['id'] == shared['arena_id']:
            shared = period = None
    if not shared or shared['accounts'] != [account] or not period or period['period'] != 3:
        return None
    # The entity roster includes NPCs. A legacy log without this authoritative
    # account mapping cannot establish which viewport belongs to the player.
    players = shared.get('player_vehicles')
    if not isinstance(players, dict) or set(players) != {str(account)}:
        return None
    owner_vehicle = players[str(account)]
    if type(owner_vehicle) is not int or owner_vehicle <= 0 or owner_vehicle not in shared['entities']:
        return None
    uid = int(shared['arena_id'][:15], 16) or 1
    if not 0 <= time.time() - datetime.fromisoformat(period['time']).timestamp() <= 600:
        return None
    # A client in a subsequent session or in the garage cannot reuse an old frame.
    current = max(Path(game_logs).glob('blitz-logs_*.txt'), key=lambda p:p.stat().st_mtime, default=None)
    if current is None:
        return None
    log = current.read_text(errors='replace')
    parts = re.split(r'AvatarGameLogic: arenaUniqueID (\d+)', log)
    if len(parts) < 3 or int(parts[-2]) != uid:
        return None
    segment = parts[-1]
    required = ('AvatarGameLogic::onBecomePlayer', 'BattleController::LoadGameScene ends',
                'Battle started on map: ' + shared['map_key'])
    if (not all(s in segment for s in required) or 'BattleController::OnLeaveBattle' in segment
            or 'AvatarGameLogic::onBecomeNonPlayer' in segment):
        return None
    observer = re.findall(r'observerMode:\s*\d+\s*->\s*(\d+)', segment)
    vehicles = re.findall(r'BattlePlayerInfo::SetVehicleId\s+[^\n]*?vehicleId:\s*\d+\s*->\s*(\d+)', segment)
    if not vehicles or not observer or observer[-1] != '0' or int(vehicles[-1]) != owner_vehicle:
        return None
    return dict(session=uid, entity_id=owner_vehicle, map=shared['map_key'], account=account)


def recorder_observation(eid, card_schema):
    # Seven recurrent lanes; only the owner has a view. Other HUD and card
    # fields remain explicitly missing in this camera-only verification.
    return TankRoomObservation(np.array([eid, -1, -2, -3, -4, -5, -6]), np.full((7,13),-1),
        np.zeros((7,48),np.float32),np.zeros((7,13,16),np.float32),np.zeros((7,13),bool),
        np.full((7,14),-1),np.zeros((7,14,24),np.float32),np.zeros((7,14,24),bool),
        np.array([True,False,False,False,False,False,False]),np.ones(7,bool),card_schema)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app', type=Path, required=True)
    parser.add_argument('--capture-helper', type=Path, required=True)
    parser.add_argument('--server-log', type=Path, required=True)
    parser.add_argument('--account', type=int, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-seconds', type=int, default=0)
    args = parser.parse_args()
    app = args.app.resolve(strict=True)
    bundle = plistlib.loads((app/'Contents/Info.plist').read_bytes())['CFBundleIdentifier']
    if not bundle.startswith('org.solbreaker.localgame.'):
        parser.error('Select a private local Blitz game')
    logs = Path.home()/'Library/Containers'/bundle/'Data/Library/Application Support'/bundle/'DAVAProject'
    torch.set_num_threads(1)
    policy = TankPolicy.load(args.policy)
    deadline = time.monotonic() + args.wait_seconds
    owner = active_owner(args.server_log, logs, args.account)
    while owner is None and time.monotonic() < deadline:
        time.sleep(.5)
        owner = active_owner(args.server_log, logs, args.account)
    if owner is None:
        parser.exit(1,'No active single-owner battle confirmed by both client and server.\n')
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    before = time.monotonic()
    path = folder/'owner.png'
    frame = json.loads(subprocess.check_output([args.capture_helper, app, path], text=True, timeout=10))
    after = active_owner(args.server_log, logs, args.account)
    pts = frame['presentation_mono']
    if after != owner or frame['bundle_id'] != bundle or not before-.25 <= pts <= time.monotonic():
        raise ValueError('Owner or capture clock changed during acquisition')
    stamp = round(pts * 1e9)
    obs = recorder_observation(owner['entity_id'], policy.card_schema_sha256)
    empty_h, _, _, empty_fast = tank_actor_step(policy, obs)
    with Image.open(path) as image:
        viewport = image.convert('RGB')
        scope = displayed_scope(viewport)
        seen = SeatFrame('owner-window', owner['session'], stamp, owner['entity_id'], viewport,
                         True if scope else None, tuple(scope['center_px']) if scope else None)
        obs = with_seat_frames(obs, [seen], source=seen.source, session=seen.session, step=seen.step)
    h, _, _, fast = tank_actor_step(policy, obs)
    age = time.monotonic()-pts
    if not 0 <= age <= 2 or active_owner(args.server_log, logs, args.account) != owner:
        raise ValueError('A fresh same-owner decision could not be verified')
    report = dict(format='solbreaker-private-owner-shadow-v1', **owner, capture=frame,
                  decision_age_seconds=age, exact_simulation_step=None, applied_controls=0,
                  displayed_sniper_ring=scope,
                  visual_acquisition=obs.hud[0,24:28].tolist(), checkpoint_sha256=sha256(args.policy.read_bytes()).hexdigest(),
                  image_sha256=sha256(path.read_bytes()).hexdigest(),
                  owner_memory_change=float((h[0]-empty_h[0]).abs().max()),
                  other_lane_change=float((h[1:]-empty_h[1:]).abs().max()),
                  selected_actions={name:int(logits[0].argmax()) for name,logits in zip(FAST_HEADS,fast,strict=True)},
                  control_logits_change={name:float((a[0]-b[0]).abs().max())
                                         for name,a,b in zip(FAST_HEADS,fast,empty_fast,strict=True)})
    (folder/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
