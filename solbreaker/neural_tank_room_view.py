"""Headless TankPolicy inputs from one native team's public game observations.

The 48 HUD values and owner card use the replay-training schema. Other tanks
occupy their public roster slots. A rival slot is revealed only by that
observer's recent personal sighting. V1 actors keep numeric marker fields
masked. V2 also observes the owner's controls and spotted minimap markers.
"""
from collections import deque
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

from .bot_demonstrations import FRESH_SECONDS, GAP_SECONDS, MAX_METRES_PER_SECOND, _ally_context
from .neural_arena import TEAM_SIZE, _seats
from .neural_tank_game_hud import marker_fields, owner_hud

if TYPE_CHECKING:
    from .neural_tank_scope import TankPixels


@dataclass(frozen=True)
class TankRoomObservation:
    entity_ids: np.ndarray       # [7] own-team spawn order
    marker_eids: np.ndarray      # [7,13] routing metadata, -1 if absent
    hud: np.ndarray              # [7,48], including observation bits
    public: np.ndarray           # [7,13,16], visible marker data in v2
    visible: np.ndarray          # [7,13] friends on minimap, then personal rival contacts
    model_ids: np.ndarray        # [7,14] owner, six friends, seven rivals
    static: np.ndarray           # [7,14,24] normalized nominal garage values
    known: np.ndarray            # [7,14,24] field presence
    alive: np.ndarray            # [7] living, active AI seats
    reset: np.ndarray            # [7] discard prior recurrent state for this seat
    card_schema_sha256: str
    pixels: 'TankPixels | None' = None


def _position(tank):
    x, _, z = tank.pose.position
    return (float(x), float(z)) if math.isfinite(x) and math.isfinite(z) else None


def _past(samples, when):
    """Interpolate only between two samples already collected in this life."""
    for i in range(len(samples)-1, -1, -1):
        at, x, z = samples[i]
        if abs(when-at) < 1e-8:
            return x,z
        if at < when:
            if i+1 == len(samples):
                return None
            end, ex, ez = samples[i+1]
            weight = (when-at)/(end-at)
            return x+weight*(ex-x), z+weight*(ez-z)
    return None


def _discontinuous(last, now, position):
    t, x, z = last
    dt = now-t
    return dt > GAP_SECONDS or math.hypot(position[0]-x,position[1]-z) > MAX_METRES_PER_SECOND*dt+1e-7


class TankRoomView:
    """One room/team, with a shared GarageCards catalog. Times use the native simulation clock."""

    def __init__(self, director, team, garage_cards, *, game_hud=False):
        if team not in (1,2):
            raise ValueError('Select team one or two')
        self.arena = director.arena
        self.team = team
        self.cards = garage_cards
        self.game_hud = game_hud
        self.seats = None
        self.rivals = None
        self._sample_at = None
        self._now = None
        self._history = {}
        self._life = {}
        self._reset = set()
        self._last_reset = {}
        self._cards = {}
        self._sightings = {}

    def _enabled(self, eid, tank):
        return (tank is not None and tank.alive and eid in self.arena.training_bots
                and eid not in self.arena.disabled_training_bots)

    def _track(self, eid, tank, now, sample_due):
        if not self._enabled(eid,tank):
            self._life.pop(eid,None)
            self._history.pop(eid,None)
            self._sightings.pop(eid,None)
            return
        new = self._life.get(eid) is not tank
        if not new and not sample_due:
            return
        position = _position(tank)
        if position is None:
            self._life.pop(eid,None)
            self._history.pop(eid,None)
            self._sightings.pop(eid,None)
            return
        if new:
            self._life[eid] = tank
            self._history[eid] = deque()
        history = self._history[eid]
        if history and _discontinuous(history[-1],now,position):
            history.clear()
        if not history:
            self._reset.add(eid)
            self._sightings.pop(eid,None)
        if not history or now > history[-1][0]:
            history.append((now,*position))
        while len(history)>1 and history[1][0] < now-4.5:
            history.popleft()

    def sample(self, now):
        """Call on native ticks. Record past positions at 4 Hz and detect life changes between samples."""
        if not math.isfinite(now) or (self._now is not None and now < self._now):
            raise ValueError('Expected increasing finite native room time')
        self._now = now
        if self.seats is None:
            self.seats = tuple(_seats(self.arena,self.team))
            self.rivals = tuple(_seats(self.arena,3-self.team))
        due = self._sample_at is None or now >= self._sample_at+.25-1e-8
        if due:
            self._sample_at = now
        for eid in self.seats:
            self._track(eid,self.arena.vehicles.get(eid),now,due)
            if self.game_hud and eid in self._life:
                self._sample_sightings(eid, now)

    def _sample_sightings(self, eid, now):
        # Called immediately after per-seat perception on every simulation tick. The
        # same tick may also be observed for control; read each new sighting just once.
        ai = self.arena.training_bots[eid]
        snapshots = self._sightings.setdefault(eid, {})
        for other in snapshots.keys() - ai.visible:
            del snapshots[other]
        for other in ai.visible:
            seen = ai.known.get(other)
            if seen is None or seen[1] != now or (other in snapshots and snapshots[other][0] == now):
                continue
            target = self.arena.vehicles.get(other)
            if target is not None:
                raw = target.descriptor
                snapshots[other] = (now, raw[:2] if isinstance(raw, bytes) else None,
                                    round(target.health / target.max_health, 2))

    def _put_card(self, obs, row, slot, raw, own=False):
        if not isinstance(raw,bytes) or len(raw)<2:
            return
        public_type = raw[:2]
        compact = int.from_bytes(public_type,'little')
        if compact not in self.cards.rows:
            return
        # Only the owner's own equipped turret is an input. The other roster
        # entries use just the public type ID and its nominal hull/class/tier.
        descriptor = raw if own else None
        key = compact,descriptor
        if key not in self._cards:
            self._cards[key] = self.cards.owner(compact,descriptor)
        obs.model_ids[row,slot],obs.static[row,slot],obs.known[row,slot] = self._cards[key]

    def observe(self, now):
        """Observe at any decision cadence. 1/4-second history sampling is independent of decisions."""
        self.sample(now)
        a = self.arena
        obs = TankRoomObservation(np.asarray(self.seats,np.int64), np.full((7,13),-1,np.int64),
                                  np.zeros((7,48),np.float32),np.zeros((7,13,16),np.float32),
                                  np.zeros((7,13),bool),np.full((7,14),-1,np.int64),
                                  np.zeros((7,14,24),np.float32),np.zeros((7,14,24),bool),
                                  np.zeros(7,bool),np.zeros(7,bool),self.cards.sha256)
        # As in the existing native team's minimap, each living ally contributes
        # its current location. No opposing position, HP, or loadout is sampled here.
        allies = {}
        for eid in self.seats:
            tank = a.vehicles.get(eid)
            if tank is not None and tank.alive:
                point = _position(tank)
                if point is not None:
                    allies[eid] = (now,*point)
        for row,eid in enumerate(self.seats):
            if eid not in self._history or eid not in allies:
                continue
            tank = a.vehicles[eid]
            _,x,z = allies[eid]
            history = self._history[eid]
            if _discontinuous(history[-1],now,(x,z)):
                # A decision may occur between fixed samples, just after a
                # discontinuous relocation. Invalidate the old life immediately.
                history.clear()
                history.append((now,x,z))
                self._reset.add(eid)
                if self.game_hud:
                    self._sightings.pop(eid,None)
                    self._sample_sightings(eid, now)
            obs.alive[row] = True
            if eid in self._reset:
                self._reset.remove(eid)
                self._last_reset[eid] = now
            obs.reset[row] = self._last_reset.get(eid) == now
            self._put_card(obs,row,0,tank.descriptor,own=True)
            hud = obs.hud[row]
            hud[:3] = (now-a.started)/420,x/512,z/512
            hud[12:15] = 1
            if self.game_hud:
                owner_hud(hud, a, tank, now)
            for seconds,i,scale in ((1,3,35),(4,5,140)):
                p = _past(self._history[eid],now-seconds)
                if p is not None:
                    hud[i:i+2] = (x-p[0])/scale,(z-p[1])/scale
                    hud[12+i:14+i] = 1
            friends = [friend for friend in self.seats if friend!=eid]
            context = _ally_context(x,z,now,{friend:allies[friend] for friend in friends if friend in allies})
            if context is not None:
                nx,nz,cx,cz,count = context
                hud[7:9] = (nx-x)/100,(nz-z)/100
                hud[19:21] = 1
                hud[11],hud[23] = count/6,1
                if count:
                    hud[9:11] = (cx-x)/75,(cz-z)/75
                    hud[21:23] = 1
            ai = a.training_bots[eid]
            for j,other in enumerate((*friends,*self.rivals)):
                if j < TEAM_SIZE-1:
                    if other not in allies:
                        continue
                    other_tank = a.vehicles[other]
                    raw = other_tank.descriptor
                    if self.game_hud:
                        _, mx, mz = allies[other]
                        hp = round(other_tank.health / other_tank.max_health, 2)
                else:
                    if other not in ai.visible:
                        continue
                    seen = ai.known.get(other)
                    if seen is None or not 0 <= now-seen[1] <= FRESH_SECONDS:
                        continue
                    if self.game_hud:
                        if seen[1] < history[0][0]:
                            continue
                        mx, _, mz = seen[0]
                        snapshot = self._sightings[eid].get(other)
                        raw, hp = snapshot[1:] if snapshot and snapshot[0] == seen[1] else (None, None)
                    else:
                        other_tank = a.vehicles.get(other)
                        if other_tank is None:
                            continue
                        raw = other_tank.descriptor
                obs.marker_eids[row,j] = other
                obs.visible[row,j] = True
                self._put_card(obs,row,j+1,raw)
                if self.game_hud:
                    marker_fields(obs.public[row,j], x, z, mx, mz, hp)
        return obs


def tank_actor_step(policy, obs, hidden=None, *, slow_target=None, slow_goal=None):
    """One headless inference step. The caller routes controls only for obs.alive seats."""
    import torch
    from .neural_tank_policy import MEMORY

    if policy.card_schema_sha256 is not None and policy.card_schema_sha256 != obs.card_schema_sha256:
        raise ValueError('Tank policy and native room garage card schemas differ')
    def tensor(value):
        return torch.as_tensor(value,device=policy.device)
    with torch.inference_mode():
        alive, reset = tensor(obs.alive), tensor(obs.reset)
        h = torch.zeros((TEAM_SIZE,MEMORY),device=policy.device) if hidden is None else tensor(hidden)
        if h.shape != (TEAM_SIZE,MEMORY):
            raise ValueError('Expected seven recurrent seat states')
        h = torch.where((alive & ~reset)[:,None],h,0.)
        visible = tensor(obs.visible)
        wide = detail = None
        if obs.pixels is not None:
            from .neural_tank_scope import encode_pixels
            wide, detail = encode_pixels(policy, obs.pixels, TEAM_SIZE)
        elif obs.hud[:,24:28].any():
            raise ValueError('Camera observation bits require acquired player-view pixels')
        h,tokens = policy.actor.encode_context(wide,detail,tensor(obs.hud),None,tensor(obs.public),visible,h,
                                                tensor(obs.model_ids),tensor(obs.static),tensor(obs.known))
        h = torch.where(alive[:,None],h,0.)
        outputs = policy.actor.action_logits(h,tokens,visible,
            slow_target=None if slow_target is None else tensor(slow_target),
            slow_goal=None if slow_goal is None else tensor(slow_goal))
    return (h,*outputs)
