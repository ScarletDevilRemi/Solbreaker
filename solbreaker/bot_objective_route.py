"""Candidate-only intermediate Encounter goals on the existing directed navigation graph."""
from collections import deque
from dataclasses import dataclass, field
import math

from .bot_orders import Order


@dataclass
class _Plan:
    key: tuple
    start: int
    preferred: int
    best: int
    best_distance: tuple
    frontier: deque
    parents: dict
    path: list = field(default_factory=list)
    cursor: int = 0
    next_rejoin: float = 0.


class ObjectiveRoutes:
    """Find a connected approach and give its short legs to the normal driver."""
    NODES_PER_DECISION = 256
    LEG_CELLS = 10

    def __init__(self):
        self.plans = {}
        self.directions = {}

    def _search(self, nav, eid, plan, blocked, circle):
        nx = nav.nx
        pz,px = divmod(plan.preferred,nx)
        cx = (circle.position[0]-nav.bounds[0])/nav.cell-.5
        cz = (circle.position[2]-nav.bounds[1])/nav.cell-.5
        radius2 = (circle.radius/nav.cell)**2
        climb = nav.actor_climb_edges.get(eid)
        if nx not in self.directions:
            self.directions[nx] = [tuple((dx+dz*nx, dx, dz) for i,(dx,dz,_) in enumerate(nav.NEIGHBOURS)
                                         if mask & (1<<i)) for mask in range(256)]
        edges = self.directions[nx]
        for _ in range(self.NODES_PER_DECISION):
            if not plan.frontier:
                break
            node = plan.frontier.popleft()
            if node == plan.preferred:
                plan.best = node
                plan.frontier.clear()
                break
            mask = int(nav._edges[node])
            if climb is not None:
                mask &= int(climb[node])
            for offset,dx,dz in edges[mask]:
                nxt = node+offset
                if nxt in plan.parents:
                    continue
                if blocked and (nxt in blocked or dx and dz and (node+dx in blocked or node+dz*nx in blocked)):
                    continue
                plan.parents[nxt] = node
                plan.frontier.append(nxt)
                z,x = divmod(nxt,nx)
                distance = ((x-cx)**2+(z-cz)**2 > radius2,(x-px)**2+(z-pz)**2)
                if distance < plan.best_distance:
                    plan.best,plan.best_distance = nxt,distance
        if plan.frontier:
            return
        end = plan.best
        while end is not None:
            plan.path.append(end)
            end = plan.parents[end]
        plan.path.reverse()
        plan.parents.clear()

    def order(self, director, bot, ai, now, desired, stock, stats):
        nav = director.navigation
        circle = director.arena.base_capture.point
        if nav is None or desired is None or desired.kind != 'capture' or circle.contains(bot.pose.position):
            return desired
        eid = bot.entity_id
        blocked = frozenset(n for n,till in ai.route_bad_cells.items() if till>now)
        # The original requested in-circle coordinate also defines the preferred
        # side of an approach when that coordinate has no walkable end cell.
        end = nav.node(desired.goal)
        if end is None:
            return desired
        key = (nav.generation,id(nav.actor_climb_edges.get(eid)),blocked,end,bot.death_at)
        plan = self.plans.get(eid)
        if plan is None or plan.key != key:
            start = nav.nearest(bot.pose.position,blocked=blocked,entity=eid)
            if start is None:
                return desired
            z,x = divmod(start,nav.nx)
            ez,ex = divmod(end,nav.nx)
            rank = (not circle.contains(nav.point(start)),(x-ex)**2+(z-ez)**2)
            plan = self.plans[eid] = _Plan(key,start,end,start,rank,deque([start]),{start:None},next_rejoin=now+10.)
            stats['route_plans'] += 1
        if not plan.path:
            self._search(nav,eid,plan,blocked,circle)
            if not plan.path:
                return desired
            stats['route_in_circle' if circle.contains(nav.point(plan.best)) else 'route_to_frontier'] += 1
        x,_,z = bot.pose.position
        def distance2(index):
            px,_,pz = nav.point(plan.path[index])
            return (px-x)**2+(pz-z)**2
        low = max(0,plan.cursor-self.LEG_CELLS)
        high = min(len(plan.path),plan.cursor+2*self.LEG_CELLS+1)
        nearest = min(range(low,high),key=distance2)
        if distance2(nearest) > (nav.cell*7.)**2 and now>=plan.next_rejoin:
            # A collision or other intervening order can move the vehicle off
            # this path. Rebuild from the real vehicle location on the next call.
            del self.plans[eid]
            stats['route_rejoins'] += 1
            return desired
        plan.cursor = nearest
        leg = min(len(plan.path)-1,nearest+self.LEG_CELLS)
        goal = nav.point(plan.path[leg])
        if leg == len(plan.path)-1 and circle.contains(goal):
            return Order('capture',goal,desired.stop_distance)
        if leg == len(plan.path)-1 and math.hypot(goal[0]-x,goal[2]-z)<=nav.cell*2.5:
            # The reachable component ends outside the circle. Leave this
            # vehicle available for ordinary combat and patrol at the frontier.
            return None if stock is not None and stock.kind=='capture' else stock
        stats['route_leg_orders'] += 1
        return Order('objective_approach',goal,1.)
