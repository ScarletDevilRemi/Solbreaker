"""Spawn reachability to an Encounter circle on the ordinary directed driving graph."""
import numpy as np


def reachable_starts(nav, point, positions):
    """Return the selected actors that can route to any legal in-circle cell.

    Run once during arena loading. Shared chassis masks use one reverse flood.
    Obstacle clearance, diagonal corners and uphill permissions come from the
    same edge bits that the ordinary A* planner follows.
    """
    x = nav.bounds[0] + (np.arange(nav.nx) + .5) * nav.cell
    z = nav.bounds[1] + (np.arange(nav.nz) + .5) * nav.cell
    inside = (x - point.position[0])**2 + (z[:, None] - point.position[2])**2 <= point.radius**2
    endpoints = (inside & nav.walkable).ravel()
    reached = set()
    profiles = {}
    for entity, position in positions.items():
        if point.contains(position):
            reached.add(entity)
            continue
        start = nav.nearest(position, entity=entity)
        if start is not None:
            key = (id(nav.actor_terrain_cells.get(entity)), id(nav.actor_climb_edges.get(entity)))
            profiles.setdefault(key, []).append((entity, start))

    for members in profiles.values():
        actor = members[0][0]
        terrain = nav.actor_terrain_cells.get(actor)
        climb = nav.actor_climb_edges.get(actor)
        visited = endpoints.copy() if terrain is None else endpoints & terrain
        edges = nav._edges if climb is None else nav._edges & climb
        frontier = np.flatnonzero(visited)
        starts = [start for _, start in members]
        levels = 0
        while len(frontier) and not np.all(visited[starts]):
            following = []
            for bit, (dx, dz, _) in enumerate(nav.NEIGHBOURS):
                previous = frontier - (dx + dz * nav.nx)
                previous = previous[(previous >= 0) & (previous < visited.size)]
                # Edges on the map boundary also exclude row wraparound.
                additions = previous[~visited[previous] & ((edges[previous] & (1 << bit)) != 0)]
                visited[additions] = True
                following.append(additions)
            frontier = np.concatenate(following)
            levels += 1
            if levels % 16 == 0:
                yield
        reached.update(entity for entity, start in members if visited[start])
        yield
    return reached
