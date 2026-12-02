"""Temporary team discovery credit from the movement actor's own public observations."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .neural_arena import EGO


FADE_GAMES = 1024
GRID_SIZE = 16
MAX_NEW_CELLS = 8
COVERAGE_CREDIT = .012
CONTACT_CREDIT = .030


def fingerprint():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def discovery_credit(episode, match_index):
    """Credit observations at t to the transitions that ended there, never to a spawn."""
    if type(match_index) is not int or match_index < 0:
        raise ValueError('Expected a nonnegative training match index')
    obs, alive = episode['obs'], episode['alive']
    raw = episode['rewards']
    if (raw.ndim != 1 or not len(raw) or obs.shape[:2] != alive.shape or len(alive) != len(raw)
            or obs.shape[2] < len(EGO)):
        raise ValueError('Expected one observation and public outcome per team frame')
    weight = max(0., 1. - match_index / FADE_GAMES)
    result = raw.copy()
    contact = (alive & (obs[..., EGO.index('visible_count_over_7')] > 0)).any(axis=1)
    contacts = np.flatnonzero(contact)
    first = int(contacts[0]) if contacts.size else len(raw)
    xy = obs[..., [EGO.index('map_x'), EGO.index('map_z')]]
    cell = np.clip(np.floor((xy + 1) * (GRID_SIZE / 2)), 0, GRID_SIZE - 1).astype(np.int32)
    ids = cell[..., 0] * GRID_SIZE + cell[..., 1]
    visited = set(ids[0, alive[0]].tolist())
    covered = 0
    for frame in range(1, first):
        current = set(ids[frame, alive[frame]].tolist())
        new = min(MAX_NEW_CELLS - covered, len(current - visited))
        result[frame - 1] += weight * COVERAGE_CREDIT * new / MAX_NEW_CELLS
        covered += new
        if covered == MAX_NEW_CELLS:
            break
        visited.update(current)
    contact_credit = 0.
    if 0 < first < len(raw):
        # A later sighting still earns credit. No other sighting in this game pays.
        elapsed = obs[first, alive[first], EGO.index('elapsed_fraction')][0]
        contact_credit = CONTACT_CREDIT * (1 - .5 * float(np.clip(elapsed, 0, 1)))
        result[first - 1] += weight * contact_credit
    return dict(episode, rewards=result), dict(
        weight=weight, coverage_reward=weight * COVERAGE_CREDIT * covered / MAX_NEW_CELLS,
        contact_reward=weight * contact_credit, new_cells_credited=covered, sampled_contact=bool(contacts.size))
