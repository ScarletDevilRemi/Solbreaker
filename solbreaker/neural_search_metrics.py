"""Measure a movement policy's opening from its sampled in-game observations."""
import math

import numpy as np

from .neural_arena import ACTION_DIM, EGO, OBS_DIM, TEAM_SIZE


def search_metrics(trajectory, decision_seconds):
    """Measure the learner team until its first sampled personal sighting.

    A sighting between decision frames may be absent from these observations.
    Distance sums horizontal chords between consecutive pre-contact samples
    of the same living seat. Inputs at the HUD clipping bounds are excluded.
    """
    obs, mask, alive, actions = (np.asarray(trajectory[key]) for key in ('obs', 'mask', 'alive', 'actions'))
    if (not math.isfinite(decision_seconds) or decision_seconds <= 0 or obs.ndim != 3
            or not len(obs) or obs.shape[1:] != (TEAM_SIZE, OBS_DIM)
            or mask.shape != (*obs.shape[:2], ACTION_DIM) or actions.shape != alive.shape
            or alive.shape != obs.shape[:2] or alive.dtype != bool or mask.dtype != bool
            or actions.dtype.kind not in 'iu' or np.any(actions < 0) or np.any(actions >= ACTION_DIM)
            or not np.all(np.take_along_axis(mask, actions[..., None], axis=2))):
        raise ValueError('Expected complete native team observations and legal movement choices')
    sight = obs[:, :, EGO.index('visible_count_over_7')]
    relative_flag = obs[:, :, [EGO.index('flag_dx_over_256'), EGO.index('flag_dz_over_256')]]
    if not np.isfinite(sight).all() or not np.isfinite(relative_flag).all():
        raise ValueError('Nonfinite search observation')
    visible = alive & (sight > 0)
    observations = np.flatnonzero(visible.any(axis=1))
    end = int(observations[0]) if len(observations) else len(alive)
    opening = alive[:end]
    living = int(opening.sum())
    moves = int((opening & (actions[:end] != 0)).sum())
    # A frame with only hold available is distinct from choosing hold over movement.
    optional = opening & mask[:end, :, 1:].any(-1)
    interval = opening[1:] & opening[:-1]
    offsets = relative_flag[:end]
    unclipped = (np.abs(offsets) < 2.).all(-1)
    measured = interval & unclipped[1:] & unclipped[:-1]
    delta = np.diff(offsets.astype(np.float64), axis=0) * 256.
    distance = float(np.linalg.norm(delta[measured], axis=1).sum())
    return dict(first_observed_contact_s=float(end * decision_seconds) if len(observations) else None,
                opening_seat_decisions=living, opening_move_decisions=moves,
                opening_hold_decisions=living - moves, opening_legal_move_opportunities=int(optional.sum()),
                opening_living_seat_intervals=int(interval.sum()), opening_displacement_intervals=int(measured.sum()),
                opening_sampled_displacement_m=distance,
                post_contact_blind_seat_decisions=int((alive[end:] & ~visible[end:]).sum()),
                visible_seat_decisions=int(visible.sum()), seats_ever_observed_contact=int(visible.any(axis=0).sum()))
