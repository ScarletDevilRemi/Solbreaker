"""Warm-start only from observed opening motion matched to reachable native actions."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def motion_label(samples, start, destinations, legal, horizon=4.0):
    """Use one continuous observed path. Reject turns, missing updates and ambiguous headings."""
    if not samples or abs(samples[0][0] - start) > 0.25:
        return None
    points = [row for row in samples if start - 0.25 <= row[0] <= start + horizon + 0.15]
    if not points or points[-1][0] < start + horizon - 0.15:
        return None
    path = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(path)) or np.any(np.diff(path[:, 0]) <= 0) or np.max(np.diff(path[:, 0])) > 0.5:
        return None
    relative = path[:, 1:3] - path[0, 1:3]
    distance = np.linalg.norm(relative[-1])
    if np.max(np.linalg.norm(relative, axis=1)) < 1.0:
        return 0
    if distance < 5.0 or np.linalg.norm(np.diff(relative, axis=0), axis=1).sum() > 1.15 * distance:
        return None
    direction = relative[-1] / distance
    vectors = destinations[:, [0, 2]] - destinations[0, [0, 2]]
    lengths = np.linalg.norm(vectors, axis=1)
    available = np.flatnonzero(legal & (lengths >= 4.0))
    if not len(available):
        return None
    cosines = (vectors[available] @ direction) / lengths[available]
    best = np.argmax(cosines)
    if cosines[best] < math.cos(math.radians(23.0)) or np.sum(cosines >= cosines[best] - 0.035) > 1:
        return None
    return int(available[best])


def warm_start(game, data_dir, output_dir, *, seed=83175, steps=12):
    import torch
    from torch.nn import functional as F
    from .map_catalog import load_map_spec
    from .bot_replay_spawns import match_spawns
    from .neural_arena import opening_observations
    from .neural_ppo import NeuralPolicy
    from .bot_elo_series import _save

    source, output = Path(data_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'model.npz').exists():
        raise ValueError('Choose a new directory to preserve the previous warm start')

    def read(name):
        return json.loads((source / name).read_bytes())

    split = read('training-report.json')['split']
    train = set(split['train'])
    if any(train.intersection(v) for k, v in split.items() if k != 'train' and isinstance(v, list)):
        raise ValueError('Overlapping training and held-out replay IDs')
    allies = (
        read('team-activity-validated.json')
        if (source / 'team-activity-validated.json').is_file()
        else read('team-activity.json')
    )
    owners = {r['id']: r for r in read('trajectories.json')['matches']}
    observations, masks, actions, labels = [], [], [], []
    for match in allies['matches']:
        ident = match['id']
        if ident not in train:
            continue
        owner = owners[ident]
        tracks = [owner, *match['allies']]
        team, key, start = owner['team'], owner['map'], owner['evidence']['period_start']
        if len(tracks) != 7 or any((r['team'], r['map']) != (team, key) for r in tracks):
            continue
        pads = {1: [None] * 7, 2: [None] * 7}
        for i, track in enumerate(tracks):
            t, x, z = track['segments'][0][0]
            if abs(t - start) <= 0.25:
                pads[team][i] = (abs(t - start), x, z)
        spec, details = match_spawns(load_map_spec(game, key), pads)
        if details[str(team)]['source'] != 'verified_countdown_scene_pads':
            continue
        opening = opening_observations(game, key, seed, 0, team, map_spec=spec)
        for slot, track in enumerate(tracks):
            origin = opening['goals'][slot, 0, [0, 2]]
            if np.linalg.norm(origin - pads[team][slot][1:]) > 0.35:
                continue
            action = motion_label(track['segments'][0], start, opening['goals'][slot], opening['mask'][slot])
            if action is None:
                continue
            observations.append(opening['obs'][slot])
            masks.append(opening['mask'][slot])
            actions.append(action)
            labels.append(dict(training_replay=ident, map=key, friendly_slot=slot, action=action))
    if not actions:
        raise ValueError('No continuous opening motion matched a uniquely reachable native option')
    torch.set_num_threads(1)
    model = NeuralPolicy(seed=seed)
    opt = torch.optim.Adam(model.actor.parameters(), lr=0.0003)
    obs = torch.from_numpy(np.stack(observations))[None]
    mask = torch.from_numpy(np.stack(masks))[None]
    y = torch.tensor(actions)

    def objective():
        logits, _ = model.actor.sequence(obs, mask)
        return F.cross_entropy(logits[0], y)

    before = float(objective().detach())
    for _ in range(steps):
        opt.zero_grad()
        loss = objective()
        loss.backward()
        opt.step()
    model.save(output / 'model.npz')
    report = dict(
        examples=len(y),
        training_matches=len({x['training_replay'] for x in labels}),
        scope='Start-of-match movement only, Tier X simulated vehicles on verified friendly replay pads',
        supervised_steps=steps,
        cross_entropy_before=before,
        cross_entropy_after=float(objective().detach()),
        seed=seed,
        parameters=model.parameter_counts(),
        labels=labels,
        model_sha256=hashlib.sha256((output / 'model.npz').read_bytes()).hexdigest(),
    )
    _save(output / 'report.json', report)
    return report
