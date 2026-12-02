"""Fit conditional stock nominations witnessed while a frozen neural team plays."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from . import neural_blitz_choice_fit as choice
from .bot_elo_series import _run_lock
from .connection import atomic_write
from .neural_blitz_combat_ppo import CombatPolicy, SEATS, _actions, _observations


def _digest(data):
    return sha256(data).hexdigest()


def _read(path, parent_sha):
    raw = (path / 'choices.npz').read_bytes()
    stamp = (path / 'room.json').read_bytes()
    receipt = json.loads(stamp)
    batch_sha = _digest(raw)
    if (receipt['format'] != 'solbreaker-native-shadow-choices-v1' or receipt['weight_sha256'] != parent_sha
            or receipt['choices_sha256'] != batch_sha):
        raise ValueError('Shadow receipt, batch or frozen parent differs')
    with np.load(BytesIO(raw), allow_pickle=False) as batch:
        frames = len(batch['obs'])
        obs, mask, alive = _observations(batch['obs'], batch['mask'], batch['alive'], (frames, SEATS))
        target = _actions(batch['teacher_actions'], alive.shape)
    known = target > 0
    if (frames < 1 or ((target != -1) & ~known).any() or (target > SEATS).any()
            or not mask[known, target[known]].all() or not alive[known].all()
            or (mask[known, 1:].sum(-1) < 2).any()):
        raise ValueError('Shadow labels must be unknown or witnessed legal multi-slot nominations')
    previous = obs[..., 7::3]
    if (not np.isin(previous, (0, 1)).all() or (previous.sum(-1) > 1).any()
            or (previous.astype(bool) & ~mask[..., 1:]).any()):
        raise ValueError('Inconsistent visible previous nomination')
    counts = receipt['counts']
    if (int(known.sum()) != counts['multi_option_nominations']
            or int((known & previous.any(-1)).sum()) != counts['with_previous']
            or counts['proposed_legal_at_observation'] < int(known.sum())
            or receipt.get('frames', frames) != frames or counts.get('frames', frames) != frames):
        raise ValueError('Frame or witnessed counts differ from the shadow receipt')
    use = alive & mask[..., 1:].any(-1)
    room = choice.RoomChoices(path.name, batch_sha, *(torch.from_numpy(x[use]) for x in (obs, mask, target)))
    return room, receipt, dict(room=path.name, case=receipt['case'], frames=frames, sha256=batch_sha,
                               receipt_sha256=_digest(stamp), game_assets_sha256=receipt.get('game_assets_sha256'),
                               max_label_lag_ticks=counts.get('max_label_lag_ticks'),
                               parity_check=receipt.get('reference_verified'))


def read_splits(train, validation, parent_sha):
    rooms, evidence = {}, {}
    batches, cases, openings, assets = set(), set(), {}, {}
    protocols = set()
    for split, paths in (('train', train), ('validation', validation)):
        rooms[split], evidence[split] = [], []
        for path in paths:
            room, receipt, record = _read(path, parent_sha)
            case = receipt['case']
            opening = (case['map'], case['seed'])
            full = (*opening, case['lineup'], case['side'])
            if room.digest in batches or full in cases or openings.setdefault(opening, split) != split:
                raise ValueError('Duplicate game or overlapping training and validation opening')
            batches.add(room.digest)
            cases.add(full)
            protocol = {k: receipt.get(k) for k in ('sources', 'protocol_sha256', 'game_build_sha256')}
            protocol['asset_receipts_present'] = 'game_assets_sha256' in receipt
            protocols.add(json.dumps(protocol, sort_keys=True))
            if 'game_assets_sha256' in receipt:
                k = (*opening, case['lineup'])
                if assets.setdefault(k, receipt['game_assets_sha256']) != receipt['game_assets_sha256']:
                    raise ValueError('Equivalent openings have conflicting game assets')
            rooms[split].append(room)
            evidence[split].append(record)
        if not any(r.witnessed.any() for r in rooms[split]):
            raise ValueError('Each split needs witnessed multi-option shadow nominations')
    if len(protocols) != 1:
        raise ValueError('Shadow evidence has mixed source, build or protocol fingerprints')
    return rooms, evidence, json.loads(protocols.pop())


@torch.inference_mode()
def stick_switch(rooms, parent, candidate):
    totals = dict(witnessed_with_visible_previous=0, stock_stick=0, stock_switch=0,
                  conditional_slot_changed=0, greedy_action_changed=0, opportunities_with_visible_previous=0,
                  all_previous_greedy_action_changed=0, all_previous_conditional_slot_changed=0)
    for key in ('parent', 'candidate'):
        totals[key] = dict(stick=0, switch=0, greedy_wait=0, agreement_on_stick=0, agreement_on_switch=0,
                           exact_slot_on_switch=0)
    for room in rooms:
        previous = room.obs[:, 7::3] > .5
        any_previous = previous.any(-1)
        if not any_previous.any():
            continue
        use = room.witnessed & any_previous
        witnessed = room.witnessed[any_previous]
        totals['opportunities_with_visible_previous'] += int(any_previous.sum())
        prior = previous[use].int().argmax(-1) + 1
        target = room.target[use]
        stay = target == prior
        totals['witnessed_with_visible_previous'] += len(prior)
        totals['stock_stick'] += int(stay.sum())
        totals['stock_switch'] += int((~stay).sum())
        predictions = []
        for key, model in (('parent', parent), ('candidate', candidate)):
            logits = choice.logits(model, room.obs[any_previous], room.mask[any_previous])
            all_rank, all_action = logits[:, 1:].argmax(-1) + 1, logits.argmax(-1)
            rank, action = all_rank[witnessed], all_action[witnessed]
            keep = rank == prior
            group = totals[key]
            group['stick'] += int(keep.sum())
            group['switch'] += int((~keep).sum())
            group['greedy_wait'] += int((action == 0).sum())
            group['agreement_on_stick'] += int((stay & keep).sum())
            group['agreement_on_switch'] += int((~stay & ~keep).sum())
            group['exact_slot_on_switch'] += int((~stay & (target == rank)).sum())
            predictions.append((all_rank, all_action))
        rank_changed = predictions[0][0] != predictions[1][0]
        action_changed = predictions[0][1] != predictions[1][1]
        totals['conditional_slot_changed'] += int(rank_changed[witnessed].sum())
        totals['greedy_action_changed'] += int(action_changed[witnessed].sum())
        totals['all_previous_conditional_slot_changed'] += int(rank_changed.sum())
        totals['all_previous_greedy_action_changed'] += int(action_changed.sum())
    return totals


def run(parent_path, train, validation, output, *, plan_path=None):
    raw = parent_path.read_bytes()
    parent_sha = _digest(raw)
    rooms, evidence, protocol = read_splits(train, validation, parent_sha)
    plan_digest = None
    if plan_path is not None:
        plan = plan_path.read_bytes()
        cases = json.loads(plan)['cases']
        observed = [dict(name=row['room'], **row['case']) for split in ('train', 'validation')
                    for row in evidence[split] if row['room'].startswith(split + '-')]
        if len(observed) != len(train) + len(validation) or cases != observed:
            raise ValueError('Shadow room lists differ from the frozen cohort plan')
        plan_digest = _digest(plan)
    parent, candidate = CombatPolicy.from_bytes(raw), CombatPolicy.from_bytes(raw)
    drift = choice.fit(candidate, rooms['train'])
    weights = candidate.to_bytes()
    candidate = CombatPolicy.from_bytes(weights)
    report = dict(format='solbreaker-native-shadow-fit-v1', parent_sha256=parent_sha, candidate_sha256=_digest(weights),
                  evidence=evidence, protocol=protocol, frozen_plan_sha256=plan_digest,
                  steps=choice.STEPS, score_weight_l1_change=drift,
                  max_legal_logit_drift_bound=choice.LOGIT_BOUND, trained_parameters=candidate.actor.score[-1].weight.numel(),
                  fit_source_sha256=_digest(Path(choice.__file__).read_bytes()),
                  adapter_source_sha256=_digest(Path(__file__).read_bytes()), torch_version=str(torch.__version__))
    for split, collection in rooms.items():
        report[split] = choice.score(collection, parent, candidate)
        report[split]['stick_switch'] = stick_switch(collection, parent, candidate)
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output):
        path = output / 'shadow-fit.json'
        data = (json.dumps(report, indent=2, allow_nan=False) + '\n').encode()
        if path.exists() and path.read_bytes() != data:
            raise ValueError('Output already contains a different shadow fit')
        atomic_write(output / (report['candidate_sha256'] + '.policy.npz'), weights)
        atomic_write(path, data)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('train', 'validation'):
        parser.add_argument('--' + name, type=Path, required=True, nargs='+')
    parser.add_argument('--plan', type=Path, help='Optional frozen train-NN / validation-NN cohort plan')
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.parent, args.train, args.validation, args.output, plan_path=args.plan)
    print(json.dumps(dict(candidate_sha256=result['candidate_sha256'], validation=result['validation']['summary'])))
