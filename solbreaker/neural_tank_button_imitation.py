"""Imitate the ordinary game's executed drive and turn inputs from headless room observations."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bot_elo_series import _run_lock, _save
from .connection import atomic_write
from .neural_tank_policy import FAST_CLASSES, FAST_HEADS, TankPolicy
from .neural_tank_room_view import TankRoomObservation, tank_actor_step

AXES = ('drive', 'turn')
CATEGORIES = (('reverse', 'neutral', 'forward'), ('left', 'neutral', 'right'))
FIRST = sum(FAST_CLASSES[:FAST_HEADS.index('drive')])
ROWS = slice(FIRST, FIRST + 6)
SEED, EPOCHS, STEPS, BATCH = 811213, 16, 96, 256
RATE = .003


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass
class Room:
    features: torch.Tensor
    actions: torch.Tensor
    valid: torch.Tensor
    prior: torch.Tensor
    receipt: dict


@torch.no_grad()
def extract(policy, arrays, receipt):
    """Cache the actual fast layer's inputs with complete, separately reset seat histories."""
    from .neural_tank_room_demos import expand_cards

    ticks, alive = arrays['tick'], arrays['alive']
    if (not len(ticks) or ticks[0] != 1 or not np.all(np.diff(ticks) == 6)
            or np.any(arrays['hud'][:, :, 24:28]) or policy.card_schema_sha256 != receipt['card_schema_sha256']):
        raise ValueError('Expected contiguous 10 Hz masked-pixel demonstrations with matching card schema')
    valid = alive[:, :, None] & arrays['label_mask']
    keep = valid.any(axis=2)
    if not keep.any():
        raise ValueError('Room has no verified button labels')
    records = torch.empty((int(keep.sum()), policy.actor.controls.in_features))
    previous = np.full(arrays['actions'].shape[1:], -1, np.int64)
    prior = np.full_like(arrays['actions'], -1)
    h = target = goal = None
    empty_markers = np.zeros((7, 13, 16), np.float32)
    players = np.arange(7)
    markers = np.full((7, 13), -1, np.int64)
    offset = 0
    current = None

    def cache_inputs(_layer, args):
        nonlocal offset
        n = int(current.sum())
        records[offset:offset+n].copy_(args[0][current].cpu())
        offset += n

    handle = policy.actor.controls.register_forward_pre_hook(cache_inputs)
    try:
        for i in range(len(ticks)):
            current = torch.as_tensor(keep[i], device=policy.device)
            previous[~alive[i] | arrays['reset'][i]] = -1
            prior[i] = previous
            previous = np.where(valid[i], arrays['actions'][i], -1)
            if not alive[i].any():
                continue
            ids, static, known = expand_cards(arrays, i)
            public = arrays['public'][i] if 'public' in arrays else empty_markers
            obs = TankRoomObservation(players, markers, arrays['hud'][i], public, arrays['visible'][i],
                                      ids, static, known, alive[i], arrays['reset'][i], policy.card_schema_sha256)
            slow = i % 10 == 0
            if not slow and target is not None:
                slot = (target - 1).clamp_min(0).cpu().numpy()
                retained = obs.visible[players, 6+slot] & obs.alive & ~obs.reset
                target = torch.where(torch.as_tensor(retained, device=policy.device), target, 0)
            if not slow and (target is None or goal is None):
                raise ValueError('Room had no live actor at its initial decision')
            h, targets, goals, _ = tank_actor_step(policy, obs, h, slow_target=None if slow else target,
                                                   slow_goal=None if slow else goal)
            if slow:
                target, goal = targets.argmax(1), goals.argmax(1)
    finally:
        handle.remove()
    if offset != len(records):
        raise RuntimeError('Captured fast inputs and verified labels disagree')
    return Room(records, torch.as_tensor(arrays['actions'][keep], dtype=torch.long),
                torch.as_tensor(valid[keep]), torch.as_tensor(prior[keep], dtype=torch.long), receipt)


def counts(rooms):
    by_room = torch.stack([torch.stack([torch.bincount(r.actions[r.valid[:, j], j], minlength=3)
                                        for j in range(2)]) for r in rooms])
    fractions = by_room / by_room.sum(dim=2, keepdim=True).clamp_min(1)
    return by_room.sum(0), fractions.mean(dim=0)


def scaling(rooms):
    mean = torch.zeros(rooms[0].features.shape[1], dtype=torch.float64)
    second = torch.zeros_like(mean)
    for r in rooms:
        for chunk in r.features.split(2048):
            values = chunk.double()
            mean += values.sum(0) / (len(r.features) * len(rooms))
            second += values.square().sum(0) / (len(r.features) * len(rooms))
    return mean.float(), (second - mean.square()).clamp_min(0).sqrt().clamp_min(.04).float()


class Readout(nn.Module):
    """Only these six rows are trainable. Standardization folds into the exported actor."""
    def __init__(self, policy, mean, scale):
        super().__init__()
        base = policy.actor.controls
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.layer = nn.Linear(base.in_features, 6)
        with torch.no_grad():
            self.layer.weight.copy_(base.weight[ROWS] * scale)
            self.layer.bias.copy_(base.bias[ROWS] + base.weight[ROWS] @ mean)

    def forward(self, features):
        return self.layer((features - self.mean) / self.scale).reshape(-1, 2, 3)

    @torch.no_grad()
    def install(self, policy):
        layer = policy.actor.controls
        weights = self.layer.weight / self.scale
        layer.weight[ROWS].copy_(weights)
        layer.bias[ROWS].copy_(self.layer.bias - weights @ self.mean)


def criterion(logits, labels, valid, weights):
    losses = [F.cross_entropy(logits[valid[:, j], j], labels[valid[:, j], j], weight=weights[j])
              for j in range(2) if valid[:, j].any()]
    if not losses:
        raise ValueError('No eligible executed buttons in batch')
    return torch.stack(losses).mean()


def _metrics(confusion):
    values = confusion.double()
    support = values.sum(1)
    recall = values.diag() / support.clamp_min(1)
    return dict(confusion=confusion.tolist(), n=int(support.sum()),
                accuracy=float(values.diag().sum()/support.sum()) if support.sum() else None,
                balanced_accuracy=float(recall[support>0].mean()) if (support>0).any() else None,
                recall=[float(v) if c else None for v, c in zip(recall, support, strict=True)])


@torch.no_grad()
def evaluate(rooms, predict):
    tables = []
    joint = []
    for r in rooms:
        p = predict(r)
        cross = torch.stack([torch.bincount(3*r.actions[r.valid[:, j], j]+p[r.valid[:, j], j],
                                            minlength=9).reshape(3, 3) for j in range(2)])
        tables.append(cross)
        both = r.valid.all(1)
        if both.any():
            joint.append(float((p[both] == r.actions[both]).all(1).float().mean()))
    per = [{name:_metrics(table[j]) for j, name in enumerate(AXES)} for table in tables]
    means = {}
    for name in AXES:
        means[name] = {}
        for key in ('accuracy', 'balanced_accuracy'):
            values = [v[name][key] for v in per if v[name][key] is not None]
            means[name][key] = float(np.mean(values)) if values else None
    return dict(by_room=per, equal_room=means, joint_accuracy_equal_room=float(np.mean(joint)) if joint else None,
                pooled={name:_metrics(sum(table[j] for table in tables)) for j,name in enumerate(AXES)})


def evaluate_policy(rooms, policy):
    def predicted(r):
        return torch.cat([policy.actor.controls(x)[:,ROWS].reshape(-1,2,3).argmax(2)
                          for x in r.features.split(4096)])
    return evaluate(rooms, predicted)


def baselines(rooms, majority):
    choice = torch.as_tensor(majority)
    return dict(train_majority=evaluate(rooms, lambda r:choice.expand_as(r.actions)),
                neutral=evaluate(rooms, lambda r:torch.ones_like(r.actions)),
                previous_teacher_button=evaluate(rooms, lambda r:torch.where(r.prior<0, choice, r.prior)),
                teacher=evaluate(rooms, lambda r:r.actions))


def minibatch(rooms, rng):
    sizes = rng.multinomial(BATCH, np.full(len(rooms), 1/len(rooms)))
    blocks = [(r, rng.integers(len(r.features), size=n)) for r,n in zip(rooms,sizes,strict=True) if n]
    return tuple(torch.cat([getattr(r,key)[ids] for r,ids in blocks]) for key in ('features','actions','valid'))


def tiny_check(rooms, policy):
    # First distinct observed input per valid joint class, then a second pass for a second per class.
    selected, used, raw = Counter(), set(), []
    for limit in (1,2):
        for r in rooms:
            eligible = torch.where(r.valid.all(1))[0]
            codes = r.actions[eligible,0]*3+r.actions[eligible,1]
            for pair in range(9):
                if selected[pair] >= limit:
                    continue
                for i in eligible[codes == pair].tolist():
                    x = r.features[i]
                    stamp = x.numpy().tobytes()
                    if stamp not in used:
                        raw.append((x, r.actions[i]))
                        used.add(stamp)
                        selected[pair] += 1
                        break
    if not raw:
        return dict(rows=0)
    x, y = (torch.stack(items) for items in zip(*raw, strict=True))
    head = Readout(policy, x.mean(0), x.std(0, unbiased=False).clamp_min(.04))
    optimizer = torch.optim.Adam(head.parameters(), lr=.03)
    mask, weights = torch.ones_like(y,dtype=torch.bool), torch.ones(2,3)
    def metrics():
        with torch.no_grad():
            logits = head(x)
            return dict(loss=float(criterion(logits,y,mask,weights)),
                        axis_correct=(logits.argmax(2)==y).sum(0).tolist())
    before = metrics()
    for _ in range(256):
        optimizer.zero_grad(set_to_none=True)
        criterion(head(x), y, mask, weights).backward()
        optimizer.step()
    return dict(rows=len(x), joint_label_counts={str(k):v for k,v in selected.items()},
                before=before, after=metrics(), updates=256)


def dataset(demos):
    plan = json.loads((demos/'plan.json').read_bytes())
    cases = plan['cases']
    groups = {}
    for case in cases:
        key = (case['map'], case['seed'], case['lineup'])
        split = case['split']
        if split not in ('train','validation','test') or groups.setdefault(key,split) != split:
            raise ValueError('An opening cannot be shared across dataset partitions')
    if set(groups.values()) != {'train','validation','test'}:
        raise ValueError('Require separate whole-room training, validation and test partitions')
    return cases


def read_split(demos, cases, role, policy):
    from .neural_tank_room_demos import load_room
    selected = []
    for i, case in enumerate(cases):
        if case['split'] == role:
            receipt, arrays = load_room(demos, i)
            if receipt['case'] != case:
                raise ValueError('Room receipt does not match the selected partition')
            selected.append(extract(policy, arrays, receipt))
    return selected


def evidence(rooms):
    return [{k:r.receipt[k] for k in ('case','trajectory_sha256','entry_sha256')} for r in rooms]


@torch.no_grad()
def preservation(before, after, rooms):
    a,b = before.state_dict(),after.state_dict()
    changed = []
    for k,v in a.items():
        if not torch.equal(v,b[k]):
            changed.append(k)
            if k not in ('actor.controls.weight','actor.controls.bias') or not (
                    torch.equal(v[:FIRST], b[k][:FIRST]) and torch.equal(v[FIRST+6:],b[k][FIRST+6:])):
                raise RuntimeError(f'Unrelated checkpoint tensor changed: {k}')
    keep = torch.ones(before.actor.controls.out_features,dtype=torch.bool)
    keep[ROWS] = False
    checked,changed_choices,max_delta = 0,0,0.
    for room in rooms:
        for x in room.features.split(4096):
            prev,post = before.actor.controls(x), after.actor.controls(x)
            max_delta=max(max_delta,float((prev[:,keep]-post[:,keep]).abs().max()))
            for name,left,right in zip(FAST_HEADS,prev.split(FAST_CLASSES,1),post.split(FAST_CLASSES,1),strict=True):
                if name not in AXES:
                    changed_choices += int((left.argmax(1)!=right.argmax(1)).sum())
            checked += len(x)
    if max_delta or changed_choices:
        raise RuntimeError('Unrelated fast logits changed on identical observations')
    return dict(changed_tensors=changed, trained_rows=[FIRST,FIRST+6], trainable_parameters=1362,
                fixed_state_rows_checked=checked, other_fast_argmax_changes=changed_choices,
                max_other_fast_logit_delta=max_delta, unchanged_slow_heads=True, unchanged_recurrence=True)


def _binding(demos, initial):
    directory = Path(__file__).parent
    sources = ('neural_tank_button_imitation', 'neural_tank_rooms', 'neural_tank_policy',
               'neural_tank_room_view', 'neural_tank_room_demos')
    return dict(format='solbreaker-tank-button-imitation-v1', demo_plan_sha256=digest(demos/'plan.json'),
                initial_sha256=digest(initial), schedule=dict(seed=SEED, epochs=EPOCHS, steps=STEPS,
                minibatch=BATCH, learning_rate=RATE, equal_room_sampling=True, class_weight='inverse sqrt'),
                source_sha256={name:digest(directory/(name+'.py')) for name in sources},
                torch_version=str(torch.__version__), feature_scale_floor=.04,
                selection='maximum mean per-room per-axis balanced accuracy; earliest epoch wins ties',
                fast_hz=10, tactical_hz=1, heads=list(AXES), class_order=CATEGORIES)


def _fit(demos, initial, out):
    binding = _binding(demos, initial)
    # JSON canonical comparison includes the tuple-to-list normalization.
    binding = json.loads(json.dumps(binding))
    plan_path = out/'protocol.json'
    if plan_path.exists():
        if json.loads(plan_path.read_bytes()) != binding:
            raise ValueError('Existing output belongs to a different protocol')
    elif any(p.name != '.elo-series.lock' for p in out.iterdir()):
        raise ValueError('Start imitation in a fresh output directory')
    _save(plan_path,binding)
    cases = dataset(demos)
    policy = TankPolicy.load(initial).eval()
    train,dev = (read_split(demos,cases,k,policy) for k in ('train','validation'))
    source = dict(train=evidence(train), validation=evidence(dev))
    if (out/'training.json').exists():
        done = json.loads((out/'training.json').read_bytes())
        if done['sources'] != source or done['student_sha256'] != digest(out/'student.npz'):
            raise ValueError('Completed imitation artifacts differ from their receipts')
        return done
    counts_all, freq = counts(train)
    if (counts_all.sum(1)==0).any():
        raise ValueError('No training labels for an action axis')
    majority = freq.argmax(1).tolist()
    class_weights = torch.where(freq>0, freq.clamp_min(1e-8).rsqrt(), 0.)
    mean,scale = scaling(train)
    head = Readout(policy, mean, scale)
    optimizer = torch.optim.Adam(head.parameters(), lr=RATE)
    known = tiny_check(train,policy)
    print('Tiny train-only diagnostic:',json.dumps(known),flush=True)
    history = []
    best_score = -1.
    best_epoch = 0
    best = None
    checkpoint = out/'epoch.pt'
    pin = dict(protocol_sha256=digest(plan_path), sources=source)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['binding'] != pin:
            raise ValueError('Saved epoch differs from verified native inputs')
        head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['adam'])
        history,best,best_epoch,best_score = (state[k] for k in ('history','best','best_epoch','best_score'))
    for epoch in range(len(history)+1,EPOCHS+1):
        rng = np.random.default_rng([SEED,epoch])
        for _ in range(STEPS):
            x,y,valid = minibatch(train,rng)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x),y,valid,class_weights)
            loss.backward()
            optimizer.step()
        result = evaluate(dev, lambda r:head(r.features).argmax(2))
        scores=[result['equal_room'][axis]['balanced_accuracy'] for axis in AXES]
        if None in scores:
            raise ValueError('Validation split has no labels for one axis')
        score = float(np.mean(scores))
        history.append(dict(epoch=epoch,balanced_accuracy=scores,selection_score=score))
        if score > best_score:
            best_score,best_epoch=score,epoch
            best = {k:v.detach().clone() for k,v in head.state_dict().items()}
        blob = io.BytesIO()
        torch.save(dict(binding=pin,head=head.state_dict(),adam=optimizer.state_dict(),history=history,
                        best=best,best_epoch=best_epoch,best_score=best_score),blob)
        atomic_write(checkpoint,blob.getvalue())
        print(f'Epoch {epoch}/{EPOCHS}: validation mean balanced accuracy {score:.4f}',flush=True)
    if best is None:
        raise ValueError('Validation did not select a finite epoch')
    head.load_state_dict(best)
    head.install(policy)
    policy.save(out/'student.npz')
    student = TankPolicy.load(out/'student.npz',expected_card_schema_sha256=policy.card_schema_sha256).eval()
    if digest(initial) != binding['initial_sha256']:
        raise ValueError('Warm start changed during fitting')
    initial_policy = TankPolicy.load(initial,expected_card_schema_sha256=policy.card_schema_sha256).eval()
    report = dict(protocol_sha256=digest(plan_path),student_sha256=digest(out/'student.npz'),sources=source,
                  epochs=history,best_epoch=best_epoch,optimizer_updates=EPOCHS*STEPS,
                  actor_parameters=sum(p.numel() for p in student.actor.parameters()),
                  known_batch=known,train_counts=counts_all.tolist(),train_majority=majority,
                  validation=dict(student=evaluate_policy(dev,student),initial=evaluate_policy(dev,initial_policy),
                                  **baselines(dev,majority)),integrity=preservation(initial_policy,student,dev))
    _save(out/'training.json',report)
    return report


def _test(demos,initial,out):
    plan = json.loads((out/'protocol.json').read_bytes())
    if plan != json.loads(json.dumps(_binding(demos,initial))):
        raise ValueError('Cannot evaluate an unbound student')
    fit = json.loads((out/'training.json').read_bytes())
    student_path = out/'student.npz'
    if digest(student_path) != fit['student_sha256'] or digest(out/'protocol.json') != fit['protocol_sha256']:
        raise ValueError('Selected model or protocol differs from the completed fit')
    initial_policy = TankPolicy.load(initial).eval()
    student = TankPolicy.load(student_path,expected_card_schema_sha256=initial_policy.card_schema_sha256).eval()
    test = read_split(demos,dataset(demos),'test',initial_policy)
    report = dict(student_sha256=fit['student_sha256'], sources=evidence(test), train_report_sha256=digest(out/'training.json'),
                  student=evaluate_policy(test,student), initial=evaluate_policy(test,initial_policy),
                  **baselines(test,fit['train_majority']),integrity=preservation(initial_policy,student,test))
    target = out/'holdout.json'
    if target.exists() and json.loads(target.read_bytes()) != report:
        raise ValueError('Existing holdout result differs')
    _save(target,report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit','score'))
    for name in ('demos','initial','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args(argv)
    demos, initial, out = [p.resolve() for p in (args.demos,args.initial,args.output)]
    if out.is_relative_to(demos) or initial.is_relative_to(out) or out in demos.parents:
        parser.error('Select an output directory separate from source demonstrations and checkpoint')
    torch.set_num_threads(1)
    if args.command == 'fit':
        out.mkdir(parents=True,exist_ok=True)
    with _run_lock(out):
        result = (_fit if args.command=='fit' else _test)(demos,initial,out)
    print(json.dumps(dict(student_sha256=result['student_sha256'], report=str(out/(
        'training.json' if args.command=='fit' else 'holdout.json')))),flush=True)


if __name__=='__main__':
    main()
