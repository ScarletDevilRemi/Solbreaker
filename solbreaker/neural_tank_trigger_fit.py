"""Fit and calibrate a direct Blitz button from native teacher intervals at their natural frequency."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .bot_elo_series import _run_lock, _save
from .neural_tank_button_imitation import dataset, digest, extract
from .neural_tank_control_fit import SLICES, changed_heads
from .neural_tank_policy import TankPolicy

FIRE = 4
RIDGES = (.1, 1., 10.)
MAX_PRESS_MULTIPLE = 8


def read_split(demos, cases, role, policy):
    from .neural_tank_control_demos import load_room
    features, labels, opportunity, refs = [], [], [], []
    for i, case in enumerate(cases):
        if case['split'] != role:
            continue
        receipt, data = load_room(demos, i)
        room = extract(policy, data, receipt)
        valid = data['alive'][..., None] & data['label_mask']
        keep = valid.any(axis=2)
        supervised = room.valid[:, FIRE]
        features.append(room.features[supervised])
        labels.append(room.actions[supervised, FIRE])
        # This player-visible slice is for reports only. All supervised states enter fitting.
        eligible = (data['hud'][:, :, 30] > .5) & data['visible'][:, :, 6:].any(axis=2)
        opportunity.append(eligible[keep][supervised.numpy()])
        refs.append(dict(case=case, trajectory_sha256=receipt['trajectory_sha256']))
    return torch.cat(features), torch.cat(labels), np.concatenate(opportunity), refs


def ordered_counts(scores, y):
    """Ties are one possible decision threshold and must be counted together."""
    order = np.argsort(-scores, kind='stable')
    values = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(values)), len(y)-1]
    predicted = ends + 1
    true = np.cumsum(y[order], dtype=np.int64)[ends]
    return values[ends], predicted, true


def metrics(logits, labels, threshold, decisions=None):
    scores, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    n = len(y)
    if not n:
        return dict(rows=0)
    if not np.isfinite(scores).all() or not np.isin(y, [0,1]).all():
        raise ValueError('Expected finite binary teacher scores')
    _, count, correct = ordered_counts(scores, y)
    positives = int(y.sum())
    pred = scores >= threshold if decisions is None else decisions
    tp = int(y[pred].sum())
    presses = int(pred.sum())
    p = np.exp(-np.logaddexp(0., -scores))
    return dict(rows=n, teacher_presses=positives, predicted_presses=presses,
                true_presses=tp, false_presses=presses-tp, misses=positives-tp,
                precision=tp/presses if presses else None, recall=tp/positives if positives else None,
                average_precision=float(np.sum(np.diff(np.r_[0,correct])*correct/count)/positives) if positives else None,
                prevalence=positives/n, mean_probability=float(np.mean(p)),
                log_loss=float(np.mean(np.logaddexp(0., scores) - y*scores)), brier=float(np.mean((p-y)**2)))


def select_threshold(scores, y):
    """Validation only: high precision/recall at a bounded number of predicted presses."""
    if not 0 < y.sum() < len(y):
        raise ValueError('Threshold selection requires both button states on held-out validation games')
    values, counts, true = ordered_counts(scores, y)
    eligible = np.flatnonzero(counts <= MAX_PRESS_MULTIPLE * y.sum())
    if len(eligible) == 0:
        return float(values[0]) + 1.e-4, 'no distinct nonzero operating point within budget'
    # Within the chosen workload, maximize F1. Earlier thresholds use fewer presses on ties.
    f1 = 2 * true[eligible] / (counts[eligible] + y.sum())
    if f1.max() > 0:
        i = eligible[np.argmax(f1)]
        reason = 'maximum validation F1 within press budget'
    else:
        i = eligible[np.argmin(np.abs(counts[eligible]-y.sum()))]
        reason = 'no true press within budget; closest nonzero teacher rate'
    level = (float(values[i])+float(values[i+1]))/2 if i+1 < len(values) else float(values[i])-1.e-4
    return level, reason


def logistic(z, labels, prior, ridge, x0):
    """Penalized Bernoulli likelihood over all frame-level labels, including every negative."""
    w = x0.detach().clone().requires_grad_()
    b = z.new_tensor(prior).requires_grad_()
    pos = labels.sum().item()
    y = labels.float()
    optimizer = torch.optim.LBFGS([w,b], lr=1., max_iter=45, tolerance_grad=2e-5,
                                  tolerance_change=1e-8, line_search_fn='strong_wolfe')
    def update():
        optimizer.zero_grad()
        scores = z @ w + b
        loss = F.binary_cross_entropy_with_logits(scores, y, reduction='sum')/pos + .5*ridge*w.square().sum()
        loss.backward()
        return loss
    optimizer.step(update)
    return w.detach(), b.detach()


def old_fire(policy):
    layer = policy.actor.controls
    block = SLICES[FIRE]
    w = layer.weight.detach()[block]
    b = layer.bias.detach()[block]
    return w[1] - w[0], b[1] - b[0]


def evaluate(x, y, opp, w, b, threshold, deployed=None):
    # Evaluate the deployed dot products in float32, the same precision as inference.
    logits = (x @ w + b).numpy()
    labels = y.numpy()
    with torch.no_grad():
        actions = (deployed.actor.controls(x)[:,SLICES[FIRE]].argmax(1).bool().numpy()
                   if deployed is not None else None)
    return dict(all=metrics(logits, labels, threshold, actions),
                loaded_with_visible_opponent=metrics(logits[opp], labels[opp], threshold,
                                                     actions[opp] if actions is not None else None))


def fit(demos, initial, out):
    cases = dataset(demos)
    plan_sha, base_sha = digest(demos/'plan.json'), digest(initial)
    policy = TankPolicy.load(initial).eval()
    if not policy.actor.game_hud:
        raise ValueError('Use the direct-control student with the game HUD enabled')
    x, y, opp, train_ids = read_split(demos, cases, 'train', policy)
    vx, vy, vopp, dev_ids = read_split(demos, cases, 'validation', policy)
    if not 0 < int(y.sum()) < len(y):
        raise ValueError('Need observed trigger presses and waits from training games')
    source_dir = Path(__file__).parent
    source_files = ('neural_tank_trigger_fit','neural_tank_control_fit','neural_tank_control_demos','neural_tank_policy',
                    'neural_tank_button_imitation','neural_tank_room_view','neural_tank_room_demos','neural_tank_game_hud')
    config = dict(demo_plan_sha256=plan_sha, parent_sha256=base_sha, train=train_ids, validation=dev_ids,
                  natural_binary_likelihood=True, ridges=list(RIDGES), max_validation_press_multiple=MAX_PRESS_MULTIPLE,
                  source_sha256={name:digest(source_dir/(name+'.py')) for name in source_files})
    p = out/'fit.json'
    if p.exists():
        old = json.loads(p.read_bytes())
        if old['protocol'] != config or old['student_sha256'] != digest(out/'student.npz'):
            raise ValueError('Use a fresh output for different data or protocol')
        return old
    if any(a.name != '.elo-series.lock' for a in out.iterdir()):
        raise ValueError('Use an empty output directory')
    prior = float(torch.log(y.sum() / (len(y)-y.sum())))
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(.12)
    z = (x - mean) / scale
    warm, warm_bias = old_fire(policy)
    warm_z = warm * scale
    warm_z = warm_z / warm_z.norm().clamp_min(1.)
    trials=[]
    # A two-scalar recalibration can retain more of the parent's ranking on sparse data.
    old_logits = x @ warm + warm_bias
    old_mean = old_logits.mean()
    old_std = old_logits.std(unbiased=False).clamp_min(.12)
    single = ((old_logits-old_mean)/old_std)[:,None]
    slope, intercept = logistic(single, y, prior, 1., x.new_ones(1))
    w = warm * slope[0] / old_std
    b = intercept + slope[0] * (warm_bias-old_mean)/old_std
    loss = metrics((vx@w+b).numpy(), vy.numpy(), 0.)['log_loss']
    trials.append((loss,'parent_logit_calibration',None,w,b))
    for ridge in RIDGES:
        w, b = logistic(z, y, prior, ridge, warm_z)
        w = w / scale
        b = b - w@mean
        loss = metrics((vx@w+b).numpy(), vy.numpy(), 0.)['log_loss']
        trials.append((loss,'recurrent_feature_readout',ridge,w,b))
    _, method, ridge, w, b = min(trials, key=lambda t:t[0])
    logits = (vx @ w+b).numpy()
    threshold, reason = select_threshold(logits, vy.numpy())
    # Preserve the calibrated logits as well as the operating point. The native actor uses argmax.
    deploy = TankPolicy.load(initial).eval()
    row = SLICES[FIRE].start
    with torch.no_grad():
        deploy.actor.controls.weight[row].zero_()
        deploy.actor.controls.bias[row].zero_()
        deploy.actor.controls.weight[row+1].copy_(w)
        deploy.actor.controls.bias[row+1].copy_(b-threshold)
    deploy.save(out/'student.npz')
    actual = TankPolicy.load(out/'student.npz').eval()
    changed = changed_heads(policy, actual, [FIRE])
    if changed != ['fire']:
        raise RuntimeError('Expected a single changed direct control')
    bw = torch.zeros_like(w)
    intercept = b.new_tensor(prior)
    result = dict(protocol=config,student_sha256=digest(out/'student.npz'),changed_heads=changed,
                  chosen_method=method, chosen_ridge=ridge, natural_logit_bias=float(b), operating_logit_threshold=threshold,
                  threshold_reason=reason, validation_candidates=[dict(method=t[1],ridge=t[2],log_loss=t[0]) for t in trials],
                  train_prior_logit=prior,
                  training=evaluate(x,y,opp,w,b,threshold,actual), validation=evaluate(vx,vy,vopp,w,b,threshold,actual),
                  validation_parent=evaluate(vx,vy,vopp,warm,warm_bias,0.,policy),
                  validation_prevalence_baseline=evaluate(vx,vy,vopp,bw,intercept,0.))
    _save(p,result)
    return result


def holdout(demos, initial, out):
    result = json.loads((out/'fit.json').read_bytes())
    config = result['protocol']
    if (digest(demos/'plan.json') != config['demo_plan_sha256'] or digest(initial) != config['parent_sha256'] or
            digest(out/'student.npz') != result['student_sha256']):
        raise ValueError('Held-out comparison requires the frozen fit and input plan')
    if any(digest(Path(__file__).with_name(k+'.py')) != h for k,h in config['source_sha256'].items()):
        raise ValueError('Source changed since the trigger fit')
    parent = TankPolicy.load(initial).eval()
    student = TankPolicy.load(out/'student.npz').eval()
    x, y, opp, refs = read_split(demos, dataset(demos), 'test', parent)
    w, _ = old_fire(student)
    b = w.new_tensor(result['natural_logit_bias'])
    left, right = old_fire(parent)
    records = dict(student_sha256=result['student_sha256'], test=refs,
                   student=evaluate(x,y,opp,w,b,result['operating_logit_threshold'],student),
                   parent=evaluate(x,y,opp,left,right,0.,parent),
                   prevalence_baseline=evaluate(x,y,opp,torch.zeros_like(w), w.new_tensor(result['train_prior_logit']), 0.))
    target = out/'holdout.json'
    if target.exists() and json.loads(target.read_bytes()) != records:
        raise ValueError('Previous holdout differs')
    _save(target, records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit','holdout'))
    for name in ('demos','initial','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    a=parser.parse_args()
    demos, initial, out = [p.resolve() for p in (a.demos,a.initial,a.output)]
    if out.is_relative_to(demos) or demos.is_relative_to(out) or initial.is_relative_to(out):
        parser.error('Use an output directory separate from the demonstrations and source actor')
    torch.set_num_threads(1)
    if a.command == 'fit':
        out.mkdir(parents=True, exist_ok=True)
    with _run_lock(out):
        result = (fit if a.command == 'fit' else holdout)(demos, initial, out)
    print(result['student_sha256'], flush=True)


if __name__ == '__main__':
    main()
