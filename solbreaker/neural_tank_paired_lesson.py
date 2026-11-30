"""Paired button training on generated flat tile boards, with no external image input."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .neural_aim_lesson import _generate
from .neural_player_view import original_rgb
from .neural_tank_lesson import Cases, _forward, _rgb
from .neural_tank_policy import TankPolicy


# Fixed before fitting. Each generator cycle has nine normal boards and three
# non-comparable special cases. Only the matched normal-board factorial is used.
PROTOCOL = dict(diagnostic_seed=670811, train_seed=670829, development_seed=670847,
                held_out_seed=670853, actor_seed=670867, batch_seed=670879,
                generated_boards=dict(diagnostic=4, train=24, development=12, held_out=24),
                diagnostic_updates=320, train_updates=600, boards_per_update=4,
                learning_rate=.001, gradient_clip=1., required_pair_margin=2.,
                thresholds='Fixed unmodified two-class argmax; no calibration',
                promotion_gate='16/16 known diagnostic; held-out balanced accuracy > 0.875 and all three '
                               'ready conditions correct on more than half of boards; cooldown specificity >= 0.95')
CONDITIONS = ('ready_center', 'ready_near_center', 'ready_offset_same_tile', 'reloading_center')


def _pixels(img):
    # Same observable pointer and original-image crop as neural_tank_lesson._cases.
    ys, xs = np.where((img == [55,243,245]).all(axis=-1))
    if len(xs) != 9:
        raise ValueError('Expected exactly one synthetic pointer')
    x, y = round(float(xs.mean())), round(float(ys.mean()))
    with Image.fromarray(img) as image:
        side = min(144, image.width, image.height)
        left, top = x-side//2, y-side//2
        crop = image.crop((left, top, left+side, top+side)).resize((72,72), Image.Resampling.BILINEAR)
        return _rgb(image.resize((192,108),Image.Resampling.BILINEAR)), _rgb(crop)


def _boards(folder, seed, count):
    manifest, truth = _generate(folder, seed, count)
    rows = json.loads(manifest.read_bytes())['segments']
    by_board = defaultdict(dict)
    for seg, row in zip(rows, truth, strict=True):
        if row['condition'] in CONDITIONS:
            with original_rgb(folder, seg['frames'][0]) as image:
                by_board[row['board']][row['condition']] = np.array(image, copy=True)
    views, crops, labels, identities = [], [], [], []
    for board, images in by_board.items():
        center, near, offset, cooldown = (images[key] for key in CONDITIONS)
        lamp = np.any(center != cooldown, axis=-1)
        y, x = np.nonzero(lamp)
        if not len(x) or x.min() < 98 or x.max() > 156 or y.min() < 1 or y.max() > 15:
            raise ValueError('Ready versus cooldown changed more than the generated board lamp')
        for ready in (True,False):
            for step, original in zip((0,1,3),(center,near,offset),strict=True):
                # Change only pixels empirically differing between the same centered
                # board's rendered ready and cooldown lamps, before either resize.
                image = original.copy()
                if not ready:
                    image[lamp] = cooldown[lamp]
                wide, crop = _pixels(image)
                views.append(wide); crops.append(crop)
                labels.append(int(ready and step < 3))
                identities.append(dict(board=board, ready=ready, offset=step,
                                       frame=sha256(image.tobytes()).hexdigest()))
    return Cases(torch.stack(views),torch.stack(crops),torch.empty(0),torch.tensor(labels),
                 identities,sha256(manifest.read_bytes()).hexdigest())


def _loss(logits):
    """Each row is one whole board, ordered ready/cooldown × centered/near/offset."""
    score = (logits[:,1]-logits[:,0]).reshape(-1,2,3)
    positive = score[:,0,:2]
    negative = torch.cat((score[:,0,2:3], score[:,1]), dim=1)
    classification = .5*(F.softplus(-positive).mean()+F.softplus(negative).mean())
    margin = PROTOCOL['required_pair_margin']
    spatial = F.softplus(margin-(positive-score[:,0,2:3])).mean()
    lamp = F.softplus(margin-(positive-score[:,1,:2])).mean()
    return classification + .8*spatial + .2*lamp


def _fit(cases, steps):
    policy = TankPolicy(seed=PROTOCOL['actor_seed'])
    opt = torch.optim.Adam(policy.actor.parameters(),lr=PROTOCOL['learning_rate'],foreach=False)
    rng = np.random.default_rng(PROTOCOL['batch_seed'])
    n = len(cases.rows)//6
    for _ in range(steps):
        boards = rng.choice(n, size=PROTOCOL['boards_per_update'], replace=False)
        ix = (6*boards[:,None]+np.arange(6)).ravel()
        _, _, logits = _forward(policy,cases,ix)
        loss = _loss(logits)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.actor.parameters(),PROTOCOL['gradient_clip'],error_if_nonfinite=True)
        opt.step()
    return policy


@torch.inference_mode()
def _score(policy,cases):
    logits = torch.cat([_forward(policy,cases,np.arange(i,min(i+24,len(cases.rows))))[2]
                        for i in range(0,len(cases.rows),24)])
    pred = logits.argmax(1).reshape(-1,2,3)
    truth = cases.fire.reshape(-1,2,3)
    right = (pred == truth)
    margin = (logits[:,1]-logits[:,0]).reshape(-1,2,3)
    positives, negatives = truth == 1, truth == 0
    recall = right[positives].float().mean().item()
    specificity = right[negatives].float().mean().item()
    n = len(pred)
    return dict(boards=n, frames=6*n, correct=int(right.sum()),
                diagnostic_four_conditions_correct=int(right[:,0].sum()+right[:,1,0].sum()),
                diagnostic_four_conditions_total=4*n, balanced_accuracy=(recall+specificity)/2,
                true_press=int((right & positives).sum()), false_wait=int((~right & positives).sum()),
                true_wait=int((right & negatives).sum()), false_press=int((~right & negatives).sum()),
                center_ready_correct=int(right[:,0,0].sum()), near_ready_correct=int(right[:,0,1].sum()),
                offset_ready_correct=int(right[:,0,2].sum()), cooldown_correct=int(right[:,1].sum()),
                ready_triplets_all_correct=int(right[:,0].all(dim=1).sum()),
                score_center_above_offset=int((margin[:,0,0]>margin[:,0,2]).sum()),
                mean_center_minus_offset_logit=float((margin[:,0,0]-margin[:,0,2]).mean()),
                always_wait_balanced=.5,ready_only_balanced=.875)


def run(output):
    out=Path(output)
    out.mkdir(parents=True,exist_ok=False)
    (out/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2)+'\n')
    started=time.monotonic()
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        cohorts={name:_boards(Path(tmp)/name,PROTOCOL[name+'_seed'],count)
                 for name,count in PROTOCOL['generated_boards'].items()}
    for field in ('board','frame'):
        partitions=[{row[field] for row in c.rows} for c in cohorts.values()]
        if sum(map(len,partitions))!=len(set.union(*partitions)):
            raise ValueError('Overlapping synthetic partitions')
    diagnostic=_fit(cohorts['diagnostic'],PROTOCOL['diagnostic_updates'])
    diagnostic.save(out/'known-batch.npz')
    known=_score(TankPolicy.load(out/'known-batch.npz'),cohorts['diagnostic'])
    candidate=_fit(cohorts['train'],PROTOCOL['train_updates'])
    candidate.save(out/'actor.npz')
    frozen=TankPolicy.load(out/'actor.npz')
    dev=_score(frozen,cohorts['development'])
    held=_score(frozen,cohorts['held_out'])
    gate=known['diagnostic_four_conditions_correct']==16 and held['balanced_accuracy']>.875
    gate=gate and held['ready_triplets_all_correct']>held['boards']/2 and held['cooldown_correct']>=.95*3*held['boards']
    receipt=dict(format='solbreaker-synthetic-paired-button-v1',protocol=PROTOCOL,
                 scope='Flat generated tile boards with one cyan pointer, independent zero-memory images; '
                       'no photographs, game recordings, real button presses, or game outcomes.',
                 trained_label='binary synthetic button; no cursor or other action supervision',
                 known=known,development=dev,held_out=held,passed=gate,elapsed_seconds=time.monotonic()-started,
                 manifests={k:v.manifest_sha256 for k,v in cohorts.items()},
                 fitted_boards=len(cohorts['train'].rows)//6,
                 checkpoint_sha256={k:sha256((out/k).read_bytes()).hexdigest() for k in ('known-batch.npz','actor.npz')})
    (out/'report.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    print(json.dumps(run(parser.parse_args().output),indent=2))
