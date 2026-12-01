"""Fit a small offline classifier on authored tile-board observation histories."""
import argparse
import json
from collections import Counter, deque
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
from torch import nn

from .neural_aim_lesson import _tiles, ROWS, COLS
from .neural_tank_board_teacher import BoardTeacher, Frame


PROTOCOL = {
    'training_boards': 256, 'heldout_boards': 128, 'train_seed': 617321, 'heldout_seed': 617322,
    'fit_seed': 617323, 'epochs': 30, 'batch': 128, 'hidden': 48, 'history': 6,
    'lr': .002, 'loss_weights': 'inverse square root of train class frequency, independent masked CE heads',
    'learner_inputs': 'Current authored tile categories, 5×5 crop of the same board around its observed pointer, six current/past display samples. No absolute time or action inputs.',
    'metrics': 'Held-out confusion matrices for press/wait and zoom hold/in/out separately, per-class recall and macro recall. Class frequencies and constant-majority choice are computed on train only.',
    'split': 'Distinct final panel geometries, assigned to one split, train first. Different RNG for held-out generation; no selection on test.',
    'scope': 'Offline synthetic UI only. No player actors, images, game code, transport, or human labels.'
}


def observations(rng, seen):
    while True:
        grid = _tiles(rng)
        # The display fixture uses an independently visible 3×3 block as a cursor
        # destination. The scripted pointer has no access to the teacher.
        centers = [(y,x) for y in range(1,ROWS-1) for x in range(1,COLS-1)
                   if np.all(grid[y-1:y+2,x-1:x+2])]
        target = centers[int(rng.integers(len(centers)))]
        y,x = target
        grid = np.array(grid, copy=True)
        if rng.random() < .30:
            grid[y-1, x+int(rng.integers(-1,2))] = False
        colors = np.where(grid,'C',np.where(rng.random(grid.shape)<.45,'.','X'))
        if rng.random() < .08:
            colors[int(rng.integers(ROWS)),int(rng.integers(COLS))] = '?'
        panel = tuple(''.join(row) for row in colors)
        if panel not in seen:
            seen.add(panel)
            break

    ms = 0
    def frame(**kwargs):
        nonlocal ms
        ms += int(rng.choice([90,100,110]))
        return Frame(ms,panel,**kwargs)
    for _ in range(int(rng.integers(1,4))):
        yield frame(zoomed=False)
    yield frame(zoomed=False,begin=True)
    for _ in range(int(rng.integers(0,3))):
        yield frame(zoomed=False)
    distractor = (int(rng.integers(ROWS)),int(rng.integers(COLS)))
    peak = float(rng.uniform(1.8,3.1))
    plateau = float(rng.choice([.74,1.,1.43,1.75,2.02]))
    # These display states and their timing are generated before calling the teacher.
    # Include misses, cool-down, partial observations and clear areas of differing sizes.
    for _ in range(int(rng.integers(1,5))):
        yield frame(zoomed=True,ready=bool(rng.integers(2)),pointer=distractor,
                    ring_radius=float(rng.choice([.8,1.1,2.])))
    yield frame(zoomed=True,ready=True,pointer=target,ring_radius=peak)
    for _ in range(int(rng.integers(5,11))):
        ready = rng.random()>.18
        radius = None if rng.random()<.025 else plateau + float(rng.uniform(-.02,.02))
        yield frame(zoomed=True,ready=bool(ready),pointer=target,ring_radius=radius)
    if rng.random()<.8:
        yield frame(zoomed=True,ready=True,pointer=target,ring_radius=.72)
    # A stale event is harmless; a current event exists independently of the teacher's decision.
    yield frame(zoomed=True,ready=True,pointer=target,ring_radius=.8,acknowledged_entry=2)
    yield frame(zoomed=True,ready=True,pointer=target,ring_radius=.8,acknowledged_entry=1)
    for _ in range(int(rng.integers(1,4))):
        yield frame(zoomed=False)


def features(frame, history):
    board = np.asarray([list(row) for row in frame.panel])
    # Circle clearance, rectangle, center and teacher decisions are never computed here.
    raw = np.concatenate([(board == c).ravel() for c in 'CX.?'])
    crop = np.full((5,5),'_')
    if frame.pointer is not None:
        row,col = frame.pointer
        padded = np.pad(board,2,constant_values='_')
        crop = padded[row:row+5,col:col+5]
    local = np.concatenate([(crop == c).ravel() for c in 'CX.?_'])
    def observation(f):
        if f is None:
            return np.zeros(12)
        row,col = f.pointer if f.pointer is not None else (0,0)
        return np.asarray([1.,f.zoomed is True,f.zoomed is None,f.ready is True,f.ready is None,
                           f.pointer is not None,row/4,col/6,f.ring_radius is not None,
                           (f.ring_radius or 0)/3,int(f.begin),(f.acknowledged_entry or 0)/2])
    return np.hstack([raw,local,*map(observation,history)]).astype('float32')


def action_labels(decision):
    """Missing toy supervision uses -1, the loss ignore index in both heads."""
    button = -1 if decision.button_label is None else decision.button_label
    zoom = -1 if decision.edge == 'abstain' else {'zoom_in': 1, 'zoom_out': 2}.get(decision.edge, 0)
    return button, zoom


def corpus(seed, count, seen):
    rng = np.random.default_rng(seed)
    x, labels, reasons, geometries = [],[],[],[]
    for _ in range(count):
        history=deque([None]*6,maxlen=6)
        teacher=BoardTeacher()
        frames=list(observations(rng,seen))
        geometries.append(sha256(''.join(frames[0].panel).encode()).hexdigest())
        for f in frames:
            history.append(f)
            x.append(features(f,history))
            d=teacher.step(f)
            labels.append(action_labels(d))
            reasons.append(d.reason)
    return torch.from_numpy(np.stack(x)), torch.tensor(labels), reasons, geometries


def scores(y, pred, n):
    known=y>=0
    y,pred=y[known],pred[known]
    c=np.bincount(y*n+pred,minlength=n*n).reshape(n,n)
    recall=c.diagonal()/c.sum(axis=1).clip(1)
    return {'labels':int(c.sum()),'confusion_true_rows':c.tolist(),'accuracy':float(c.trace()/c.sum()),
            'class_recall':recall.tolist(),'macro_recall':float(recall.mean())}


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename in ('readout-protocol.json', 'readout-weights.npz', 'readout.json'):
        if (output / filename).exists():
            raise FileExistsError(output / filename)
    torch.set_num_threads(1)
    torch.manual_seed(PROTOCOL['fit_seed'])
    (output/'readout-protocol.json').write_text(json.dumps(PROTOCOL,indent=2)+'\n')
    seen=set()
    train, labels, _, groups=corpus(PROTOCOL['train_seed'], PROTOCOL['training_boards'], seen)
    model=nn.Sequential(nn.Linear(train.shape[1], PROTOCOL['hidden']), nn.Tanh(), nn.Linear(PROTOCOL['hidden'], 5))
    opt=torch.optim.Adam(model.parameters(),lr=PROTOCOL['lr'])
    weights=[]
    for j,n in [(0,2),(1,3)]:
        counts=torch.bincount(labels[:,j][labels[:,j]>=0],minlength=n)
        weights.append(counts.float().rsqrt())
    for _ in range(PROTOCOL['epochs']):
        for batch in torch.randperm(len(train)).split(PROTOCOL['batch']):
            out=model(train[batch])
            loss=nn.functional.cross_entropy(out[:,:2],labels[batch,0],weight=weights[0],ignore_index=-1)
            loss+=nn.functional.cross_entropy(out[:,2:],labels[batch,1],weight=weights[1],ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    # Serialize the fitted weights before creating/evaluating any held-out observation.
    archive=output/'readout-weights.npz'
    np.savez(archive,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    test,target,reasons,test_groups=corpus(PROTOCOL['heldout_seed'], PROTOCOL['heldout_boards'], seen)
    assert not set(groups).intersection(test_groups) and len(seen)==384
    with torch.no_grad():
        out=model(test)
    result={'protocol':PROTOCOL,'weight_sha256':sha256(archive.read_bytes()).hexdigest(),
            'train_obs':len(train),'test_obs':len(test),'board_hash_overlap':0,
            'train_groups_sha256':sha256(''.join(groups).encode()).hexdigest(),
            'heldout_groups_sha256':sha256(''.join(test_groups).encode()).hexdigest(),
            'heads':{},'test_positive_reasons':dict(Counter(k for k in reasons if k in ('above_eighty_percent','observed_plateau')))}
    for j,(name,slice_,n) in enumerate([('button',slice(0,2),2),('zoom',slice(2,5),3)]):
        lab=labels[:,j]
        train_counts=torch.bincount(lab[lab>=0],minlength=n)
        const=int(train_counts.argmax())
        target_j=target[:,j].numpy()
        result['heads'][name]={'train_counts':train_counts.tolist(),
                               'heldout':scores(target_j,out[:,slice_].argmax(1).numpy(),n),
                               'baseline':scores(target_j,np.full(len(target_j),const),n)}
    (output/'readout.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(run(parser.parse_args().output)['heads'], indent=2))
