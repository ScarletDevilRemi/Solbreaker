"""Learn a 35-way cell selection on authored 5×7 C/X/./? puzzles."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .neural_ppo import _unpack
from .neural_tank_board_teacher import COLS, ROWS, TILES, clear_patch

FAMILIES = ('holes', 'strips', 'patches', 'scatter')
TRAIN_SEED, TEST_SEED, MODEL_SEED = 170201, 170202, 170203
TRAIN_SIZE, TEST_SIZE, EPOCHS, BATCH = 4096, 1024, 32, 128
BLOCKED_CENTER = ('CCCCCCC', 'CCCCCCC', 'CCCXCCC', 'CCCCCCC', 'CCCCCCC')


def cells(panel):
    if len(panel) != ROWS or any(len(row) != COLS or set(row) - TILES for row in panel):
        raise ValueError('Expected five rows of seven C/X/./? cells')
    return np.array([[tile == 'C' for tile in row] for row in panel], dtype=bool)


def geometry_key(clear):
    """Group translates and horizontal/vertical mirrors; all nonclear symbols are equivalent."""
    y, x = np.nonzero(clear)
    if not len(y):
        return b''
    crop = clear[y.min():y.max()+1, x.min():x.max()+1]
    return bytes(crop.shape) + min(view.tobytes() for view in
                                   (crop, crop[:, ::-1], crop[::-1], crop[::-1, ::-1]))


def _interval(rng, extent, low=1):
    size = int(rng.integers(low, extent + 1))
    start = int(rng.integers(extent-size+1))
    return slice(start, start+size)


def _layout(rng, family):
    clear = np.zeros((ROWS, COLS), bool)
    if family == 'holes':
        ys, xs = _interval(rng, ROWS, 3), _interval(rng, COLS, 3)
        clear[ys, xs] = True
        inside = clear[ys.start+1:ys.stop-1, xs.start+1:xs.stop-1]
        holes = rng.random(inside.shape) < rng.uniform(.15, .8)
        if not holes.any():
            holes.flat[rng.integers(holes.size)] = True
        inside[holes] = False
    elif family == 'strips':
        for _ in range(int(rng.integers(2, 6))):
            if rng.integers(2):
                clear[rng.integers(ROWS), _interval(rng, COLS, 2)] = True
            else:
                clear[_interval(rng, ROWS, 2), rng.integers(COLS)] = True
    elif family == 'patches':
        for _ in range(int(rng.integers(2, 6))):
            clear[_interval(rng, ROWS), _interval(rng, COLS)] = True
        # Occasionally punch a gap through the union of independently placed patches.
        if rng.integers(2):
            clear[rng.random(clear.shape) < .13] = False
    elif family == 'scatter':
        clear[:] = rng.random(clear.shape) < rng.uniform(.12, .8)
    else:
        raise ValueError('Unknown synthetic board family')
    return clear


@dataclass(frozen=True)
class Board:
    family: str
    panel: tuple[str, ...]
    center: int
    geometry: bytes


def sample(seed, count, used):
    if count < 1:
        raise ValueError('A partition needs at least one board')
    rng = np.random.default_rng(seed)
    boards = []
    for index in range(count):
        family = FAMILIES[index % len(FAMILIES)]
        for _ in range(10_000):
            clear = _layout(rng, family)
            geometry = geometry_key(clear)
            if geometry and geometry not in used:
                break
        else:
            raise RuntimeError('Could not create enough distinct board shapes')
        used.add(geometry)
        symbols = rng.choice(['X', '.', '?'], size=clear.shape, p=[.5,.3,.2])
        symbols[clear] = 'C'
        panel = tuple(''.join(row) for row in symbols)
        row, col = clear_patch(panel).center
        boards.append(Board(family, panel, row*COLS+col, geometry))
    return boards


class TileSelector(nn.Module):
    def __init__(self):
        super().__init__()
        y, x = torch.meshgrid(torch.linspace(-1,1,ROWS),torch.linspace(-1,1,COLS),indexing='ij')
        self.register_buffer('positions',torch.stack((y,x)),persistent=False)
        self.input = nn.Conv2d(3, 32, 3, padding=1)
        self.layers = nn.ModuleList(nn.Conv2d(32, 32, 3, padding=1) for _ in range(4))
        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, clear):
        if clear.ndim != 3 or clear.shape[1:] != (ROWS,COLS):
            raise ValueError('Expected a batch of 5×7 boards')
        fixed_positions = self.positions.expand(len(clear), -1, -1, -1)
        value = F.relu(self.input(torch.cat((clear[:,None].float(), fixed_positions),dim=1)))
        for layer in self.layers:
            value = F.relu(value + layer(value))
        # No clear-only mask: an invalid prediction must appear in the reported error.
        return self.output(value).flatten(1)


def _baselines(board):
    clear = cells(board.panel)
    positions = np.argwhere(clear)
    n = len(positions)
    centroid_cost = ((n*positions - positions.sum(0))**2).sum(1)
    neighborhood = np.pad(clear, 1)
    density = np.lib.stride_tricks.sliding_window_view(neighborhood, (3,3)).sum(axis=(-1,-2))
    y, x = positions.T
    nearest = positions[centroid_cost.argmin()]
    densest = positions[np.lexsort((x, y, centroid_cost, -density[y, x]))[0]]
    return {'board_midpoint':(ROWS//2)*COLS+COLS//2, 'clear_nearest_centroid':int(nearest[0]*COLS+nearest[1]),
            'densest_clear_3x3':int(densest[0]*COLS+densest[1])}


def scores(boards, predictions):
    if not len(boards) or len(boards) != len(predictions):
        raise ValueError('Expected one choice per board')
    kinds = Counter()
    error = 0
    for board, cell in zip(boards,predictions,strict=True):
        if not 0 <= cell < ROWS*COLS:
            raise ValueError('Predicted cell outside board')
        y, x = divmod(int(cell), COLS)
        ty, tx = divmod(board.center,COLS)
        symbol = board.panel[y][x]
        kinds['exact' if cell == board.center else
              {'C':'other_clear','X':'blocked','?':'unknown','.':'background'}[symbol]] += 1
        error += abs(y-ty)+abs(x-tx)
    count = len(boards)
    return dict(boards=count, exact_rate=kinds['exact']/count, mean_cell_error=error/count,
                **{k:kinds[k] for k in ('exact','other_clear','blocked','unknown','background')},
                nonclear=kinds['blocked']+kinds['unknown']+kinds['background'])


def _tensor(boards):
    return torch.from_numpy(np.stack([cells(b.panel) for b in boards]))


def _predict(model, batch):
    with torch.inference_mode():
        return torch.cat([model(xs).argmax(1) for xs in batch.split(BATCH)]).tolist()


def save_weights(model, path):
    with Path(path).open('xb') as file:
        np.savez_compressed(file, **{key:v.detach().cpu().numpy() for key,v in model.state_dict().items()})


def load_weights(path):
    model = TileSelector().eval()
    specs = {k:(tuple(v.shape), np.dtype('float32')) for k,v in model.state_dict().items()}
    with Path(path).open('rb') as stream:
        blob = stream.read((1 << 20) + 1)
    if len(blob) > 1 << 20:
        raise ValueError('Unexpected tile checkpoint size')
    model.load_state_dict({k:torch.from_numpy(x) for k,x in _unpack(blob,specs).items()})
    return model


def select(panel, model):
    clear = cells(panel)
    if not clear.any():
        return None  # There is no teacher label in the fixed 35-class vocabulary.
    return divmod(_predict(model, torch.from_numpy(clear[None]))[0], COLS)


def _dump(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')


def _inventory(boards):
    return dict(total=len(boards), unique_geometry=len({b.geometry for b in boards}),
                by_generator=dict(Counter(b.family for b in boards)),
                ordered_geometry_sha256=sha256(b'\n'.join(b.geometry.hex().encode() for b in boards)).hexdigest(),
                authored_panels_sha256=sha256(json.dumps([b.panel for b in boards]).encode()).hexdigest())


def run(out):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    used = {geometry_key(cells(BLOCKED_CENTER))}
    train = sample(TRAIN_SEED,TRAIN_SIZE,used)
    test = sample(TEST_SEED,TEST_SIZE,used)
    shuffle = torch.Generator().manual_seed(MODEL_SEED)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(MODEL_SEED)
        model = TileSelector()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source = Path(__file__)
        protocol = dict(format='solbreaker-authored-tile-imitation-v1',board=[ROWS,COLS],
                        train_seed=TRAIN_SEED,test_seed=TEST_SEED,model_seed=MODEL_SEED,epochs=EPOCHS,
                        batch=BATCH, lr=.002,optimizer='AdamW, cosine annealing to zero', weight_decay=.01,
                        selection='fixed last epoch',inputs='clear cell mask and fixed grid coordinates',
                        output='35 unmasked row-major cell logits; no label on boards with zero clear cells',
                        deduplication='unique clear patterns after cropping translation and reflecting either axis',
                        blocked_center_reserved=True, train=_inventory(train),test=_inventory(test),
                        source_sha256={p.stem:sha256(p.read_bytes()).hexdigest() for p in
                                       (source,source.with_name('neural_tank_board_teacher.py'))})
        _dump(out/'protocol.json',protocol)
        training = _tensor(train)
        labels = torch.tensor([b.center for b in train])
        optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS)
        losses = []
        for epoch in range(EPOCHS):
            total = 0.
            for idx in torch.randperm(len(train),generator=shuffle).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(training[idx]),labels[idx])
                loss.backward()
                optimizer.step()
                total += float(loss.detach())*len(idx)
            losses.append(total/len(train))
            schedule.step()
        model.eval()
        weights = out/'tile-selector.npz'
        save_weights(model,weights)
        loaded = load_weights(weights)
        if any(not torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items()):
            raise RuntimeError('Tile checkpoint did not round-trip')
        y, x = clear_patch(BLOCKED_CENTER).center
        special = Board('fixture',BLOCKED_CENTER,y*COLS+x,geometry_key(cells(BLOCKED_CENTER)))
        comparisons = {}
        baselines = [_baselines(b) for b in test]
        predictors = {'learned':_predict(loaded,_tensor(test))}
        predictors.update({k:[item[k] for item in baselines] for k in baselines[0]})
        for name, preds in predictors.items():
            comparisons[name] = dict(overall=scores(test,preds))
            for family in FAMILIES:
                matching=[i for i,b in enumerate(test) if b.family==family]
                comparisons[name][family]=scores([test[i] for i in matching],[preds[i] for i in matching])
        first = {k:divmod(v,COLS) for k,v in _baselines(special).items()}
        first['learned'] = select(special.panel,loaded)
        report = dict(protocol_sha256=sha256((out/'protocol.json').read_bytes()).hexdigest(),
                      model_sha256=sha256(weights.read_bytes()).hexdigest(),parameters=sum(p.numel() for p in model.parameters()),
                      train=_inventory(train),test=_inventory(test), overlap=len({b.geometry for b in train}
                                                                               & {b.geometry for b in test}),
                      mean_training_loss_by_epoch=losses, test_results=comparisons,
                      training_fit=scores(train,_predict(loaded,training)),
                      blocked_center=dict(panel=list(special.panel), teacher=divmod(special.center,COLS),
                                          predicted={k:dict(row=y,column=x,tile=special.panel[y][x],
                                                            exact=(y,x)==divmod(special.center,COLS))
                                                     for k,(y,x) in first.items()}))
        _dump(out/'report.json',report)
        return report
    finally:
        torch.set_num_threads(previous_threads)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('train').add_argument('--output',type=Path,required=True)
    p=commands.add_parser('predict')
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--board',nargs=ROWS,required=True,metavar='ROW')
    args=parser.parse_args(argv)
    if args.command=='train':
        result=run(args.output)
        print(json.dumps(result['test_results']['learned']['overall']))
    else:
        print(json.dumps({'row_column':select(args.board,load_weights(args.weights))}))


if __name__=='__main__':
    main()
