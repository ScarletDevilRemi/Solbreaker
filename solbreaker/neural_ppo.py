"""Shared recurrent policy and centralized value function for seven-seat Encounter teams.

The actor sees one seat's current observations and its own memory. The critic sees
all seven friendly observation rows during learning and never affects action
selection. PPO samples contiguous truncated-BPTT windows from whole rollouts.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile
import math
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEATS = 7
OBS_DIM = 130
ACTION_DIM = 9
MEMORY = 192
SCHEMA_VERSION = 1
TOKEN = 64
# Native published HUD schema. Token feature zero denotes presence.
EGO = slice(0, 16)
FRIENDS = slice(16, 52)
SEEN_OPPONENTS = slice(52, 94)
OPTIONS = slice(94, 130)


def resolve_device(device='auto'):
    name = str(device)
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if name not in ('cpu', 'cuda', 'mps'):
        raise ValueError('Choose cpu, mps, cuda or auto for the neural policy')
    if (name == 'cuda' and not torch.cuda.is_available()) or (name == 'mps' and not torch.backends.mps.is_available()):
        raise ValueError(f'The requested PyTorch device {name} is unavailable')
    return torch.device(name)


class SeatActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.ego = nn.Sequential(nn.Linear(16, TOKEN), nn.Tanh(), nn.Linear(TOKEN, TOKEN), nn.Tanh())
        self.vehicle = nn.Sequential(nn.Linear(6, TOKEN), nn.Tanh(), nn.Linear(TOKEN, TOKEN), nn.Tanh())
        self.query = nn.Linear(TOKEN, TOKEN)
        self.key = nn.Linear(TOKEN, TOKEN)
        self.value = nn.Linear(TOKEN, TOKEN)
        self.option = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh())
        self.input = nn.Sequential(nn.Linear(3*TOKEN+32, 128), nn.Tanh())
        self.gru = nn.GRUCell(128, MEMORY)
        self.intent = nn.Linear(MEMORY, TOKEN)
        self.option_key = nn.Linear(32, TOKEN)
        # Compass-specific outputs also distinguish options with identical local features.
        self.action_prior = nn.Linear(MEMORY, ACTION_DIM)
        nn.init.orthogonal_(self.action_prior.weight, gain=.01)
        nn.init.zeros_(self.action_prior.bias)

    def _pool(self, query, tokens, present):
        # An empty visible set pools to zero, including the value layer's bias.
        weights = (query.unsqueeze(-2)*self.key(tokens)).sum(-1) / math.sqrt(TOKEN)
        weights = weights.masked_fill(~present, -1e9).softmax(-1) * present
        return (weights.unsqueeze(-1)*self.value(tokens)).sum(-2)

    def _encode(self, obs, mask):
        ego = self.ego(obs[..., EGO])
        group = obs[..., 16:94].reshape(*obs.shape[:-1], 13, 6)
        tokens = self.vehicle(group)
        query = self.query(ego)
        present = group[..., 0] > .5
        friends = self._pool(query, tokens[..., :6, :], present[..., :6])
        seen = self._pool(query, tokens[..., 6:, :], present[..., 6:])
        options = self.option(obs[..., OPTIONS].reshape(*obs.shape[:-1], ACTION_DIM, 4))
        options_mean = (options*mask.unsqueeze(-1)).sum(-2) / mask.sum(-1, keepdim=True).clamp(min=1)
        return self.input(torch.cat((ego, friends, seen, options_mean), -1)), self.option_key(options)

    def sequence(self, obs, mask, initial_memory=None, alive=None, *, return_states=False):
        """Return masked logits [time,seats,9] and final independent GRU memories.

        Each column is a continuous trajectory for one seat. The caller can
        combine independent seats from different games in this dimension.
        A dead seat drops its memory. At a game boundary start a new sequence.
        """
        if obs.ndim != 3 or obs.shape[-1] != OBS_DIM or mask.shape != obs.shape[:-1]+(ACTION_DIM,) or not len(obs):
            raise ValueError('Expected [time, seats, 130] observations and [time, seats, 9] action masks')
        alive = obs[..., 0] > .5 if alive is None else alive.bool()
        if alive.shape != obs.shape[:2]:
            raise ValueError('Alive mask must match the observation rows')
        mask = mask.bool()
        hold = torch.zeros_like(mask)
        hold[..., 0] = True
        mask = torch.where(alive.unsqueeze(-1), mask, hold)
        memory = obs.new_zeros(obs.shape[1], MEMORY) if initial_memory is None else initial_memory
        if memory.shape != (obs.shape[1], MEMORY):
            raise ValueError('Invalid recurrent state shape')
        xs, options = self._encode(obs, mask)
        memories = []
        for x, live in zip(xs.unbind(), alive.unbind()):
            memory = self.gru(x, memory) * live.unsqueeze(-1)
            memories.append(memory)
        hs = torch.stack(memories)
        logits = (self.intent(hs).unsqueeze(-2)*options).sum(-1) / math.sqrt(TOKEN) + self.action_prior(hs)
        logits = logits.masked_fill(~mask, -1e9)
        return (logits, hs) if return_states else (logits, memory)


class TeamCritic(nn.Module):
    """One permutation-invariant team value, with no parameters shared with the actor."""
    def __init__(self):
        super().__init__()
        self.seat = nn.Sequential(nn.Linear(OBS_DIM, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh())
        self.value = nn.Sequential(nn.Linear(193, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, observations, alive):
        if observations.shape[-2:] != (SEATS, OBS_DIM) or alive.shape != observations.shape[:-1]:
            raise ValueError('The centralized critic requires exactly seven seat rows and their alive masks')
        z = self.seat(observations)
        n = alive.sum(-1, keepdim=True)
        pooled = (z*alive.unsqueeze(-1)).sum(-2) / n.clamp(min=1)
        largest = z.masked_fill(~alive.bool().unsqueeze(-1), -1e9).amax(-2)
        largest = torch.where(n > 0, largest, torch.zeros_like(largest))
        return self.value(torch.cat((pooled, largest, n / SEATS), -1)).squeeze(-1)


class NeuralPolicy(nn.Module):
    def __init__(self, seed=0, device='cpu'):
        super().__init__()
        # Initialize on CPU and restore the caller's CPU generator afterward.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.actor = SeatActor()
            self.critic = TeamCritic()
        self.to(resolve_device(device))

    @property
    def device(self):
        return next(self.parameters()).device

    def parameter_counts(self):
        actor = sum(p.numel() for p in self.actor.parameters())
        critic = sum(p.numel() for p in self.critic.parameters())
        return {'actor': actor, 'critic': critic, 'total': actor+critic}

    @torch.inference_mode()
    def act(self, obs, mask, memory=None, rng=None, deterministic=False, *, alive=None):
        obs = _float_array(obs, (SEATS, OBS_DIM), 'obs')
        mask = _binary(mask, (SEATS, ACTION_DIM), 'mask')
        alive = obs[:, 0] > .5 if alive is None else _binary(alive, (SEATS,), 'alive')
        if not np.all(mask[:, 0]):
            raise ValueError('Hold must be a legal action for every seat')
        state = None if memory is None else torch.as_tensor(_float_array(memory, (SEATS, MEMORY), 'memory'), device=self.device)
        x = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        m = torch.as_tensor(mask, device=self.device).unsqueeze(0)
        a = torch.as_tensor(alive, device=self.device).unsqueeze(0)
        logits, state = self.actor.sequence(x, m, state, a)
        logp = F.log_softmax(logits[0], -1).cpu().numpy()
        if deterministic:
            actions = np.argmax(logp, axis=1)
        else:
            if not isinstance(rng, np.random.Generator):
                raise ValueError('Supply a NumPy Generator for reproducible stochastic actions')
            probs = np.exp(logp.astype(np.float64))
            cdf = np.cumsum(probs, axis=1)
            # Scale by the actual sum so roundoff cannot select an invalid tail option.
            actions = (cdf <= rng.random((SEATS, 1))*cdf[:, -1:]).sum(axis=1)
        v = self.critic(x, a).cpu().item()
        return (actions.astype(np.int64), logp[np.arange(SEATS), actions].copy(),
                np.full(SEATS, v, np.float32), state.cpu().numpy().copy())

    def to_bytes(self):
        arrays = {k: v.detach().cpu().numpy() for k,v in self.state_dict().items()}
        return _pack({'schema': np.array([SCHEMA_VERSION], np.int32), **arrays})

    @classmethod
    def from_bytes(cls, data, device='cpu'):
        policy = cls()
        state = policy.state_dict()
        specs = {k: (tuple(v.shape), np.dtype('float32')) for k,v in state.items()}
        arrays = _unpack(data, {'schema': ((1,),np.dtype('int32')), **specs})
        if arrays.pop('schema').item() != SCHEMA_VERSION:
            raise ValueError('Unsupported neural checkpoint version')
        policy.load_state_dict({k: torch.from_numpy(v) for k,v in arrays.items()})
        return policy.to(resolve_device(device))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_bytes(self.to_bytes())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, device='cpu'):
        path = Path(path)
        if path.stat().st_size > 8 << 20:
            raise ValueError('Neural checkpoint exceeds its size limit')
        return cls.from_bytes(path.read_bytes(), device=device)


def _pack(arrays):
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _unpack(blob, specs):
    """Check the member schema and exact dimensions before allocating model tensors."""
    if len(blob) > 8 << 20:
        raise ValueError('Neural archive exceeds its size limit')
    try:
        with ZipFile(BytesIO(blob)) as z:
            names = z.namelist()
            if len(names) != len(specs) or set(names) != {k+'.npy' for k in specs}:
                raise ValueError('Neural archive contains unexpected or missing arrays')
            result = {}
            for k, (shape, dtype) in specs.items():
                info = z.getinfo(k+'.npy')
                nbytes = math.prod(shape)*dtype.itemsize
                if info.file_size > nbytes+4096:
                    raise ValueError('Oversized neural array')
                with z.open(info) as f:
                    if np.lib.format.read_magic(f) != (1,0):
                        raise ValueError('Unsupported numeric array version')
                    dims, fort, actual = np.lib.format.read_array_header_1_0(f)
                    if dims != shape or actual != dtype or fort:
                        raise ValueError('Neural tensor type or shape mismatch')
                    buf = f.read(nbytes+1)
                    if len(buf) != nbytes:
                        raise ValueError('Truncated or oversized neural tensor')
                    val = np.frombuffer(buf, dtype).reshape(shape).copy()
                    if not np.isfinite(val).all():
                        raise ValueError('Nonfinite neural tensor')
                    result[k] = val
            return result
    except (BadZipFile, KeyError, EOFError, OverflowError, OSError, TypeError) as exc:
        raise ValueError('Invalid numeric neural archive') from exc


def _float_array(value, shape, name):
    a = np.asarray(value, dtype=np.float32)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'Invalid {name} shape or nonfinite values')
    return np.ascontiguousarray(a)


def _binary(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or not np.isin(a, (0,1)).all():
        raise ValueError(f'Invalid {name} shape or mask values')
    return np.ascontiguousarray(a, dtype=np.bool_)


def make_optimizer(policy, lr=3e-4, *, learning_rate=None):
    lr = float(lr if learning_rate is None else learning_rate)
    if not math.isfinite(lr) or lr<=0:
        raise ValueError('Learning rate must be finite and positive')
    return torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5, foreach=False)


def _opt_specs(policy):
    scales = {k:((1,), np.dtype('float64')) for k in ('lr','beta1','beta2','eps')}
    specs = {'schema':((1,),np.dtype('int32')), **scales}
    for name,p in policy.named_parameters():
        specs['step.'+name] = ((1,),np.dtype('int64'))
        for k in ('exp_avg.','exp_avg_sq.'):
            specs[k+name] = (tuple(p.shape), np.dtype('float32'))
    return specs


def optimizer_to_bytes(policy, optimizer):
    if not isinstance(optimizer, torch.optim.Adam) or len(optimizer.param_groups)!=1:
        raise ValueError('Expected a single Adam parameter group')
    g = optimizer.param_groups[0]
    if len(g['params'])!=len(list(policy.parameters())) or any(a is not b for a,b in zip(g['params'],policy.parameters())):
        raise ValueError('Optimizer does not belong to this policy')
    if g.get('weight_decay') or any(g.get(flag) for flag in ('amsgrad','maximize','capturable','differentiable','fused')):
        raise ValueError('Unsupported Adam configuration')
    state = {'schema':np.array([SCHEMA_VERSION],np.int32)}
    for k,v in zip(('lr','beta1','beta2','eps'),(g['lr'],*g['betas'],g['eps'])):
        state[k] = np.array([v],np.float64)
    for name,p in policy.named_parameters():
        st = optimizer.state.get(p, {})
        state['step.'+name] = np.array([int(st['step'].item()) if st else 0],np.int64)
        for k in ('exp_avg','exp_avg_sq'):
            state[k+'.'+name] = st[k].detach().cpu().numpy() if st else np.zeros(tuple(p.shape),np.float32)
    return _pack(state)


def optimizer_from_bytes(policy, blob):
    a = _unpack(blob, _opt_specs(policy))
    if a['schema'].item()!=SCHEMA_VERSION:
        raise ValueError('Unsupported neural optimizer version')
    beta1,beta2,eps = (a[k].item() for k in ('beta1','beta2','eps'))
    if not (0<=beta1<1 and 0<=beta2<1 and eps>0):
        raise ValueError('Invalid Adam hyperparameters')
    opt = make_optimizer(policy, a['lr'].item())
    opt.param_groups[0].update(betas=(beta1,beta2),eps=eps)
    for name,p in policy.named_parameters():
        step = a['step.'+name].item()
        v = a['exp_avg_sq.'+name]
        if step<0 or np.any(v<0):
            raise ValueError('Invalid Adam moment or step')
        if step:
            opt.state[p] = {'step':torch.tensor(float(step)),
                            'exp_avg':torch.as_tensor(a['exp_avg.'+name],device=policy.device),
                            'exp_avg_sq':torch.as_tensor(v,device=policy.device)}
    return opt


def team_gae(rewards, values, done, bootstrap_value=0., gamma=.99, gae_lambda=.95):
    """One discounted team return per decision; terminal boundaries cut both recursions."""
    rewards = np.asarray(rewards, dtype=np.float32)
    if rewards.ndim!=1 or not len(rewards) or not np.isfinite(rewards).all():
        raise ValueError('Invalid team rewards')
    values = _float_array(values,rewards.shape,'values')
    done = _binary(done,rewards.shape,'done')
    if not (0<=gamma<=1 and 0<=gae_lambda<=1 and np.isfinite(bootstrap_value)):
        raise ValueError('Invalid GAE discount or bootstrap value')
    adv = np.empty_like(rewards)
    future_adv = 0.
    next_value = float(bootstrap_value)
    for i in reversed(range(len(values))):
        discount = 0. if done[i] else gamma
        delta = float(rewards[i])+discount*next_value-float(values[i])
        future_adv = delta+discount*gae_lambda*future_adv
        adv[i] = future_adv
        next_value = float(values[i])
    return adv, adv+values


@dataclass
class _Window:
    memory: np.ndarray
    arrays: dict


def _rollout(raw, gamma, gae_lambda):
    obs = np.asarray(raw['obs'])
    if obs.ndim!=3 or obs.shape[1:]!=(SEATS,OBS_DIM) or len(obs)==0:
        raise ValueError('A rollout must contain consecutive team observations')
    T = len(obs)
    o = _float_array(obs,(T,SEATS,OBS_DIM),'obs')
    mask = _binary(raw.get('mask',raw.get('masks')),(T,SEATS,ACTION_DIM),'mask')
    if not mask[...,0].all():
        raise ValueError('Hold must be legal for each seat')
    alive = _binary(raw['alive'],(T,SEATS),'alive')
    actions = np.asarray(raw['actions'])
    if actions.dtype.kind not in 'iu' or actions.shape!=(T,SEATS) or np.any(actions<0) or np.any(actions>=ACTION_DIM):
        raise ValueError('Invalid recorded action')
    if not np.take_along_axis(mask,actions[...,None],axis=-1).all() or np.any(actions[~alive]!=0):
        raise ValueError('The rollout contains unavailable or dead-seat actions')
    lp = _float_array(raw['logp'],(T,SEATS),'logp')
    if np.any(lp>1e-5):
        raise ValueError('Behavior log probabilities cannot be positive')
    values = np.asarray(raw['values'])
    if values.shape==(T,SEATS):
        if not np.all(values==values[:,:1]):
            raise ValueError('Expected one centralized value per team and time')
        values = values[:,0]
    values = _float_array(values,(T,),'values')
    done = _binary(raw.get('done',raw.get('dones')),(T,),'done')
    rewards = _float_array(raw['rewards'],(T,),'rewards')
    if not done[-1] and 'bootstrap_value' not in raw:
        raise ValueError('A truncated rollout requires a bootstrap value')
    adv,returns = team_gae(rewards,values,done,float(raw.get('bootstrap_value',0.)),gamma,gae_lambda)
    arrays = dict(obs=o,mask=mask,alive=alive,actions=actions.astype(np.int64),logp=lp,values=values,adv=adv,returns=returns)
    initial = _float_array(raw.get('initial_memory',np.zeros((SEATS,MEMORY),np.float32)),(SEATS,MEMORY),'initial_memory')
    return arrays,initial,done


@torch.no_grad()
def _windows(policy, episodes, length):
    chunks = []
    for arrays,initial,done in episodes:
        mem = initial
        start = 0
        stops = sorted({i+1 for i in np.flatnonzero(done)} | {len(done)})
        for stop in stops:
            while start<stop:
                end = min(start+length,stop)
                section = {k:v[start:end] for k,v in arrays.items()}
                chunks.append(_Window(mem,section))
                if end<stop:
                    x,m,al = (torch.as_tensor(section[k],device=policy.device) for k in ('obs','mask','alive'))
                    _,after = policy.actor.sequence(x,m,torch.as_tensor(mem,device=policy.device),al)
                    mem = after.cpu().numpy().copy()
                start = end
            mem = np.zeros_like(initial)
    return chunks


def _padded(windows,device):
    lengths = [len(v.arrays['obs']) for v in windows]
    t,n = max(lengths),len(windows)
    valid = np.arange(t)[:,None]<np.asarray(lengths)[None,:]
    batch = {}
    for k,v in windows[0].arrays.items():
        a = np.zeros((t,n,*v.shape[1:]),dtype=v.dtype)
        for j,w in enumerate(windows):
            a[:lengths[j],j] = w.arrays[k]
        batch[k] = torch.as_tensor(a,device=device)
    state = torch.as_tensor(np.stack([w.memory for w in windows]),device=device)
    return batch,state.flatten(0,1),torch.as_tensor(valid,device=device)


def update_ppo(policy, optimizer, trajectories, rng=None, *, seed=None, epochs=3, chunk_length=16,
               minibatch_chunks=4, gamma=.99, gae_lambda=.95, clip=.2, entropy_coef=.01,
               value_coef=.5, max_grad_norm=.5):
    """Apply clipped multi-agent PPO to complete team rollouts from one behavior policy.

    The episode/seat order within each window is preserved. Hidden states at
    truncation boundaries are reconstructed once from the behavior snapshot.
    Windows are shuffled with the caller's generator, independent of global RNG.
    Team reward/return counts once per real timestep in the value loss. The
    actor averages the clipped losses over living seats that had a choice.
    """
    for n in (epochs,chunk_length,minibatch_chunks):
        if not isinstance(n,int) or isinstance(n,bool) or n<=0:
            raise ValueError('Positive integer epochs, chunk length and batch size are required')
    if not 0<clip<1 or not math.isfinite(max_grad_norm) or max_grad_norm<=0 or not all(math.isfinite(v) and v>=0 for v in (entropy_coef,value_coef)):
        raise ValueError('Invalid PPO coefficients')
    if rng is not None and seed is not None:
        raise ValueError('Choose an RNG or a seed')
    rng = rng if isinstance(rng,np.random.Generator) else np.random.default_rng(seed if rng is None else rng)
    episodes = [_rollout(r,gamma,gae_lambda) for r in trajectories]
    if not episodes:
        raise ValueError('No rollout trajectories supplied')
    eligible_adv = []
    for a,_,_ in episodes:
        decisions = a['alive'] & (a['mask'].sum(-1)>1)
        eligible_adv.append(a['adv'][decisions.any(-1)])
    population = np.concatenate(eligible_adv)
    if len(population)>1 and float(population.std())>1e-6:
        center,std = float(population.mean()),float(population.std())
        for a,_,_ in episodes:
            a['adv'] = (a['adv']-center)/std
    chunks = _windows(policy, episodes, chunk_length)
    keys = ('policy_loss','value_loss','entropy','approx_kl','clip_fraction','grad_norm')
    totals = torch.zeros(len(keys),device=policy.device)
    batches = 0
    for _ in range(epochs):
        indices = rng.permutation(len(chunks))
        for offset in range(0,len(indices),minibatch_chunks):
            batch,init,valid = _padded([chunks[i] for i in indices[offset:offset+minibatch_chunks]],policy.device)
            x,mask,alive=batch['obs'],batch['mask'],batch['alive']
            logits,_=policy.actor.sequence(x.flatten(1,2),mask.flatten(1,2),init,alive.flatten(1,2))
            logits=logits.reshape_as(mask)
            logprob=F.log_softmax(logits,-1)
            selected=logprob.gather(-1,batch['actions'].unsqueeze(-1)).squeeze(-1)
            eligible=alive & (mask.sum(-1)>1)
            counts=eligible.sum(-1)
            decision_frames=(counts>0) & valid
            def actor_mean(v):
                per_frame=(v*eligible).sum(-1)/counts.clamp(min=1)
                return (per_frame*decision_frames).sum()/decision_frames.sum().clamp(min=1)
            log_ratio=torch.where(eligible,selected-batch['logp'],0.)
            ratio=log_ratio.exp()
            advantage=batch['adv'].unsqueeze(-1)
            surrogate=torch.minimum(ratio*advantage,ratio.clamp(1-clip,1+clip)*advantage)
            actor_loss=-actor_mean(surrogate)
            entropy=actor_mean(-(logprob.exp()*logprob).sum(-1))
            v=policy.critic(x,alive)
            vclip=batch['values']+(v-batch['values']).clamp(-clip,clip)
            err=torch.maximum((v-batch['returns']).square(),(vclip-batch['returns']).square())
            value_loss=.5*(err*valid).sum()/valid.sum()
            loss=actor_loss + value_coef*value_loss - entropy_coef*entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(policy.parameters(),max_grad_norm,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                totals+=torch.stack((actor_loss,value_loss,entropy,actor_mean(ratio-1-log_ratio),
                                     actor_mean(((ratio-1).abs()>clip).float()),grad))
                batches+=1
    stats=dict(zip(keys,(totals/batches).detach().cpu().tolist()))
    stats.update(epochs=epochs,minibatches=batches,windows=len(chunks),trajectories=len(episodes),
                 team_steps=sum(len(d) for _,_,d in episodes),
                 active_decisions=sum(int((a['alive'] & (a['mask'].sum(-1)>1)).sum()) for a,_,_ in episodes),
                 actor_parameters=policy.parameter_counts()['actor'],critic_parameters=policy.parameter_counts()['critic'])
    return stats
