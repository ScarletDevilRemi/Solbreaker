"""On-policy learning over the offline Blitz HUD's wait and seven visible scoreboard slots.

Actor input is local to one seat. The separate training critic pools the seven friendly
observations. Both use only the five public HUD fields and seven status tokens; final
outcomes and credited HP changes enter the learning target, never the networks.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .connection import atomic_write
from .neural_ppo import (_binary, _float_array, _pack, _unpack, make_optimizer,
                         optimizer_from_bytes, optimizer_to_bytes, resolve_device, team_gae)


SEATS, OBS_DIM, ACTION_DIM = 7, 26, 8
DAMAGE_DECAY_GAMES = 1024
SCHEMA = 1


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.status = nn.Sequential(nn.Linear(5, 32), nn.Tanh())
        self.slot = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh())

    def forward(self, obs, alive):
        hud = torch.where(alive[..., None], obs[..., :5], 0.)
        raw = obs[..., 5:].reshape(*obs.shape[:-1], 7, 3)
        visible = (raw[..., 0] > .5) & alive[..., None]
        slots = self.slot(torch.where(visible[..., None], raw, 0.))
        slots = torch.where(visible[..., None], slots, 0.)
        count = visible.sum(-1, keepdim=True)
        pooled = slots.sum(-2) / count.clamp_min(1)
        return torch.cat((self.status(hud), pooled, count.to(obs.dtype)/7), dim=-1), slots


class _Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = _Encoder()
        self.wait = nn.Sequential(nn.Linear(57, 32), nn.Tanh(), nn.Linear(32, 1))
        self.score = nn.Sequential(nn.Linear(81, 32), nn.Tanh(), nn.Linear(32, 1))
        for head in (self.wait, self.score):
            nn.init.orthogonal_(head[-1].weight, gain=.02)
            nn.init.zeros_(head[-1].bias)

    def forward(self, obs, mask, alive):
        seat, slots = self.encode(obs, alive)
        repeated = seat.unsqueeze(-2).expand(*slots.shape[:-1], seat.shape[-1])
        scores = self.score(torch.cat((repeated, slots), dim=-1)).squeeze(-1)
        return torch.cat((self.wait(seat), scores), dim=-1).masked_fill(~mask, -1.e9)


class _TeamValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = _Encoder()
        self.value = nn.Sequential(nn.Linear(58, 48), nn.Tanh(), nn.Linear(48, 1))

    def forward(self, obs, alive):
        seats, _ = self.encode(obs, alive)
        count = alive.sum(-1, keepdim=True)
        mean = (seats*alive[..., None]).sum(-2)/count.clamp_min(1)
        return self.value(torch.cat((mean, count.to(obs.dtype)/7), dim=-1)).squeeze(-1)


def _observations(obs, mask, alive, prefix):
    x = _float_array(obs, prefix+(OBS_DIM,), 'Blitz HUD')
    m = _binary(mask, prefix+(ACTION_DIM,), 'legal slot mask')
    a = _binary(alive, prefix, 'alive seats')
    visible = x[..., 5:].reshape(*prefix, 7, 3)[..., 0] > .5
    if (not m[..., 0].all() or np.any((x[..., 0] > .5) != a) or
            np.any(m[..., 1:] & ~(visible & a[..., None]))):
        raise ValueError('Expected legal wait and only visible, living seat decisions')
    return x,m,a


class CombatPolicy(nn.Module):
    """Permutation-equivariant slot scores; no slot ID, position, image or joystick input."""
    def __init__(self, seed=0, device='cpu'):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.actor, self.critic = _Actor(), _TeamValue()
        self.to(resolve_device(device))

    @property
    def device(self):
        return next(self.parameters()).device

    def parameter_counts(self):
        actor = sum(p.numel() for p in self.actor.parameters())
        critic = sum(p.numel() for p in self.critic.parameters())
        return dict(actor=actor, critic=critic, total=actor+critic)

    @torch.inference_mode()
    def act(self, obs, mask, alive, rng=None, *, deterministic=False):
        arrays = _observations(obs,mask,alive,(SEATS,))
        x,m,a = [torch.as_tensor(v, device=self.device) for v in arrays]
        logp = self.actor(x,m,a).log_softmax(-1).cpu().numpy()
        if deterministic:
            actions = logp.argmax(-1)
        else:
            if not isinstance(rng, np.random.Generator):
                raise ValueError('Stochastic Blitz play requires a NumPy Generator')
            probabilities = np.exp(logp.astype(np.float64))
            cumulative = probabilities.cumsum(-1)
            actions = (cumulative <= rng.random((SEATS,1))*cumulative[:, -1:]).sum(-1)
        return actions.astype(np.int64), logp[np.arange(SEATS),actions].copy(), float(self.critic(x,a))

    def to_bytes(self):
        return _pack(dict(combat_schema=np.array([SCHEMA],np.int32),
                          **{k:v.detach().cpu().numpy() for k,v in self.state_dict().items()}))

    @classmethod
    def from_bytes(cls, blob, device='cpu'):
        model = cls()
        specs = {k:(tuple(v.shape),np.dtype('float32')) for k,v in model.state_dict().items()}
        arrays = _unpack(blob, dict(combat_schema=((1,),np.dtype('int32')), **specs))
        if arrays.pop('combat_schema').item() != SCHEMA:
            raise ValueError('Unsupported Blitz slot policy schema')
        model.load_state_dict({k:torch.from_numpy(v) for k,v in arrays.items()})
        return model.to(resolve_device(device))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, self.to_bytes())

    @classmethod
    def load(cls, path, device='cpu'):
        with Path(path).open('rb') as stream:
            return cls.from_bytes(stream.read((8 << 20)+1),device)


def damage_weight(completed_games):
    if type(completed_games) is not int or completed_games < 0:
        raise ValueError('Completed game count must be a nonnegative integer')
    return max(0., 1. - completed_games/DAMAGE_DECAY_GAMES)


def team_rewards(credited_damage, enemy_hp_remaining, winner, side, *, completed_games):
    """At most one opening enemy HP pool of intermediate credit per whole room.

    Each interval earns at most its newly credited enemy damage AND the new drop
    below the previous lowest observed total remaining enemy HP. Healing/refills,
    repeated damage to restored HP, ally damage and shots cannot add extra credit.
    """
    outcome, team = np.asarray(winner), np.asarray(side)
    if (outcome.shape or team.shape or outcome.dtype.kind not in 'iu' or team.dtype.kind not in 'iu'
            or winner not in (0,1,2) or side not in (1,2)):
        raise ValueError('Expected a native team side and terminal winner or draw')
    credit = np.asarray(credited_damage, dtype=np.float64)
    hp = np.asarray(enemy_hp_remaining, dtype=np.float64)
    if (credit.ndim != 1 or not len(credit) or hp.shape != (len(credit)+1,) or
            not np.isfinite(credit).all() or not np.isfinite(hp).all() or
            (credit<0).any() or (hp<0).any() or hp[0]<=0):
        raise ValueError('Invalid native team-damage or remaining-HP series')
    low = np.minimum.accumulate(hp)
    new_hp_credit = np.minimum(credit,low[:-1]-low[1:])
    fractions = new_hp_credit / hp[0]
    weight = damage_weight(completed_games)
    terminal = .05 if winner==0 else float(winner==side)
    rewards = weight*fractions
    rewards[-1] += terminal
    return rewards.astype(np.float32), dict(damage_weight=weight, opening_enemy_hp=float(hp[0]),
                                           credited_enemy_damage=float(credit.sum()),
                                           eligible_new_enemy_hp=float(new_hp_credit.sum()),
                                           unweighted_damage_fraction=float(fractions.sum()),
                                           damage_reward=float(weight*fractions.sum()), terminal_utility=terminal)


def _actions(raw, shape):
    actions = np.asarray(raw)
    if actions.shape != shape or not np.issubdtype(actions.dtype,np.integer):
        raise ValueError('Expected one integer action per native seat observation')
    return actions.astype(np.int64,copy=False)


def _tensor(values, device):
    return torch.as_tensor(np.ascontiguousarray(values), device=device)


@torch.no_grad()
def _check_behavior(policy, ep, digest):
    if ep.get('behavior_sha256',digest) != digest:
        raise ValueError('Rollout belongs to another behavior checkpoint')
    for i in range(0,len(ep['obs']),128):
        s = slice(i,i+128)
        x,m,a,k = [_tensor(ep[key][s], policy.device) for key in ('obs','mask','alive','actions')]
        chosen = policy.actor(x,m,a).log_softmax(-1).gather(-1,k.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        value = policy.critic(x,a).cpu().numpy()
        if (not np.allclose(chosen,ep['logp'][s],rtol=1e-5,atol=2e-5)
                or not np.allclose(value,ep['values'][s],rtol=1e-5,atol=2e-5)):
            raise ValueError('Stored probabilities or values differ from the current behavior policy')


def _episode(raw, completed_games, gamma, gae_lambda):
    if not isinstance(raw.get('sampled'),(bool,np.bool_)) or not raw['sampled']:
        raise ValueError('PPO requires a stochastically sampled on-policy room')
    n = len(raw['values'])
    if n < 1:
        raise ValueError('Empty Blitz trajectory')
    x,m,a = _observations(raw['obs'], raw['mask'], raw['alive'], (n,SEATS))
    k = _actions(raw['actions'],(n,SEATS))
    if ((k<0).any() or (k>=ACTION_DIM).any() or not np.take_along_axis(m,k[...,None],axis=-1).all()):
        raise ValueError('Rollout selected an illegal slot')
    done = _binary(raw['done'],(n,),'room terminal boundary')
    if not done[-1] or done[:-1].any():
        raise ValueError('Supply each complete native room separately')
    lp = _float_array(raw['logp'],(n,SEATS),'sampled log probability')
    values = _float_array(raw['values'],(n,),'team values')
    r, summary = team_rewards(raw['credited_damage'],raw['enemy_hp_remaining'],raw['winner'],raw['side'],
                              completed_games=completed_games)
    adv, ret = team_gae(r,values,done,gamma=gamma,gae_lambda=gae_lambda)
    ep = dict(obs=x, mask=m, alive=a, actions=k, logp=lp, values=values, adv=adv, returns=ret)
    if 'behavior_sha256' in raw:
        ep['behavior_sha256'] = raw['behavior_sha256']
    return ep, summary


def update_ppo(policy, optimizer, episodes, *, seed, completed_games, epochs=3, minibatch_frames=64,
               gamma=1., gae_lambda=1., clip=.2, entropy_coef=.01, value_coef=.5, max_grad_norm=.5):
    """Train on fresh complete team episodes. Team utility/value are counted once per frame."""
    if (type(epochs) is not int or epochs<1 or type(minibatch_frames) is not int or minibatch_frames<1
            or not math.isfinite(clip) or not 0<clip<1 or not math.isfinite(max_grad_norm) or max_grad_norm<=0
            or not all(math.isfinite(v) and v>=0 for v in (entropy_coef,value_coef))):
        raise ValueError('Invalid Blitz PPO settings')
    groups = [_episode(raw,completed_games,gamma,gae_lambda) for raw in episodes]
    if not groups:
        raise ValueError('At least one complete training episode is required')
    digest = hashlib.sha256(policy.to_bytes()).hexdigest()
    for ep,_ in groups:
        _check_behavior(policy,ep,digest)
    data = {k:np.concatenate([ep[k] for ep,_ in groups]) for k in
            ('obs','mask','alive','actions','logp','values','adv','returns')}
    active = data['alive'] & (data['mask'].sum(-1)>1)
    informative = data['adv'][active.any(-1)]
    if len(informative)>1 and informative.std()>1e-6:
        data['adv'] = (data['adv']-informative.mean())/informative.std()
    n = len(data['values'])
    batches = 0
    totals = dict(policy_loss=0., value_loss=0., entropy=0., approx_kl=0., clip_fraction=0., grad_norm=0.)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0,n,minibatch_frames):
            ids = order[start:start+minibatch_frames]
            x,m,a,k,old_lp,old_value,adv,ret = [_tensor(data[key][ids],policy.device) for key in
                                               ('obs','mask','alive','actions','logp','values','adv','returns')]
            v = policy.critic(x,a)
            clipped = old_value + (v-old_value).clamp(-clip,clip)
            value_loss = .5*torch.maximum((v-ret).square(),(clipped-ret).square()).mean()
            eligible = a & (m.sum(-1)>1)
            actor_loss = entropy = kl = clipped_fraction = v.new_zeros(())
            if eligible.any():
                counts = eligible.sum(-1)
                def frame_mean(term):
                    return ((term*eligible).sum(-1)/counts.clamp_min(1))[counts>0].mean()
                lp = policy.actor(x,m,a).log_softmax(-1)
                diff = torch.where(eligible,lp.gather(-1,k.unsqueeze(-1)).squeeze(-1)-old_lp,0.)
                ratio = diff.exp()
                gains = adv[:,None]
                actor_loss = -frame_mean(torch.minimum(ratio*gains,ratio.clamp(1-clip,1+clip)*gains))
                entropy = frame_mean(-(lp.exp()*lp).sum(-1))
                with torch.no_grad():
                    kl = frame_mean(ratio-1-diff)
                    clipped_fraction = frame_mean(((ratio-1).abs()>clip).float())
            optimizer.zero_grad(set_to_none=True)
            (actor_loss+value_coef*value_loss-entropy_coef*entropy).backward()
            norm = nn.utils.clip_grad_norm_(policy.parameters(),max_grad_norm,error_if_nonfinite=True)
            optimizer.step()
            for key, term in zip(totals,(actor_loss,value_loss,entropy,kl,clipped_fraction,norm),strict=True):
                totals[key] += float(term.detach())
            batches += 1
    stats = {k:v/batches for k,v in totals.items()}
    summaries = [summary for _,summary in groups]
    stats.update(episodes=len(groups), team_frames=n, active_seat_decisions=int(active.sum()),
                 minibatches=batches, epochs=epochs, behavior_sha256=digest,
                 damage_weight=damage_weight(completed_games),
                 mean_terminal_utility=float(np.mean([s['terminal_utility'] for s in summaries])),
                 mean_damage_reward=float(np.mean([s['damage_reward'] for s in summaries])),
                 episode_rewards=summaries)
    return stats


def warm_start(policy, teacher_samples, *, seed, steps=96, batch_size=256, learning_rate=.001):
    """Optional imitation of witnessed stock submissions or certified opportunities to wait.

    Wait and submit receive equal group weight when both occur. No probabilities
    from these off-policy labels enter PPO. The baseline critic stays untouched.
    """
    if (type(steps) is not int or steps<=0 or type(batch_size) is not int or batch_size<=0
            or not math.isfinite(learning_rate) or learning_rate<=0):
        raise ValueError('Invalid stock imitation settings')
    rows = []
    for ep in teacher_samples:
        n = len(ep['obs'])
        x,m,a = _observations(ep['obs'],ep['mask'],ep['alive'],(n,SEATS))
        k = _actions(ep['teacher_actions'],(n,SEATS))
        marked = _binary(ep['teacher_valid'],(n,SEATS),'verified stock labels')
        labels = k[marked]
        if ((labels<0).any() or (labels>=ACTION_DIM).any() or
                not np.take_along_axis(m[marked],labels[:,None],axis=-1).all()):
            raise ValueError('A verified stock action is illegal on that observed frame')
        use = marked & a & (m.sum(-1)>1)
        if use.any():
            rows.append((x[use],m[use],k[use]))
    if not rows:
        raise ValueError('No trusted stock decisions with a legal choice')
    x,m,k = [_tensor(np.concatenate(col),policy.device) for col in zip(*rows,strict=True)]
    a = torch.ones_like(k,dtype=torch.bool)
    groups = [ids for ids in (torch.where(k==0)[0],torch.where(k!=0)[0]) if len(ids)]
    def metrics():
        loss,accuracy = 0.,0.
        with torch.no_grad():
            for ids in groups:
                correct = 0
                nll = 0.
                for ix in ids.split(512):
                    logits = policy.actor(x[ix],m[ix],a[ix])
                    correct += int((logits.argmax(-1)==k[ix]).sum())
                    nll += float(F.cross_entropy(logits,k[ix],reduction='sum'))
                loss += nll/len(ids)
                accuracy += correct/len(ids)
        return dict(balanced_cross_entropy=loss/len(groups),balanced_accuracy=accuracy/len(groups))
    before = metrics()
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(policy.actor.parameters(),lr=learning_rate)
    for _ in range(steps):
        sizes = rng.multinomial(batch_size,np.ones(len(groups))/len(groups))
        ix = torch.cat([ids[_tensor(rng.integers(len(ids),size=int(n)),policy.device)] for ids,n in zip(groups,sizes,strict=True) if n])
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(policy.actor(x[ix],m[ix],a[ix]),k[ix])
        loss.backward()
        nn.utils.clip_grad_norm_(policy.actor.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    return dict(teacher_decisions=len(k), waits=int((k==0).sum()), submissions=int((k!=0).sum()),
                steps=steps, before=before, after=metrics())
