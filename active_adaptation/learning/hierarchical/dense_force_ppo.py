"""GT-force residual teacher -> causal adaptation -> estimated-force residual PPO.

The estimator follows CEER's direct privileged adaptation MLP (512/256 + MSE),
expanded to a vector per link. It is not the frozen low-level state estimator.
"""
from copy import deepcopy
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from tensordict import TensorDict
from tensordict.nn import TensorDictModule as Mod,TensorDictSequential as Seq
from torchrl.data import Unbounded
from .root_ppo import RootPPOPolicy
from .sonic_residual_ppo import SonicResidualPPO
from active_adaptation.learning.ppo.common import make_mlp,make_batch
from active_adaptation.learning.modules.distributions import IndependentNormal


def plain(module):
    return module.module if isinstance(module,torch.nn.parallel.DistributedDataParallel) else module

class ForceEstimator(nn.Module):
    def __init__(self,dim,norm,output_scale=1.):
        super().__init__();self.net=nn.Sequential(make_mlp([512,256],norm=norm),nn.LazyLinear(dim))
        self.output_scale=output_scale
    def forward(self,x):
        result=self.net(x);forces=result.reshape(*result.shape[:-1],-1,3)
        return (forces/forces.norm(dim=-1,keepdim=True).clamp_min(1.)).flatten(-2)*self.output_scale


class ForceLatentEstimator(nn.Module):
    """Predict the teacher's compact code directly; no per-3-vector force cap."""

    def __init__(self, latent_dim, norm):
        super().__init__()
        self.net = nn.Sequential(make_mlp([512, 256], norm=norm), nn.Linear(256, latent_dim), nn.Tanh())

    def forward(self, history):
        return self.net(history)


class CurrentFrameForceEstimator(nn.Module):
    """Estimate the current physical wrench at each trained point, in newtons."""

    def __init__(self, force_dim, norm, max_force_N=30.):
        super().__init__()
        self.net = nn.Sequential(make_mlp([512, 256], norm=norm), nn.Linear(256, force_dim), nn.Tanh())
        self.max_force_N = float(max_force_N)

    def forward(self, history):
        return self.net(history) * self.max_force_N


class EstimatedForceHistoryEncoder(nn.Module):
    """Append each current-force estimate and return selected history, optionally encoded."""

    def __init__(self, force_encoder, history_offsets, force_dim):
        super().__init__()
        self.force_encoder = force_encoder
        self.history_offsets = tuple(int(x) for x in history_offsets)
        if not self.history_offsets or self.history_offsets[0] != 0 or min(self.history_offsets) < 0:
            raise ValueError(f"Invalid force-history offsets: {self.history_offsets}")
        self.history = None
        self.force_dim = int(force_dim)

    def forward(self, current_force, is_init):
        if current_force.ndim != 2 or current_force.shape[-1] != self.force_dim:
            raise ValueError(f"Expected [batch,{self.force_dim}] current forces, got {tuple(current_force.shape)}")
        batch = current_force.shape[0]
        history_len = max(self.history_offsets) + 1
        if (self.history is None or self.history.shape[0] != batch or
                self.history.device != current_force.device or self.history.dtype != current_force.dtype):
            self.history = current_force.new_zeros(batch, history_len, self.force_dim)
        reset = is_init.reshape(batch, -1).any(-1).bool()
        self.history[reset] = 0.
        active = ~reset
        if active.any():
            self.history[active, 1:] = self.history[active, :-1].clone()
            self.history[active, 0] = current_force[active]
        force_history = torch.cat([self.history[:, offset] for offset in self.history_offsets], dim=-1)
        return force_history if self.force_encoder is None else self.force_encoder(force_history)


class ForceAndStateEstimator(nn.Module):
    """Two estimates from the same history of public observations."""

    def __init__(self, force_dim, state_dim, norm, force_output_scale, force_representation='vector', current_force_dim=None):
        super().__init__()
        if force_representation == 'latent':
            self.force = ForceLatentEstimator(force_dim, norm)
        elif force_representation in ('current_vector', 'current_history'):
            if current_force_dim is None:
                raise ValueError('current_force_dim is required for current_vector estimation')
            self.force = CurrentFrameForceEstimator(current_force_dim, norm, force_output_scale)
        else:
            self.force = ForceEstimator(force_dim, norm, force_output_scale)
        self.state = nn.Sequential(make_mlp([512, 256], norm=norm), nn.LazyLinear(state_dim))

    def forward(self, history):
        return self.force(history), self.state(history)


def teacher_inputs(force, state_dim):
    if not state_dim:
        return force.clone()
    # The teacher uses GT forces. Reserve these columns for student state estimates.
    return force.clone(), force.new_zeros((*force.shape[:-1], state_dim))


def zero_priv_input(force, state_dim):
    return force.new_zeros((*force.shape[:-1], state_dim))


class ForceLatentEncoder(nn.Module):
    """Compress the privileged force history to the code consumed by the actor."""

    def __init__(self, force_dim, latent_dim, norm):
        super().__init__()
        self.net = nn.Sequential(
            make_mlp([512, 256], norm=norm),
            nn.Linear(256, latent_dim),
            nn.Tanh(),
        )

    def forward(self, force):
        return self.net(force)

class DenseForcePPO(RootPPOPolicy):
    def __init__(self,cfg,observation_spec,*args,**kwargs):
        self.phase=cfg.phase
        if self.phase not in ('teacher','distill','finetune'):raise ValueError(self.phase)
        self.force_representation = str(cfg.get('force_representation', 'vector'))
        if self.force_representation not in ('vector', 'latent', 'current_vector', 'current_history'):
            raise ValueError(f'Unknown force representation: {self.force_representation}')
        self.force_latent_dim = int(cfg.get('force_latent_dim', 32))
        self.force_output_scale = float(cfg.get('force_output_scale', 1.))
        self.force_current_dim = int(cfg.get('force_current_dim', 24))
        self.force_history_offsets = tuple(int(x) for x in cfg.get('force_history_offsets', (0, 1, 2, 4, 8, 16)))
        self.force_loss_mode = str(cfg.get('force_loss_mode', 'uniform'))
        if self.force_loss_mode not in ('uniform', 'active_point_balanced'):
            raise ValueError(f'Unknown force loss mode: {self.force_loss_mode}')
        self.active_force_threshold_N = float(cfg.get('active_force_threshold_N', 1.0))
        self.inactive_force_loss_weight = float(cfg.get('inactive_force_loss_weight', 0.1))
        self.uses_force_encoder = self.force_representation in ('latent', 'current_vector')
        self.estimates_current_force = self.force_representation in ('current_vector', 'current_history')
        self.estimate_priv = 'priv_estimator_gt_' in observation_spec.keys()
        self.priv_dim = 0
        self.estimator_output_keys = ['force_current_estimate_' if self.estimates_current_force else 'force_input_']
        if self.estimate_priv:
            self.estimator_output_keys.append('priv_input_')
        self.actor_input_keys = ['policy', 'force_input_']
        if self.estimate_priv:
            self.actor_input_keys.append('priv_input_')
        if list(cfg.in_keys)!=self.actor_input_keys:raise ValueError('Unaudited actor inputs')
        observation_spec=observation_spec.clone()
        force_dim = observation_spec['force_gt_'].shape[-1]
        if self.force_representation == 'current_history':
            if force_dim != self.force_current_dim * len(self.force_history_offsets):
                raise ValueError(f'Force history dim {force_dim} does not match {self.force_current_dim}x{len(self.force_history_offsets)}')
            observation_spec['force_input_'] = observation_spec['force_gt_'].clone()
        elif self.uses_force_encoder:
            if self.force_latent_dim <= 0:
                raise ValueError('force_latent_dim must be positive')
            if self.force_representation == 'current_vector' and force_dim != self.force_current_dim * len(self.force_history_offsets):
                raise ValueError(f'Force history dim {force_dim} does not match {self.force_current_dim}x{len(self.force_history_offsets)}')
            force_spec = observation_spec['force_gt_']
            observation_spec['force_input_'] = Unbounded(
                shape=(*force_spec.shape[:-1], self.force_latent_dim), device=kwargs.get('device', 'cpu'))
        else:
            observation_spec['force_input_']=observation_spec['force_gt_'].clone()
        if self.estimate_priv:
            observation_spec['priv_input_'] = observation_spec['priv_estimator_gt_'].clone()
            self.priv_dim = observation_spec['priv_input_'].shape[-1]
            estimator_force_dim = (self.force_current_dim if self.estimates_current_force else
                                   self.force_latent_dim if self.force_representation == 'latent' else force_dim)
            estimator_net = ForceAndStateEstimator(
                estimator_force_dim, self.priv_dim, cfg.layer_norm, self.force_output_scale,
                ('current_vector' if self.force_representation == 'current_history' else self.force_representation),
                current_force_dim=self.force_current_dim)
        else:
            if self.estimates_current_force:
                estimator_net = CurrentFrameForceEstimator(self.force_current_dim, cfg.layer_norm, self.force_output_scale)
            elif self.force_representation == 'latent':
                estimator_net = ForceLatentEstimator(self.force_latent_dim, cfg.layer_norm)
            else:
                estimator_net = ForceEstimator(force_dim, cfg.layer_norm, self.force_output_scale)
        super().__init__(cfg,observation_spec,*args,**kwargs)
        self.force_encoder = None
        if self.uses_force_encoder:
            encoder = ForceLatentEncoder(force_dim, self.force_latent_dim, cfg.layer_norm).to(self.device)
            encoder(torch.zeros(1, force_dim, device=self.device))
            if torch.distributed.is_initialized():
                encoder = torch.nn.parallel.DistributedDataParallel(
                    encoder, device_ids=[self.device.index], broadcast_buffers=False)
            self.force_encoder = encoder
            if self.phase != 'teacher':
                self.force_encoder.requires_grad_(False)
            else:
                # PPO must optimize the encoder and the teacher actor together.
                self.opt_actor = torch.optim.Adam(
                    list(self.actor.parameters()) + list(self.force_encoder.parameters()), lr=cfg.lr)
        if self.estimate_priv and self.phase == 'teacher':
            with torch.no_grad():
                plain(self.actor).get_parameter('module.0.module.1.module.0.weight')[:, -self.priv_dim:].zero_()
        self.teacher=deepcopy(plain(self.actor)).requires_grad_(False).eval()
        estimator=Mod(estimator_net,['estimator_history_'],self.estimator_output_keys).to(self.device)
        estimator(observation_spec.zero().to(self.device))
        if torch.distributed.is_initialized():
            estimator=torch.nn.parallel.DistributedDataParallel(estimator,device_ids=[self.device.index],broadcast_buffers=False)
        self.estimator=estimator
        self.opt_estimator=torch.optim.Adam(self.estimator.parameters(),lr=cfg.estimator_lr)
        self.stage_initialized=self.phase=='teacher'

    def _do_lr_schedule(self,kl):return SonicResidualPPO._do_lr_schedule(self,kl)

    def get_rollout_policy(self,mode='train'):
        actor=plain(self.actor) if mode in ('eval','deploy') else self.actor
        if self.phase=='teacher':
            if self.uses_force_encoder:
                encoder = plain(self.force_encoder) if mode in ('eval','deploy') else self.force_encoder
                modules = [Mod(encoder, ['force_gt_'], ['force_input_'])]
                if self.estimate_priv:
                    modules.append(Mod(partial(zero_priv_input, state_dim=self.priv_dim),
                                       ['force_gt_'], ['priv_input_']))
                modules.append(actor)
                return Seq(*modules)
            teacher_output_keys = (['force_input_', 'priv_input_'] if self.estimates_current_force
                                    and self.estimate_priv else
                                    ['force_input_'] if self.estimates_current_force else
                                    self.estimator_output_keys)
            inputs = Mod(partial(teacher_inputs, state_dim=self.priv_dim), ['force_gt_'], teacher_output_keys)
            return Seq(inputs,actor)
        estimator=plain(self.estimator) if mode in ('eval','deploy') else self.estimator
        # No force_gt_, future target, reference motion or privileged fields.
        if self.estimates_current_force:
            force_encoder = (plain(self.force_encoder) if mode in ('eval','deploy') else self.force_encoder) \
                if self.force_representation == 'current_vector' else None
            history_processor = EstimatedForceHistoryEncoder(
                force_encoder, self.force_history_offsets, self.force_current_dim).to(self.device)
            modules = [estimator, Mod(history_processor,
                                      ['force_current_estimate_', 'is_init'], ['force_input_'])]
            modules.append(actor)
            return Seq(*modules)
        return Seq(estimator,actor)

    @torch.no_grad()
    def teacher_targets(self,td):
        # Bound transient activations when supervising large N x T rollouts.
        # Teacher is feed-forward with LayerNorm, so rows are independent.
        flat=td.reshape(-1)
        result=torch.empty(len(flat),self.action_dim,device=self.device,dtype=td['policy'].dtype)
        for start in range(0,len(flat),65536):
            batch=flat[start:start+65536]
            force = batch['force_gt_']
            if self.uses_force_encoder:
                force = self.force_encoder(force)
            teacher_td=TensorDict({'policy':batch['policy'],'force_input_':force},batch.batch_size)
            if self.estimate_priv:
                teacher_td['priv_input_'] = force.new_zeros((len(batch), self.priv_dim))
            self.teacher(teacher_td)
            result[start:start+len(batch)]=teacher_td['loc']
        return result.reshape(*td.batch_size,self.action_dim)

    def _estimator_update(self,td):
        keys = ['estimator_history_', 'force_gt_', 'is_init']
        if self.estimate_priv:
            keys.append('priv_estimator_gt_')
        td = td.select(*keys)
        values=[]
        raw_current_force_values=[]
        state_values=[]
        for _ in range(self.cfg.estimator_epochs):
            for mb in make_batch(td,self.num_minibatches):
                out=self.estimator(mb.select('estimator_history_'))
                valid=(~mb['is_init']).float()
                count = valid.sum().clamp_min(1)
                target = mb['force_gt_']
                if self.estimates_current_force:
                    target = target[..., :self.force_current_dim]
                    force_error = (out['force_current_estimate_'] - target) / self.force_output_scale
                    if self.force_loss_mode == 'active_point_balanced':
                        if self.force_current_dim % 3 != 0:
                            raise ValueError(f'Expected XYZ force vectors, got force_current_dim={self.force_current_dim}')
                        num_points = self.force_current_dim // 3
                        predicted_points = out['force_current_estimate_'].reshape(-1, num_points, 3)
                        target_points = target.reshape(-1, num_points, 3)
                        squared_error = ((predicted_points - target_points) / self.force_output_scale).square().mean(-1)
                        squared_prediction = (predicted_points / self.force_output_scale).square().mean(-1)
                        valid_mask = (~mb['is_init'].reshape(-1).bool())
                        active_mask = target_points.norm(dim=-1) > self.active_force_threshold_N
                        point_losses = []
                        for point_index in range(num_points):
                            point_active = valid_mask & active_mask[:, point_index]
                            point_inactive = valid_mask & ~active_mask[:, point_index]
                            active_loss = (squared_error[point_active, point_index].mean()
                                           if point_active.any() else squared_error[:, point_index].sum() * 0.)
                            inactive_loss = (squared_prediction[point_inactive, point_index].mean()
                                             if point_inactive.any() else squared_prediction[:, point_index].sum() * 0.)
                            point_losses.append(active_loss + self.inactive_force_loss_weight * inactive_loss)
                        force_loss = torch.stack(point_losses).mean()
                        raw_current_force_values.append(
                            (force_error.square().mean(-1, keepdim=True) * valid).sum() / count
                        )
                    else:
                        force_loss=(force_error.square().mean(-1,keepdim=True)*valid).sum()/count
                elif self.force_representation == 'latent':
                    with torch.no_grad():
                        target = self.force_encoder(target)
                    force_error = out['force_input_'] - target
                    force_loss=(force_error.square().mean(-1,keepdim=True)*valid).sum()/count
                else:
                    force_error=(out['force_input_']-target) / self.force_output_scale
                    force_loss=(force_error.square().mean(-1,keepdim=True)*valid).sum()/count
                loss = force_loss
                if self.estimate_priv:
                    state_error = out['priv_input_'] - mb['priv_estimator_gt_']
                    state_loss = (state_error.square().mean(-1,keepdim=True)*valid).sum()/count
                    loss = loss + self.cfg.priv_estimator_weight * state_loss
                    state_values.append(state_loss.detach())
                self.opt_estimator.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(self.estimator.parameters(),1.);self.opt_estimator.step()
                values.append(force_loss.detach())
        force_mse = torch.stack(values).mean().item()
        if self.estimates_current_force:
            reported_mse = (torch.stack(raw_current_force_values).mean().item()
                            if raw_current_force_values else force_mse)
            info = {'adapt/current_force_component_rmse_N': self.force_output_scale * reported_mse**.5}
            if self.force_loss_mode == 'active_point_balanced':
                info['adapt/current_force_point_balanced_loss'] = force_mse
        elif self.force_representation == 'latent':
            info = {'adapt/force_latent_mse': force_mse, 'adapt/force_latent_rmse': force_mse**.5}
        else:
            info = {'adapt/force_mse_scaled': force_mse, 'adapt/force_component_rmse_N': 30 * force_mse**.5}
        if self.estimate_priv:
            info['adapt/priv_velocity_rmse_m_s'] = torch.stack(state_values).mean().sqrt().item()
        return info

    def train_op(self,td,vecnorm):
        if not self.stage_initialized:raise RuntimeError('Student stages require a preceding-stage checkpoint')
        if self.phase=='teacher':
            if not self.estimate_priv:
                return super().train_op(td,vecnorm)
            ppo_data = td.exclude('estimator_history_', 'priv_estimator_gt_')
            info = super().train_op(ppo_data,vecnorm)
            info.update(self._estimator_update(td))
            return info
        td['teacher_loc_']=self.teacher_targets(td)
        if self.phase=='distill':
            losses=[]
            actor_data = td.select(*self.actor_input_keys, 'is_init', 'teacher_loc_')
            for _ in range(self.cfg.distill_epochs):
                for mb in make_batch(actor_data,self.num_minibatches):
                    # DAgger: query teacher on student-visited states. Cached
                    # predicted forces are those used during this rollout.
                    out=self.actor(mb.select(*self.actor_input_keys))
                    valid=(~mb['is_init']).float()
                    loss=((out['loc'].tanh()-mb['teacher_loc_'].tanh()).square().mean(-1,keepdim=True)*valid).sum()/valid.sum().clamp_min(1)
                    loss=loss+0.*out['scale'].sum() # keep DDP log-std graph explicit
                    self.opt_actor.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.actor.parameters(),1.);self.opt_actor.step()
                    losses.append(loss.detach())
            info={'adapt/imitation_loss':torch.stack(losses).mean().item()};self.num_updates+=1
        else:
            ppo_data = td.exclude('estimator_history_', 'priv_estimator_gt_')
            info=super().train_op(ppo_data,vecnorm)
        # Update estimator AFTER PPO: changing its predictions during PPO would
        # invalidate the stored behavior distribution/importance ratios.
        info.update(self._estimator_update(td))
        return info

    def _update(self,mb):
        if self.phase=='teacher':
            if self.uses_force_encoder:
                mb['force_input_'] = self.force_encoder(mb['force_gt_'])
                loc_old=mb['loc'].clone();scale_old=mb['scale'].clone()
                action_old=mb['action'].clone();logp_old=mb['sample_log_prob'].clone()
                valid=~mb['is_init'];mb=mb.exclude('next','sample_log_prob','action')
                self.actor(mb);values=self.critic(mb)['state_value']
                dist=IndependentNormal(mb['loc'],mb['scale'])
                logp=dist.log_prob(action_old);entropy=dist.entropy().mean()
                ratio=torch.exp(logp-logp_old).unsqueeze(-1)
                policy_loss=-torch.mean(torch.min(
                    mb['adv']*ratio,
                    mb['adv']*ratio.clamp(1-self.clip_param,1+self.clip_param))*valid)
                value_loss=(F.mse_loss(values,mb['ret'],reduction='none')*valid).mean()
                loss=policy_loss-self.entropy_coef*entropy+value_loss
                self.opt_actor.zero_grad();self.opt_critic.zero_grad();loss.backward()
                actor_parameters=list(self.actor.parameters())+list(self.force_encoder.parameters())
                actor_grad=nn.utils.clip_grad_norm_(actor_parameters,1.)
                critic_grad=nn.utils.clip_grad_norm_(self.critic.parameters(),1.)
                self.opt_actor.step();self.opt_critic.step()
                with torch.no_grad():
                    kl=(torch.log(mb['scale']/scale_old)+(scale_old.square()+(loc_old-mb['loc']).square())/
                        (2*mb['scale'].square())-.5).sum(-1).mean()
                return {'actor/policy_loss':policy_loss.detach(),'actor/entropy':entropy.detach(),
                    'actor/actor_grad_norm':actor_grad.detach(),'actor/kl':kl.detach(),
                    'actor/clamp_ratio':((ratio-1).abs()>self.clip_param).float().mean().detach(),
                    'critic/value_loss':value_loss.detach(),'critic/critic_grad_norm':critic_grad.detach()}
            return super()._update(mb)
        loc_old=mb['loc'].clone();scale_old=mb['scale'].clone();action_old=mb['action'].clone();logp_old=mb['sample_log_prob'].clone()
        valid=~mb['is_init'];mb=mb.exclude('next','sample_log_prob','action')
        self.actor(mb);values=self.critic(mb)['state_value']
        dist=IndependentNormal(mb['loc'],mb['scale']);logp=dist.log_prob(action_old);entropy=dist.entropy().mean()
        ratio=torch.exp(logp-logp_old).unsqueeze(-1)
        policy_loss=-torch.mean(torch.min(mb['adv']*ratio,mb['adv']*ratio.clamp(1-self.clip_param,1+self.clip_param))*valid)
        value_loss=(F.mse_loss(values,mb['ret'],reduction='none')*valid).mean()
        imitation=((mb['loc'].tanh()-mb['teacher_loc_'].tanh()).square().mean(-1,keepdim=True)*valid).mean()
        loss=policy_loss-self.entropy_coef*entropy+value_loss+self.cfg.imitation_weight*imitation
        self.opt_actor.zero_grad();self.opt_critic.zero_grad();loss.backward()
        actor_grad=nn.utils.clip_grad_norm_(self.actor.parameters(),1.);critic_grad=nn.utils.clip_grad_norm_(self.critic.parameters(),1.)
        self.opt_actor.step();self.opt_critic.step()
        with torch.no_grad():
            kl=(torch.log(mb['scale']/scale_old)+(scale_old.square()+(loc_old-mb['loc']).square())/(2*mb['scale'].square())-.5).sum(-1).mean()
        return {'actor/policy_loss':policy_loss.detach(),'actor/entropy':entropy.detach(),'actor/actor_grad_norm':actor_grad.detach(),
            'actor/clamp_ratio':((ratio-1).abs()>self.clip_param).float().mean().detach(),'actor/kl':kl.detach(),
            'critic/value_loss':value_loss.detach(),'critic/critic_grad_norm':critic_grad.detach(),'adapt/imitation_loss':imitation.detach()}

    def state_dict(self):
        state=super().state_dict()
        state.update(phase=self.phase,estimator=plain(self.estimator).state_dict(),teacher=self.teacher.state_dict(),
            optimizer_actor=self.opt_actor.state_dict(),optimizer_critic=self.opt_critic.state_dict(),optimizer_estimator=self.opt_estimator.state_dict())
        state['force_representation'] = self.force_representation
        if self.uses_force_encoder:
            state['force_latent_dim'] = self.force_latent_dim
            state['force_encoder'] = plain(self.force_encoder).state_dict()
        if self.estimates_current_force:
            state['force_current_dim'] = self.force_current_dim
            state['force_history_offsets'] = self.force_history_offsets
        return state

    def load_state_dict(self,state_dict,strict=True):
        source=state_dict.get('phase')
        if source is None:raise ValueError('Expected a dense-force staged checkpoint')
        saved_representation = state_dict.get('force_representation', 'vector')
        if saved_representation != self.force_representation:
            raise ValueError(f'Cannot load {saved_representation} force checkpoint into {self.force_representation} policy')
        if self.uses_force_encoder and int(state_dict.get('force_latent_dim', -1)) != self.force_latent_dim:
            raise ValueError('Force latent dimension differs from the checkpoint')
        if self.estimates_current_force:
            if int(state_dict.get('force_current_dim', -1)) != self.force_current_dim:
                raise ValueError('Current force dimension differs from the checkpoint')
            if tuple(state_dict.get('force_history_offsets', ())) != self.force_history_offsets:
                raise ValueError('Force-history offsets differ from the checkpoint')
        if source!=self.phase and (source,self.phase) not in [('teacher','distill'),('distill','finetune')]:
            raise ValueError(f'Invalid stage transition {source} -> {self.phase}')
        super().load_state_dict(state_dict,strict=strict)
        if self.uses_force_encoder:
            if 'force_encoder' not in state_dict:
                raise ValueError('Latent-force checkpoint is missing its learned force encoder')
            plain(self.force_encoder).load_state_dict(state_dict['force_encoder'], strict=strict)
        # Legacy GT-force teachers did not train their estimator and may
        # use a different history length. Jointly trained estimators carry over.
        if self.estimate_priv or source != 'teacher' or self.phase != 'distill':
            plain(self.estimator).load_state_dict(state_dict['estimator'], strict=strict)
            if self.estimate_priv and source != self.phase:
                self.opt_estimator.load_state_dict(state_dict['optimizer_estimator'])
        else:
            print('[DenseForcePPO] Teacher -> distill: initialized force estimator from scratch.', flush=True)
        self.teacher.load_state_dict(state_dict['actor'] if source=='teacher' else state_dict['teacher'])
        if source==self.phase:
            for name in ('actor','critic','estimator'):
                getattr(self,'opt_'+name).load_state_dict(state_dict['optimizer_'+name])
        else:
            self.num_updates=0;self.progress=0.;self.current_lr=self.cfg.lr;self.entropy_coef=self.cfg.entropy_coef_start
        self.stage_initialized=True
