"""Training cost for the spring error at the scheduled aligned contacts."""
import math

import torch

from active_adaptation.utils.math import quat_apply
from .locomotion import Reward


class aligned_contact_spring_error(Reward):
    def __init__(self, env, weight, force_scale_N=8., max_cost=2.):
        super().__init__(env, weight)
        self.command = env.command_manager
        if getattr(self.command, "online_feedback_stiffness", 0.) <= 0.:
            raise ValueError("Contact spring error requires positive aligned online stiffness")
        if not all(math.isfinite(v) and v > 0. for v in (force_scale_N, max_cost)):
            raise ValueError("Contact spring error normalization and cap must be positive and finite")
        self.force_scale_N = force_scale_N
        self.max_cost = max_cost
        self.command.record_contact_targets = True
        self.interval_targets = None

    def step(self, substep):
        if substep == 0:
            # The command advances to a new anchor before reward computation.
            # Keep the anchor and mask that governed the interval just executed.
            self.interval_targets = self.command.contact_targets

    def compute(self):
        if self.interval_targets is None:
            return self.command.force.new_zeros(self.num_envs, 1)
        anchor, active = self.interval_targets
        data = self.command.asset.data
        ids = self.command.point_ids
        local = self.command.local[None].expand(self.num_envs, -1, -1)
        positions = data.body_pos_w[:, ids] + quat_apply(data.body_quat_w[:, ids], local)
        distance = (anchor - positions).norm(dim=-1)
        normalized = distance * (self.command.online_feedback_stiffness / self.force_scale_N)
        huber = torch.nn.functional.huber_loss(normalized, torch.zeros_like(normalized), reduction="none")
        huber = huber.clamp_max(self.max_cost)
        return -(huber * active).sum(-1, keepdim=True) / active.sum(-1, keepdim=True).clamp_min(1)


class jacobian8_contact_spring_error(Reward):
    """Penalize position error at the currently selected online Jacobian contacts.

    This mirrors ``aligned_contact_spring_error`` for the 8KP Jacobian command:
    selected links are asked to follow their next-frame reference anchors, and
    the distance is converted to a spring-force-equivalent error before Huber
    normalization. The physical force itself remains the Jacobian allocator's
    output; this reward only shapes the policy objective.
    """

    def __init__(self, env, weight, force_scale_N=8., max_cost=2.,
                 spring_stiffness_N_per_m=80.):
        super().__init__(env, weight)
        self.command = env.command_manager
        required = ("anchor", "slots", "active", "releasing", "_point_positions")
        if any(not hasattr(self.command, name) for name in required):
            raise ValueError("Jacobian8 contact spring error requires the online 8KP Jacobian command")
        if not all(math.isfinite(v) and v > 0.
                   for v in (force_scale_N, max_cost, spring_stiffness_N_per_m)):
            raise ValueError("Force scale, cost cap, and equivalent stiffness must be positive and finite")
        self.force_scale_N = float(force_scale_N)
        self.max_cost = float(max_cost)
        self.spring_stiffness_N_per_m = float(spring_stiffness_N_per_m)
        self.interval_slots = torch.zeros(self.num_envs, 3, dtype=torch.long, device=self.device)
        self.interval_active = torch.zeros(self.num_envs, 3, dtype=torch.bool, device=self.device)
        self.interval_targets = torch.zeros(self.num_envs, 3, 3, device=self.device)
        self.valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def step(self, substep):
        if substep != 0:
            return
        # Keep the exact selected set and anchors that governed this control
        # interval. Contact reselection only occurs after unloading.
        self.interval_slots.copy_(self.command.slots)
        active = self.command.active & ~self.command.releasing[:, None]
        if not self.command.guidance_enabled:
            active = torch.zeros_like(active)
        self.interval_active.copy_(active)
        gather = self.command.slots[..., None].expand(-1, -1, 3)
        self.interval_targets.copy_(torch.gather(self.command.anchor, 1, gather))
        self.valid.fill_(True)

    def reset(self, env_ids):
        self.valid[env_ids] = False
        self.interval_active[env_ids] = False

    def compute(self):
        if not self.valid.any():
            return self.command.force.new_zeros(self.num_envs, 1)
        positions = self.command._point_positions()
        gather = self.interval_slots[..., None].expand(-1, -1, 3)
        actual = torch.gather(positions, 1, gather)
        distance = (self.interval_targets - actual).norm(dim=-1)
        force_equivalent_error = distance * (self.spring_stiffness_N_per_m / self.force_scale_N)
        huber = torch.nn.functional.huber_loss(
            force_equivalent_error, torch.zeros_like(force_equivalent_error), reduction="none")
        huber = huber.clamp_max(self.max_cost)
        active = self.interval_active & self.valid[:, None]
        return -(huber * active).sum(-1, keepdim=True) / active.sum(-1, keepdim=True).clamp_min(1)
