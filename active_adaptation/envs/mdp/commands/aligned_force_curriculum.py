"""Replay fixed8 aligned force prompts through the real physics and actor input."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from active_adaptation.envs.mdp import observation
from active_adaptation.utils.body_guidance import aligned_force_target, aligned_online_force_target, slew_force
from active_adaptation.utils.fixed8_force_encoder import load_fixed8_force_encoder
from active_adaptation.utils.math import quat_apply, quat_apply_inverse
from active_adaptation.utils.symmetry import SymmetryTransform
from .dense_link_compliance import DenseLinkComplianceCommand
from .motion_tracking import MotionTrackingCommand
from .passive_whole_body import PassiveWholeBodyCommand


class AlignedForceCurriculumCommand(PassiveWholeBodyCommand):
    def __init__(self, env, *, force_cache, latent_curriculum_start=.15,
                 latent_curriculum_end=.80, history_offsets=(0, 1, 2, 4, 8, 16),
                 latent_curriculum_enabled=True,
                 force_encoder_path=None, force_scale=3.,
                 online_feedback_stiffness=0., online_feedback_damping=0., **kwargs):
        self.force_scale = float(force_scale)
        if not math.isfinite(self.force_scale) or self.force_scale <= 0.:
            raise ValueError("Aligned force scale must be finite and positive")
        self.online_feedback_stiffness = float(online_feedback_stiffness)
        self.online_feedback_damping = float(online_feedback_damping)
        if (not math.isfinite(self.online_feedback_stiffness)
                or not math.isfinite(self.online_feedback_damping)
                or self.online_feedback_stiffness < 0.
                or self.online_feedback_damping < 0.):
            raise ValueError("Online feedback gains must be finite and nonnegative")
        allowed = {"root_ang_vel_history", "projected_gravity_history", "joint_pos_history",
                   "prev_actions", "sonic_joint_velocity", "latent_reference", "boot_indicator_state"}
        enabled = {k for k, v in env.cfg.observation.policy.items()
                   if not k.startswith("_") and (v is None or v.get("enabled", True))}
        if enabled - allowed:
            raise ValueError(f"Unaudited actor observation keys: {enabled - allowed}")
        paths = list(kwargs["dataset"]["mem_paths"])
        super().__init__(env, **kwargs)
        self.latent_curriculum_start = float(latent_curriculum_start)
        self.latent_curriculum_end = float(latent_curriculum_end)
        if not 0. <= self.latent_curriculum_start < self.latent_curriculum_end <= 1.:
            raise ValueError("Invalid curriculum bounds")
        self.latent_curriculum_enabled = latent_curriculum_enabled
        self.latent_curriculum_alpha = 0. if self.latent_curriculum_enabled else 1.
        cache = Path(force_cache)
        metadata = json.loads((cache / "manifest.json").read_text())
        if metadata["version"] != "fixed8-aligned-observed-v1" or not set(paths).issubset(metadata["paths"]):
            raise ValueError(f"Aligned force cache {cache} paths {metadata['paths']} do not cover requested {paths}")
        if abs(float(env.step_dt) - .02) > 1e-6:
            raise ValueError("Aligned force cache requires 50 Hz control")
        if self.dataset.source_indices is None or self.dataset.clamp_joint_targets:
            raise ValueError("Aligned replay requires source indices and unclamped joint references")
        dataset_root = Path(os.environ.get("MEMPATH", "dataset"))
        cached = []
        start = 1  # A shared zero row also handles the end of each clip.
        self.cache_offsets = torch.full((len(paths), max(ds.num_motions for ds in self.dataset.datasets)),
                                        -1, dtype=torch.long, device=self.device)
        for slot, (path, ds) in enumerate(zip(paths, self.dataset.datasets)):
            cache_slot = metadata["paths"].index(path)
            digest = hashlib.sha256((dataset_root / path / "meta_motion.json").read_bytes()).hexdigest()
            if digest != metadata["source_sha256"][cache_slot]:
                raise ValueError(f"Source motion metadata changed for {path}")
            offsets = np.load(cache / f"offsets{cache_slot}.npy")
            forces = np.load(cache / f"forces{cache_slot}.npy")
            if len(offsets) != ds.num_motions or forces.shape[1:] != (8, 3):
                raise ValueError(f"Invalid timing or layout in force cache for {path}")
            absolute = np.where(offsets >= 0, offsets + start, -1)
            self.cache_offsets[slot, :len(absolute)] = torch.as_tensor(absolute, device=self.device)
            cached.append(torch.as_tensor(forces, device=self.device))
            start += len(forces)
        self.cached_force = torch.cat((cached[0].new_zeros(1, 8, 3), *cached))
        self.cached_start = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        points = metadata["points"]
        self.point_ids = torch.tensor([self.asset.body_names.index(p["body"]) for p in points],
                                      device=self.device)
        self.shared_force_bodies = len({p["body"] for p in points}) < len(points)
        self.motion_point_ids = torch.tensor([self.dataset.body_names.index(p["body"]) for p in points],
                                             device=self.device)
        self.local = torch.tensor([p["offset"] for p in points], device=self.device)
        self.force = torch.zeros(self.num_envs, 8, 3, device=self.device)
        self.desired = torch.zeros_like(self.force)
        self.record_contact_targets = False
        self.contact_targets = None
        self.history_offsets = tuple(history_offsets)
        self.history = torch.zeros(self.num_envs, max(self.history_offsets) + 1, 24, device=self.device)
        self.force_encoder = None
        if force_encoder_path is not None:
            checkpoint = torch.load(force_encoder_path, map_location="cpu", weights_only=True)
            if (tuple(checkpoint["history_offsets"]) != self.history_offsets
                    or checkpoint["points"] != points
                    or checkpoint["solver_sha256"] != metadata["solver_sha256"]):
                raise ValueError("Force encoder must match the applied force layout, solver and history")
            if not np.isclose(checkpoint.get("force_gain", 1.), metadata.get("force_gain", 1.)):
                raise ValueError("Force encoder must be fitted at the same amplitude gain as the cache")
            self.force_encoder = load_fixed8_force_encoder(checkpoint).to(self.device)

    def step_schedule(self, progress, iter=0):
        if self.latent_curriculum_enabled:
            x = (float(progress) - self.latent_curriculum_start) / (
                self.latent_curriculum_end - self.latent_curriculum_start)
            x = min(max(x, 0.), 1.)
            self.latent_curriculum_alpha = x * x * (3. - 2. * x)
        else:
            self.latent_curriculum_alpha = 1.
        self.env.extra["curriculum/latent_autonomous_fraction"] = self.latent_curriculum_alpha

    def _lookup(self):
        # Cache row t is what an observer would see after applying interval t-1.
        future = self.t.long() + 1
        valid = (self.cached_start > 0) & (future < self.lengths) & self.guidance_enabled
        row = torch.where(valid, self.cached_start + future, 0)
        cached = self.cached_force[row]
        if self.online_feedback_stiffness > 0. or self.online_feedback_damping > 0.:
            # Keep the cache's contact schedule/feedforward, while closing a
            # Cartesian spring-damper loop around the robot's measured points.
            # Only points selected by the aligned cache may carry feedback.
            nxt = self.dataset.get_slice(None, torch.minimum(self.t + 1, self.lengths - 1), 1)
            ref_pos = (nxt.body_pos_w[:, 0, self.motion_point_ids]
                       + quat_apply(nxt.body_quat_w[:, 0, self.motion_point_ids],
                                    self.local[None].expand(self.num_envs, -1, -1))
                       + self.env.scene.env_origins[:, None])
            ref_pos_now = (self._motion.body_pos_w[:, 0, self.motion_point_ids]
                           + quat_apply(self._motion.body_quat_w[:, 0, self.motion_point_ids],
                                        self.local[None].expand(self.num_envs, -1, -1))
                           + self.env.scene.env_origins[:, None])
            offset = quat_apply(self.asset.data.body_quat_w[:, self.point_ids],
                                self.local[None].expand(self.num_envs, -1, -1))
            actual_pos = self.asset.data.body_pos_w[:, self.point_ids] + offset
            actual_vel = (self.asset.data.body_link_lin_vel_w[:, self.point_ids]
                          + torch.cross(self.asset.data.body_ang_vel_w[:, self.point_ids], offset, dim=-1))
            ref_vel = (ref_pos - ref_pos_now) / self.env.step_dt
            if self.record_contact_targets:
                self.contact_targets = (ref_pos, cached.norm(dim=-1) > 1e-6)
            target = aligned_online_force_target(
                self.force, cached, self.force_scale, ref_pos, ref_vel, actual_pos, actual_vel,
                self.online_feedback_stiffness, self.online_feedback_damping)
        else:
            target = aligned_force_target(self.force, cached, self.force_scale)
        self.desired.copy_(target)

    def reset(self, ids):
        MotionTrackingCommand.reset(self, ids)
        self._motion = self.dataset.get_slice(None, self.t, steps=self.future_steps)
        self.update_reward_target()
        self.force[ids] = 0.
        self.force_apply_buffer[ids] = 0.
        self.torque_apply_buffer[ids] = 0.
        self.history[ids] = 0.
        ds, clip = self.dataset.source_indices[ids].unbind(1)
        starts = self.cache_offsets[ds, clip]
        if (starts < 0).any():
            raise RuntimeError("Reference sampled from a motion missing in the force cache")
        self.cached_start[ids] = starts
        self._lookup()

    def before_update(self):
        MotionTrackingCommand.before_update(self)
        self.update_reward_target()
        self._lookup()
        current = quat_apply_inverse(self.asset.data.root_quat_w[:, None].expand(-1, 8, -1),
                                     self.force).flatten(1)
        self.history[:, 1:] = self.history[:, :-1].clone()
        self.history[:, 0] = current
        self.log_step += 1
        if self.log_step % 16 == 0:
            norm = self.force.norm(dim=-1)
            self.env.extra.update({
                "aligned_force/mean_total_N": norm.sum(-1).mean().item(),
                "aligned_force/max_point_N": norm.max().item(),
                "aligned_force/active_contacts": (norm > .05).sum(-1).float().mean().item(),
            })

    def step(self, substep):
        self.force.copy_(slew_force(self.force, self.desired, self.env.physics_dt))
        self.force_apply_buffer.zero_()
        data = self.asset.data
        self.position_apply_buffer.copy_(data.body_pos_w)
        local = self.local.expand(self.num_envs, -1, -1)
        offset = quat_apply(data.body_quat_w[:, self.point_ids], local)
        if self.shared_force_bodies:
            # PhysX accepts one wrench per link. Preserve each point's lever arm
            # by summing forces and their moments about the link origin.
            self.torque_apply_buffer.zero_()
            self.force_apply_buffer.index_add_(1, self.point_ids, self.force)
            self.torque_apply_buffer.index_add_(1, self.point_ids, torch.cross(offset, self.force, dim=-1))
        else:
            self.force_apply_buffer[:, self.point_ids] = self.force
            self.position_apply_buffer[:, self.point_ids] += offset
        self.asset.has_external_wrench = False

    @observation
    def aligned_force_history(self):
        history = self.history[:, self.history_offsets].flatten(1)
        if self.force_encoder is None:
            return history
        with torch.no_grad():
            # The shipped encoder was fitted in the original cache's force units.
            return self.force_encoder(history / self.force_scale)

    def aligned_force_history_sym(self):
        width = 32 if self.force_encoder is not None else 24 * len(self.history_offsets)
        return SymmetryTransform(torch.arange(width), torch.ones(width))

    @observation
    def latent_reference(self):
        return self.env.action_manager.current_latent

    def latent_reference_sym(self):
        return SymmetryTransform(torch.arange(32), torch.ones(32))

    @observation
    def sonic_joint_velocity(self):
        return self.asset.data.joint_vel[:, self.env.action_manager.joint_ids]

    def sonic_joint_velocity_sym(self):
        return self.env.action_manager.joint_symmetry_transform


class AlignedForceEstimatorCommand(AlignedForceCurriculumCommand):
    """The fixed-contact teacher task with causal proprioception for adaptation."""

    dense_estimator_history = DenseLinkComplianceCommand.dense_estimator_history
    dense_estimator_history_sym = DenseLinkComplianceCommand.dense_estimator_history_sym

    def __init__(self, env, *, estimator_history=17, **kwargs):
        super().__init__(env, **kwargs)
        self.estimator_history_steps = int(estimator_history)
        if self.estimator_history_steps <= max(self.history_offsets):
            raise ValueError("Estimator observations must cover the entire force-label horizon")
        self.force_history = torch.zeros(
            self.num_envs, self.estimator_history_steps, 93, device=self.device)
        self.history_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.history_tick = -1

    def reset(self, ids):
        super().reset(ids)
        self.history_fresh[ids] = True
