"""Export the evaluated summed-Jacobian allocator to the existing 8KP replay format."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from active_adaptation.utils.segmented_guidance import rot
from active_adaptation.utils.surface_fk import SurfaceFK, multiply, quat_apply
from scripts.compliance_eval.protocol import load_arrays
from scripts.force_mapping_eval.compare_contact_matched import contact_schedule
from scripts.force_mapping_eval.compare_fixed_3kp import reference_geometry
from scripts.force_mapping_eval.compare_shared_3kp_8kp import rank_contacts, synthesize
from scripts.force_mapping_eval.evaluate_directional_jacobian8 import apply_requested
from scripts.force_mapping_eval.evaluate_jacobian_motion_objective import mlp
from scripts.surface_contact_study.cache_aligned_prompts import contact_count_windows, init


class JacobianMotionPlanner:
    def __init__(self, weights, norm, geometry, points, names, gain, count_schedule=None):
        self.gain = gain
        self.count_schedule = count_schedule
        self.fk = SurfaceFK(geometry, names, "cuda")
        self.points = [self.fk.bodies.index(p["body"]) for p in points]
        count = len(points)
        self.offset = self.tensor([p["offset"] for p in points])
        edges = {e["child"]: e for e in geometry["edges"]}
        by_joint = {e["name"]: e for e in edges.values() if e["axis"]}
        joints = [by_joint[name] for name in names]
        self.parents = [self.fk.bodies.index(e["parent"]) for e in joints]
        self.pivot_offset = self.tensor([e["p0"] for e in joints])
        self.axis_frame = self.tensor([e["r0"] for e in joints])
        self.axis = self.tensor([[e["axis"] == axis for axis in "XYZ"] for e in joints])
        ancestry = np.zeros((len(points), len(names)), np.float32)
        for i, point in enumerate(points):
            body = point["body"]
            while body in edges:
                e = edges[body]
                if e["axis"]:
                    ancestry[i, names.index(e["name"])] = 1.
                body = e["parent"]
        self.ancestry = self.tensor(ancestry)
        self.generator = mlp(33 + 41 + 4 * count, count).cuda()
        self.reader = mlp(33 + 35, 41).cuda()
        self.generator.load_state_dict(weights["generator"])
        self.reader.load_state_dict(weights["reader"])
        for model in (self.generator, self.reader):
            model.eval().requires_grad_(False)
        self.center, self.scale = norm
        self.target_scale = np.asarray(weights["target_scale"], np.float32)
        self.effort_scale = self.tensor(weights["generalized_force_scale"])
        self.motion_weight = self.tensor([29**-.5] * 29 + [3**-.5] * 12)

    @staticmethod
    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device="cuda")

    def projected_effort(self, p, r, root, indices, direction, observed_rotation):
        """Return columns J_i^T u_i without materializing a full point Jacobian."""
        count = len(p)
        points = p[:, self.points] + quat_apply(
            r[:, self.points], self.offset[None].expand(count, -1, -1))
        arms = (points - root[:, None])[indices]
        parent_p, parent_q = p[:, self.parents], r[:, self.parents]
        pivot = (parent_p + quat_apply(parent_q, self.pivot_offset[None].expand(count, -1, -1))
                 - root[:, None])[indices]
        axis = quat_apply(multiply(parent_q, self.axis_frame[None].expand(count, -1, -1)),
                          self.axis[None].expand(count, -1, -1))[indices]
        moment = torch.cross(arms, direction, dim=-1)
        torque = ((moment @ axis.transpose(1, 2))
                  - (direction @ torch.cross(axis, pivot, dim=-1).transpose(1, 2))) * self.ancestry
        return torch.cat((direction @ observed_rotation, moment @ observed_rotation, torque), -1)

    def select_contacts(self, target, starts, lengths, norm, basis, pose, motion):
        blocks = contact_count_windows(target, starts, lengths, self.count_schedule)
        model = (self.reader, pose, motion)
        with torch.enable_grad():
            choices, _ = rank_contacts(
                blocks, None, norm, basis.transpose(1, 2), model, self.motion_weight, jacobian=True,
            )
        owners = np.searchsorted(starts, blocks[:, 0], side="right") - 1
        windows = np.column_stack((owners, blocks[:, :2] - starts[owners, None], blocks[:, 2]))
        mask = np.arange(lengths.max())[None, :] < lengths[:, None]
        support = contact_schedule(windows, choices["8kp"], mask, len(self.points))
        return support[mask], np.bincount(blocks[:, 2], minlength=4)[1:]

    def __call__(self, q, position, quaternion, lengths, old_force=None, support_builder=None):
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        end = np.repeat(starts + lengths - 1, lengths)
        indices = np.arange(len(q))
        previous = np.maximum(indices - 1, np.repeat(starts, lengths))
        rotation = rot(quaternion).astype(np.float32)
        state = np.c_[q, -rotation[:, 2], position[:, 2]]
        target = [q[np.minimum(indices + 1, end)] - q]
        for h in (1, 5):
            following = np.minimum(indices + h, end)
            target.extend((((position[following] - position)[:, None] @ rotation)[:, 0],
                           Rotation.from_matrix(rotation.transpose(0, 2, 1) @ rotation[following]).as_rotvec()))
        target = np.concatenate(target, axis=1).astype(np.float32)
        motion = self.tensor(target / self.target_scale)
        pose = self.tensor((state - self.center) / self.scale)
        rq = torch.nn.functional.normalize(self.tensor(quaternion), dim=-1)
        root = self.tensor(position)
        with torch.no_grad():
            p, r = self.fk(self.tensor(q), root, rq)
            points = p[:, self.points] + quat_apply(
                r[:, self.points], self.offset[None].expand(len(q), -1, -1))
            delta = points[np.minimum(previous + 2, end)] - points[previous]
            delta[starts] = 0.
            norm = delta.norm(dim=-1)
            direction = delta / norm.clamp_min(1e-8)[..., None]
            direction = direction.masked_fill((norm <= 1e-8)[..., None], 0.)
            basis = self.projected_effort(p, r, root, previous, direction,
                                          self.tensor(rotation)) / self.effort_scale
            window_counts = None
            if support_builder is not None:
                eligible, window_counts = support_builder(state, target, p, r, rotation, starts, lengths)
            elif old_force is None:
                eligible, window_counts = self.select_contacts(target, starts, lengths, norm, basis, pose, motion)
            else:
                eligible = np.linalg.norm(old_force, axis=-1) > 1e-6
            length = norm * self.tensor(eligible)
            spring = 80. * length
            cap = (240. * length).clamp_max(5.)
            source = torch.cat((pose[previous], motion.clamp(-8., 8.),
                                (direction * spring[..., None]).flatten(1).clamp(-6., 6.),
                                (cap > 0).float()), dim=1)
            logit = torch.logit((spring / cap.clamp_min(1e-7)).clamp(.01, .99))
            initial = (self.generator(source) + logit).sigmoid() * cap
        result = torch.empty_like(initial)
        for i in range(0, len(q), 4096):
            rows = slice(i, i + 4096)
            start = initial[rows]
            amplitude = torch.nn.Parameter(start.clone())
            optim = torch.optim.Adam([amplitude], lr=.035)
            b = basis[rows]
            for _ in range(64):
                effort = (amplitude[:, None] @ b)[:, 0]
                prediction = self.reader(torch.cat((pose[rows], effort), dim=1))
                error = ((prediction - motion[rows]) * self.motion_weight).square().sum(-1).mean()
                loss = error + .025 * (amplitude - start).square().mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
                with torch.no_grad():
                    amplitude.copy_(torch.minimum(amplitude.clamp_min(0.), cap[rows]))
            result[rows] = amplitude.detach()
        force = (self.gain * result[..., None] * direction).cpu().numpy()
        assert np.isfinite(force).all() and not force[starts].any()
        active = np.linalg.norm(force, axis=-1) > 1e-6
        assert active.sum(axis=1).max() <= 3 and not (active & ~eligible).any()
        return force, window_counts


def worker(args, info):
    torch.set_num_threads(2)
    phase_started = time.monotonic()
    geometry = json.loads((args.output / "geometry.json").read_text())
    weights = torch.load(info["solver"], map_location="cpu", weights_only=True)
    with np.load(info["state_reference"]) as data:
        state = data["state"][data["split"] == 0]
        norm = (state.mean(0), np.maximum(.01, state.std(0)))
    count_schedule = info.get("contact_count_schedule")
    planner = JacobianMotionPlanner(weights, norm, geometry, info["points"],
                                    info["joint_names"], info["force_gain"], count_schedule)
    completed = 0
    source = Path(info["support_cache"]) if "support_cache" in info else None
    counts = np.zeros(4, dtype=np.int64)
    requested_counts = np.zeros(3, dtype=np.int64)
    total_force = 0.
    for slot, path in enumerate(info["paths"]):
        meta, data = load_arrays(args.dataset / path)
        order = [meta["joint_names"].index(name) for name in info["joint_names"]]
        offsets = np.load(args.output / f"offsets{slot}.npy")
        if source is not None:
            old_offsets = np.load(source / f"offsets{slot}.npy")
            old = np.load(source / f"forces{slot}.npy", mmap_mode="r")
        store = np.lib.format.open_memmap(args.output / f"forces{slot}.npy", mode="r+")
        ids = np.flatnonzero(offsets >= 0)[args.worker::info["workers"]]
        length = np.minimum(1000, np.asarray(meta["ends"]) - meta["starts"])
        borders = np.unique(np.searchsorted(np.cumsum(length[ids]),
                                            np.arange(args.batch_frames, length[ids].sum(), args.batch_frames)))
        for group in np.split(ids, borders):
            if not len(group):
                continue
            slices = [slice(meta["starts"][i], meta["starts"][i] + length[i]) for i in group]
            q, p, r = (np.concatenate([data[k][s] for s in slices]).astype(np.float32)
                       for k in ("joint_pos", "root_pos_w", "root_quat_w"))
            old_force = (np.concatenate([old[old_offsets[i]:old_offsets[i] + length[i]] for i in group])
                         if source is not None else None)
            result, window_counts = planner(q[:, order], p, r, length[group], old_force)
            if window_counts is not None:
                requested_counts += window_counts
            force_norm = np.linalg.norm(result, axis=-1)
            counts += np.bincount((force_norm > .05).sum(-1), minlength=4)
            total_force += float(force_norm.sum(dtype=np.float64))
            start = 0
            for i in group:
                size = length[i]
                store[offsets[i]:offsets[i] + size] = result[start:start + size]
                start += size
            completed += start
            store.flush()
            print(f"rank {args.worker} {path}: {completed:,} frames in {time.monotonic()-phase_started:.1f}s",
                  flush=True)
    (args.output / f"worker{args.worker}.json").write_text(json.dumps(dict(
        frames=int(completed), counts_0_to_3=counts.tolist(), cache_force_sum_N=total_force,
        scheduled_window_counts_1_to_3=requested_counts.tolist(),
    )))


def calibrate_layout(args, selected, points):
    """Match the original validation force budget using the updated lever arms."""
    reference = Path(selected["reference"])
    source = Path(json.loads((reference / "report.json").read_text())["source"])
    manifest = json.loads((source / "manifest.json").read_text())
    records = manifest["records"]
    val_records = [i for i, record in enumerate(records) if record["split"] == 1]
    with np.load(source / "data.npz") as data:
        train, val = data["split"] == 0, data["split"] == 1
        state_train, state_val = data["state"][train], data["state"][val]
        clip, step, split, dq = (data[key][val] for key in ("clip", "step", "split", "delta_q"))
        target = np.c_[dq, data["delta_root_1"][val], data["delta_root_5"][val]]
    manifest["records"] = [records[i] for i in val_records]
    with np.load(reference / "schedule_and_forces.npz") as data:
        windows = data["windows"]
    windows = windows[np.isin(windows[:, 0], val_records)].copy()
    windows[:, 0] = np.searchsorted(val_records, windows[:, 0])
    jac, _, rotation, displacement, _, mask = reference_geometry(manifest, clip, step, split, dq, points)
    lengths = mask.sum(axis=1)
    starts = np.cumsum(lengths) - lengths
    blocks = np.c_[windows[:, 1:3] + starts[windows[:, 0], None], windows[:, 3]]
    before = np.maximum(np.arange(len(step)) - 1, np.repeat(starts, lengths))
    delta = displacement[mask]
    delta = delta[before] + delta
    delta[starts] = 0.
    length = np.linalg.norm(delta, axis=-1)
    direction = delta / np.maximum(length[..., None], 1e-8)
    projected = np.einsum("npcd,npc->ndp", jac[mask][before], direction)
    base = rotation[mask].swapaxes(1, 2)
    projected[:, :3] = base @ projected[:, :3]
    projected[:, 3:6] = base @ projected[:, 3:6]

    weights = torch.load(args.solver, map_location="cpu", weights_only=True)
    tensor = JacobianMotionPlanner.tensor
    basis = tensor(projected / np.asarray(weights["generalized_force_scale"])[None, :, None])
    pose = tensor((state_val - state_train.mean(0)) / np.maximum(.01, state_train.std(0)))
    motion = tensor(target / np.asarray(weights["target_scale"]))
    motion_weight = tensor([29**-.5] * 29 + [3**-.5] * 12)
    reader, generator = mlp(68, 41).cuda(), mlp(106, 8).cuda()
    for model, name in ((reader, "reader"), (generator, "generator")):
        model.load_state_dict(weights[name])
        model.eval().requires_grad_(False)
    length, direction = tensor(length), tensor(direction)
    chosen, _ = rank_contacts(blocks, None, length, basis, (reader, pose, motion),
                              motion_weight, jacobian=True)
    support = contact_schedule(windows, chosen["8kp"], mask, len(points))
    requested = np.zeros((*mask.shape, len(points), 3), dtype=np.float32)
    requested[mask] = synthesize(support[mask], length, direction, basis, pose, motion,
                                 torch.as_tensor(before, device="cuda"), motion_weight, generator, reader)

    def mean_force(gain):
        applied = apply_requested(gain * requested[:, 1:], rotation, mask)
        return float(np.linalg.norm(applied, axis=-1).sum(axis=-1).mean())

    target_force = selected["validation_force_target_N"]
    lo, hi = 0., 1.
    while mean_force(hi) < target_force:
        hi *= 2.
        if hi > 16.:
            raise RuntimeError("Could not match the original validation mean force on the new layout")
    for _ in range(13):
        gain = (lo + hi) / 2.
        measured = mean_force(gain)
        if measured < target_force:
            lo = gain
        else:
            hi = gain
    if abs(measured - target_force) >= .005:
        raise RuntimeError(f"Validation force {measured:.4f} N missed target {target_force:.4f} N")
    print(f"Validation force: {measured:.4f} N across {len(step):,} frames; gain {gain:.6f}", flush=True)
    return gain, dict(validation_force_mean_N=measured, validation_force_frames=len(step))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--study", type=Path)
    parser.add_argument("--layout-points", type=Path,
                        help="JSON file containing a replacement ordered eight-point layout")
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--result", type=Path)
    contacts = parser.add_mutually_exclusive_group()
    contacts.add_argument("--support-cache", type=Path)
    contacts.add_argument("--motion-based-result", type=Path,
                          help="Shared-selector report supplying the count schedule and force calibration")
    parser.add_argument("--state-reference", type=Path)
    parser.add_argument("--online-feedforward-scale", type=float, default=3.)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-frames", type=int, default=32768)
    parser.add_argument("--max-clips", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init", action="store_true")
    mode.add_argument("--worker", type=int)
    mode.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    build = args.output / "build.json"
    if args.init:
        if not all((args.study, args.solver, args.result, args.state_reference,
                    args.support_cache or args.motion_based_result)):
            parser.error("--init requires the study, synthesis checkpoint, evaluations, and contact source.")
        if args.online_feedforward_scale <= 0.:
            parser.error("The online feedforward gain must be positive.")
        if args.layout_points and not args.motion_based_result:
            parser.error("--layout-points requires motion-based contact selection.")
        report = json.loads(args.result.read_text())
        if not (report["direction_steps"] == 2 and not report["contact_torques"]
                and report["selected_variant"] == "learned_refined"):
            parser.error("The reported allocator must be the two-step summed-Jacobian refined variant.")
        args.paths = None
        selection_info = {}
        gain = report["amplitude_calibration"]["gain"]
        if args.motion_based_result:
            selected = json.loads(args.motion_based_result.read_text())
            if Path(selected["scorer_checkpoints"]["summed_jacobian"]).resolve() != args.solver.resolve():
                parser.error("The contact ranking and amplitude synthesis must use the same checkpoint.")
            result = selected["results"]["8kp_summed_jacobian"]
            gain = result["scale"]
            count_path = Path(selected["scorer_checkpoints"]["aligned_point"])
            count_solver = torch.load(count_path, map_location="cpu", weights_only=True)
            if count_solver["block"] != 40 or len(count_solver["thresholds"]) != 2:
                parser.error("The motion-based selector requires 40-frame windows and 1–3 contacts.")
            selection_info = dict(
                contact_selection="exhaustive 8KP motion reconstruction at 10 probes per window",
                selection_evaluation=str(args.motion_based_result.resolve()),
                contact_count_schedule={k: np.asarray(count_solver[k]).tolist()
                                        for k in ("block", "thresholds", "activity_scale")},
                contact_count_model=str(count_path.resolve()),
                contact_count_model_sha256=hashlib.sha256(count_path.read_bytes()).hexdigest(),
                validation_force_target_N=selected["validation_force_target_N"],
            )
        if args.layout_points:
            points = json.loads(args.layout_points.read_text())
            bodies = [p["body"] for p in points]
            if len(points) != 8 or any(
                np.shape(p["offset"]) != (3,) or not np.isfinite(p["offset"]).all() for p in points
            ):
                parser.error("Expected eight points with finite three-dimensional offsets.")
            if len({(p["body"], tuple(p["offset"])) for p in points}) != len(points):
                parser.error("Each force point must have a distinct link and offset pair.")
            for path in ("passive_whole_body_full/train", "crouch_lowlevel/train"):
                metadata = json.loads((args.dataset / path / "meta_motion.json").read_text())
                missing = set(bodies) - set(metadata["body_names"])
                if missing:
                    parser.error(f"{path} does not contain layout bodies: {sorted(missing)}")
            gain, calibration = calibrate_layout(args, selected, points)
            selection_info.update(calibration, layout_points=str(args.layout_points.resolve()),
                                  layout_points_sha256=hashlib.sha256(args.layout_points.read_bytes()).hexdigest())
        args.force_gain = gain / args.online_feedforward_scale
        init(args)
        info = json.loads(build.read_text())
        if args.layout_points:
            info["points"] = points
        if args.support_cache:
            support = args.support_cache / "manifest.json"
            old = json.loads(support.read_text())
            for key in ("paths", "source_sha256", "points", "joint_names"):
                if info[key] != old[key]:
                    raise ValueError(f"Support cache mismatch for {key}")
            selection_info = dict(support_cache=str(args.support_cache.resolve()),
                                  support_cache_manifest_sha256=hashlib.sha256(support.read_bytes()).hexdigest())
        info.update(
            synthesis="summed Jacobian motion reconstruction, two-step direction, refined",
            evaluation=str(args.result.resolve()),
            state_reference=str(args.state_reference.resolve()),
            online_feedforward_scale=args.online_feedforward_scale,
            **selection_info,
        )
        build.write_text(json.dumps(info, indent=2) + "\n")
    elif args.finalize:
        info = json.loads(build.read_text())
        pieces = [json.loads((args.output / f"worker{i}.json").read_text()) for i in range(info["workers"])]
        expected = sum(len(np.load(args.output / f"forces{i}.npy", mmap_mode="r"))
                       for i in range(len(info["paths"])))
        total = sum(p["frames"] for p in pieces)
        if total != expected:
            raise RuntimeError(f"Cache contains {total:,} of {expected:,} frames.")
        summary = dict(frames=total, cache_counts_0_to_3=np.sum([p["counts_0_to_3"] for p in pieces], axis=0).tolist(),
                       cache_mean_force_N=sum(p["cache_force_sum_N"] for p in pieces) / total)
        if "contact_count_schedule" in info:
            scheduled = np.sum([p["scheduled_window_counts_1_to_3"] for p in pieces], axis=0)
            expected_windows = 0
            block = info["contact_count_schedule"]["block"]
            for slot, path in enumerate(info["paths"]):
                offsets = np.load(args.output / f"offsets{slot}.npy")
                meta = json.loads((args.dataset / path / "meta_motion.json").read_text())
                length = np.minimum(1000, np.asarray(meta["ends"]) - meta["starts"])
                expected_windows += int(((length[offsets >= 0] + block - 1) // block).sum())
            if int(scheduled.sum()) != expected_windows:
                raise RuntimeError("Motion-based cache is missing scheduled contact windows.")
            summary["scheduled_window_counts_1_to_3"] = scheduled.tolist()
        temporary = args.output / "manifest.json.tmp"
        temporary.write_text(json.dumps(dict(info, **summary), indent=2) + "\n")
        temporary.replace(args.output / "manifest.json")
        print("Ready", summary, flush=True)
    else:
        worker(args, json.loads(build.read_text()))


if __name__ == "__main__":
    main()
