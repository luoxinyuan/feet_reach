"""Match the three permitted contacts, timing and force envelope for both rules."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from active_adaptation.utils.body_guidance import consistent_force, limit_force, slew_force
from active_adaptation.utils.jacobian_guidance import allocate_jacobian_forces
from active_adaptation.utils.segmented_guidance import geometry_jacobians, rot
from scripts.compliance_eval.protocol import load_arrays
from scripts.force_mapping_eval.compare_offline_synthesis import (
    DT,
    MOVING_M,
    force_stats,
    paired_clip_intervals,
    point_key,
)
from scripts.force_mapping_eval.evaluate_v2 import GROUPS, fit, metrics


def reference_geometry(manifest, clip, step, split, delta_q, points=None):
    cache = json.loads((Path(manifest["force_cache"]) / "manifest.json").read_text())
    datasets = [load_arrays(Path(path))[1] for path in cache["dataset_paths"]]
    if points is None:
        points = manifest["layouts"]["spring3"]
        assert points == manifest["layouts"]["jacobian3"] and len(points) == 3
    records = manifest["records"]
    lengths = np.array([r["eval_frames"] for r in records])
    ends = np.cumsum(lengths)
    starts = ends - lengths
    np.testing.assert_array_equal(clip, np.repeat([r["eval_id"] for r in records], lengths))
    np.testing.assert_array_equal(split, np.repeat([r["split"] for r in records], lengths))
    np.testing.assert_array_equal(step, np.arange(len(step)) - np.repeat(starts, lengths))
    shape = (len(records), lengths.max())
    width = len(manifest["joint_names"]) + 6
    jac = np.zeros((*shape, len(points), 3, width), dtype=np.float32)
    target = np.zeros((*shape, width), dtype=np.float32)
    rotation = np.zeros((*shape, 3, 3), dtype=np.float32)
    delta = np.zeros((*shape, len(points), 3), dtype=np.float32)
    arms = np.zeros_like(delta)
    for i, (record, first, end, n) in enumerate(zip(records, starts, ends, lengths)):
        data = datasets[record["source_index"]]
        frames = slice(record["start"], record["start"] + n + 1)
        q, root, quat = (np.asarray(data[key][frames], dtype=np.float64)
                         for key in ("joint_pos", "root_pos_w", "root_quat_w"))
        dq = np.diff(q, axis=0).astype(np.float32)
        np.testing.assert_array_equal(dq, delta_q[first:end])
        p, j = geometry_jacobians(q, root, quat, manifest["joint_names"], points, cache["geometry"])
        r = rot(quat)
        yaw = np.arctan2(r[:, 1, 0], r[:, 0, 0])
        dyaw = np.diff(yaw)
        net_force = 60. * np.diff(root, axis=0)
        net_force *= 40. / np.maximum(np.linalg.norm(net_force, axis=-1, keepdims=True), 40.)
        jac[i, :n] = j[:-1]
        target[i, :n, :3] = net_force
        target[i, :n, 5] = np.clip(8. * np.arctan2(np.sin(dyaw), np.cos(dyaw)), -4., 4.)
        target[i, :n, 6:] = 80. * np.diff(q, axis=0)
        rotation[i, :n] = r[:-1]
        delta[i, :n] = np.diff(p, axis=0)
        arms[i, :n] = p[:-1] - root[:-1, None]
    mask = np.arange(shape[1])[None, :] < lengths[:, None]
    return jac, target, rotation, delta, arms, mask


def replay(delta, jac, target, arms, rule, gain=1.):
    """Both methods start at zero and apply every requested contact for the entire clip."""
    previous = torch.zeros_like(delta[:, 0])
    active = torch.ones(previous.shape[:2], dtype=torch.bool, device=previous.device)
    weights = previous.new_full((target.shape[-1],), 1. / .3)
    weights[:3] = 2.
    weights[3:6] = 2. / .3
    rows = []
    # Force observed at frame t is the applied force from the preceding interval.
    for t in range(delta.shape[1]):
        rows.append(previous)
        if rule == "spring3":
            requested = 80. * delta[:, t]
        else:
            goal = target[:, t]
            requested = allocate_jacobian_forces(jac[:, t], goal, weights, active, previous)
            requested = consistent_force(requested, arms[:, t], goal[:, :3], goal[:, 5], active)
        desired = limit_force(gain * requested)
        for _ in range(4):
            previous = slew_force(previous, desired, DT / 4.)
    return torch.stack(rows, dim=1).cpu().numpy()


def total_mean(force):
    return float(np.linalg.norm(force, axis=-1).sum(axis=-1).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.input / "manifest.json").read_text())
    with np.load(args.input / "data.npz") as data:
        state, split, clip, step = (data[k] for k in ("state", "split", "clip", "step"))
        delta_q = data["delta_q"]
        target = np.c_[delta_q, data["delta_root_1"], data["delta_root_5"]]
        spring_original, jac_sampled = data["spring3"], data["jacobian3"]
    jac, goal, rotation, delta, arms, mask = reference_geometry(manifest, clip, step, split, delta_q)
    inputs = [torch.as_tensor(x, device="cuda") for x in (delta, jac, goal, arms)]
    spring = replay(*inputs, "spring3")
    jac_fixed = replay(*inputs, "jacobian3")
    train, val, test = split == 0, split == 1, split == 2
    spring_mean, jac_mean = (total_mean(x[mask][val]) for x in (spring, jac_fixed))
    # Replay the higher-amplitude law at each trial gain so its previous
    # physical force and all limiting operations remain consistent.
    larger = "jacobian3" if jac_mean >= spring_mean else "spring3"
    desired_mean = min(spring_mean, jac_mean)
    low, high = 0., 1.
    for _ in range(12):
        gain = (low + high) / 2.
        matched = replay(*inputs, larger, gain)
        if total_mean(matched[mask][val]) < desired_mean:
            low = gain
        else:
            high = gain
    assert abs(total_mean(matched[mask][val]) - desired_mean) < .005

    site_keys = [(body, tuple(offset)) for body, offset in manifest["canonical_points"]]
    indices = [site_keys.index(point_key(p)) for p in manifest["layouts"]["spring3"]]
    rotations = rotation[mask]
    values = {"spring3": spring, "jacobian3_fixed": jac_fixed, f"{larger}_gain_matched": matched}
    # Preserve the v2 input shape, including zero-filled unused force channels.
    features = {"jacobian3_sampled": jac_sampled}
    for name, world in values.items():
        force = world[mask]
        assert np.isfinite(force).all() and np.count_nonzero(force[step == 0]) == 0
        assert np.linalg.norm(force, axis=-1).max() <= 30.0001
        assert np.linalg.norm(force, axis=-1).sum(axis=-1).max() <= 60.0001
        features[name] = np.zeros_like(spring_original)
        features[name][:, indices] = force @ rotations
    np.testing.assert_allclose(features["spring3"], spring_original, atol=1e-5, rtol=1e-5)

    adjacent = (np.diff(clip[test]) == 0) & (np.diff(step[test]) == 1)
    previous_delta = np.roll(delta[mask], 1, axis=0)
    previous_delta[step == 0] = 0.
    stationary = np.linalg.norm(delta[mask], axis=-1).max(axis=-1) < MOVING_M
    stats = {}
    for name, f in features.items():
        f = f[:, indices]
        stats[name] = force_stats(f[test], rotations[test], previous_delta[test], adjacent, stationary[test])
        stats[name]["validation_mean_N"] = total_mean(f[val])
        assert stats[name]["slew_max"] <= 150.001
        assert stats[name]["max_active"] <= 3
    report = dict(
        source=str(args.input), points=manifest["layouts"]["spring3"],
        protocol="Three fixed contacts throughout each clip, zero force at clip start, limits "
                 "30 N per point, 60 N total and 150 N/s, previous applied force in base axes.",
        splits={str(i): dict(clips=len(np.unique(clip[split == i])), frames=int((split == i).sum()))
                for i in range(3)},
        calibration=dict(method=larger, gain=gain, validation_target_mean_N=desired_mean),
        forces=stats, scores={},
    )
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    state = (state - state[train].mean(axis=0)) / np.maximum(state[train].std(axis=0), .01)
    predictions = {}
    for name, f in features.items():
        flat = f.reshape(len(f), -1)
        normalized = (flat - flat[train].mean(axis=0)) / np.maximum(flat[train].std(axis=0), .1)
        x = np.c_[state, normalized].astype(np.float32)
        predictions[name] = []
        scores = {}
        for seed in args.seeds:
            p, _, epoch = fit(x, target, split, seed, args.output / f"{name}_{seed}.pt")
            predictions[name].append(p)
            groups = {k: metrics(target[test, sl], p[:, sl])["nrmse"] for k, sl in GROUPS.items()}
            scores[str(seed)] = dict(epoch=epoch, groups=groups)
            print(name, seed, f"NRMSE {np.mean(list(groups.values())):.4f}", flush=True)
        groups = {k: float(np.mean([r["groups"][k] for r in scores.values()])) for k in GROUPS}
        report["scores"][name] = dict(mean=float(np.mean(list(groups.values()))), groups=groups, seeds=scores)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    report["spring3_minus_baseline_ci95"] = paired_clip_intervals(
        predictions, target[test], clip[test], reference="spring3",
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "predictions.npz", clip=clip[test], target=target[test], **predictions)


if __name__ == "__main__":
    main()
