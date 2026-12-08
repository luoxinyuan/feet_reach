"""Compare force synthesis rules on the same nominal reference transitions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from active_adaptation.utils.body_guidance import aligned_online_force_target, limit_force, slew_force
from active_adaptation.utils.segmented_guidance import geometry_jacobians
from scripts.compliance_eval.protocol import load_arrays
from scripts.force_mapping_eval.evaluate_v2 import GROUPS, METHODS, fit, metrics


DT = .02
ACTIVE_N = .05
MOVING_M = .001


def point_key(point):
    return point["body"], tuple(point["offset"])


def replay_springs(positions, rotations, cached, aligned_gain=1.):
    """Return base-frame forces observed after the preceding control interval."""
    positions = torch.from_numpy(positions)
    world_cache = torch.from_numpy(cached @ rotations.swapaxes(-1, -2))
    spring = torch.zeros_like(positions[:, 0])
    aligned = torch.zeros_like(spring)
    spring_rows, aligned_rows = [spring], [aligned]
    for t in range(positions.shape[1] - 1):
        current, following = positions[:, t], positions[:, t + 1]
        delta = following - current
        nominal_velocity = (current - positions[:, t - 1]) / DT if t else delta / DT
        spring_target = limit_force(80. * delta)
        aligned_target = aligned_online_force_target(
            aligned, world_cache[:, t + 1], 3. * aligned_gain, following, delta / DT,
            current, nominal_velocity, 80. * aligned_gain, 4. * aligned_gain,
        )
        for _ in range(4):
            spring = slew_force(spring, spring_target, DT / 4.)
            aligned = slew_force(aligned, aligned_target, DT / 4.)
        spring_rows.append(spring)
        aligned_rows.append(aligned)
    return (
        torch.stack(spring_rows, dim=1).numpy() @ rotations,
        torch.stack(aligned_rows, dim=1).numpy() @ rotations,
    )


def force_stats(force, rotations, displacements, adjacent, stationary):
    norms = np.linalg.norm(force, axis=-1)
    active = norms > ACTIVE_N
    count = active.sum(axis=1)
    total = norms.sum(axis=1)
    world = force @ rotations.swapaxes(-1, -2)
    slew = np.linalg.norm(np.diff(world, axis=0)[adjacent], axis=-1).max(axis=1) / DT
    usable = active & (np.linalg.norm(displacements, axis=-1) >= MOVING_M)
    aligned = (world * displacements).sum(axis=-1) > 0.
    site_counts = active.sum(axis=0)
    shares = site_counts[site_counts > 0] / site_counts.sum()
    return dict(
        count_pct=(100. * np.bincount(np.minimum(count, 4), minlength=5) / len(count)).tolist(),
        total_median=float(np.median(total)),
        total_mean=float(total.mean()),
        total_p95=float(np.quantile(total, .95)),
        total_max=float(total.max()),
        point_max=float(norms.max()),
        max_active=int(count.max()),
        slew_p95=float(np.quantile(slew, .95)),
        slew_max=float(slew.max()),
        direction_pct=100. * float(aligned[usable].mean()),
        direction_samples=int(usable.sum()),
        site_counts=site_counts.tolist(),
        sites_used=int(np.count_nonzero(site_counts)),
        effective_sites=float(np.exp(-(shares * np.log(shares)).sum())),
        stationary_total_median=float(np.median(total[stationary])) if stationary.any() else None,
        stationary_total_p95=float(np.quantile(total[stationary], .95)) if stationary.any() else None,
    )


def paired_clip_intervals(predictions, target, clip, reference="aligned8"):
    """Bootstrap clips using the same sampled clips for every synthesis rule."""
    _, index = np.unique(clip, return_inverse=True)
    n_clips = int(index.max()) + 1
    draws = np.random.default_rng(20261126).integers(0, n_clips, size=(2000, n_clips))
    weights = np.asarray([np.bincount(row, minlength=n_clips) for row in draws])
    group_energy = np.stack([
        np.bincount(index, weights=np.square(target[:, sl]).sum(axis=-1))
        for sl in GROUPS.values()
    ], axis=1)
    denom = np.maximum(weights @ group_energy, 1e-15)
    scores = {}
    for name, pred in predictions.items():
        error = np.square(np.asarray(pred) - target)
        group_error = np.stack([
            np.stack([np.bincount(index, weights=seed[:, sl].sum(axis=-1)) for seed in error])
            for sl in GROUPS.values()
        ], axis=-1)
        scores[name] = np.sqrt((weights @ group_error) / denom).mean(axis=(0, 2))
    return {name: np.quantile(scores[reference] - score, [.025, .975]).tolist()
            for name, score in scores.items() if name != reference}


def prepare(args):
    with np.load(args.input / "data.npz") as data:
        state, split, clip, step = (data[key] for key in ("state", "split", "clip", "step"))
        target = np.c_[data["delta_q"], data["delta_root_1"], data["delta_root_5"]]
        baseline = {name: data[name] for name in METHODS}
    with np.load(args.aligned) as data:
        cached = data["force"]
    manifest = json.loads((args.input / "manifest.json").read_text())
    records = manifest["records"]
    cache_manifest = json.loads((Path(manifest["force_cache"]) / "manifest.json").read_text())
    new_points = json.loads((args.geometry / "points.json").read_text())

    sites = [dict(body=body, offset=offset) for body, offset in manifest["canonical_points"]]
    site_keys = list(map(point_key, sites))
    common_width = len(sites)
    for point in new_points:
        if point_key(point) not in site_keys:
            sites.append(point)
            site_keys.append(point_key(point))
    spring_indices = [site_keys.index(point_key(p)) for p in new_points]
    lengths = np.asarray([r["eval_frames"] for r in records])
    ends = np.cumsum(lengths)
    starts = ends - lengths
    np.testing.assert_array_equal(clip, np.repeat([r["eval_id"] for r in records], lengths))
    np.testing.assert_array_equal(step, np.arange(len(step)) - np.repeat(starts, lengths))
    assert cached.shape == (len(clip), len(new_points), 3)

    max_length = lengths.max()
    positions = np.zeros((len(records), max_length, len(new_points), 3), dtype=np.float32)
    rotations = np.zeros((len(records), max_length, 3, 3), dtype=np.float32)
    prompts = np.zeros_like(positions)
    with np.load(args.geometry / "geometry.npz") as data:
        for row, (rec, start, end, length) in enumerate(zip(records, starts, ends, lengths)):
            clip_id = rec["eval_id"]
            positions[row, :length] = data[f"p{clip_id}"][:length]
            rotations[row, :length] = data[f"r{clip_id}"][:length]
            prompts[row, :length] = cached[start:end]
    dense, aligned = replay_springs(positions, rotations, prompts)
    mask = np.arange(max_length)[None, :] < lengths[:, None]
    force = {
        name: np.pad(values, ((0, 0), (0, len(sites) - common_width), (0, 0)))
        for name, values in baseline.items()
    }
    for name, values in (("spring8", dense), ("aligned8", aligned)):
        force[name] = np.zeros((len(state), len(sites), 3), dtype=np.float32)
        force[name][:, spring_indices] = values[mask]
    spring3_indices = [site_keys.index(point_key(p)) for p in manifest["layouts"]["spring3"]]
    assert set(spring3_indices) <= set(spring_indices)
    assert (np.linalg.norm(aligned[mask], axis=-1) > 1e-6).sum(axis=1).max() <= 3
    assert all(np.isfinite(values).all() for values in force.values())

    datasets = [load_arrays(Path(path))[1] for path in cache_manifest["dataset_paths"]]
    displacements, stationary = [], []
    for rec in records:
        if rec["split"] != 2:
            continue
        start, length = rec["start"], rec["eval_frames"]
        data = datasets[rec["source_index"]]
        q, p, r = (np.asarray(data[key][start:start + length + 1], dtype=np.float64)
                   for key in ("joint_pos", "root_pos_w", "root_quat_w"))
        points, _ = geometry_jacobians(q, p, r, manifest["joint_names"], sites,
                                      cache_manifest["geometry"])
        delta = np.diff(points, axis=0)
        displacements.append(np.concatenate((np.zeros_like(delta[:1]), delta[:-1])))
        stationary.append((np.linalg.norm(delta, axis=-1).max(axis=-1) < MOVING_M))
    test = split == 2
    adjacent = (np.diff(clip[test]) == 0) & (np.diff(step[test]) == 1)
    displacements = np.concatenate(displacements)
    stationary = np.concatenate(stationary)
    test_rotations = rotations[mask][test]
    stats = {name: force_stats(values[test], test_rotations, displacements, adjacent, stationary)
             for name, values in force.items()}
    return state, target, split, clip, sites, force, stats, int(stationary.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    state, target, split, clip, sites, force, stats, stationary = prepare(args)
    methods = ["state_only", *force]
    train, test = split == 0, split == 2
    state = (state - state[train].mean(axis=0)) / np.maximum(state[train].std(axis=0), .01)
    report = dict(
        source=str(args.input), geometry=str(args.geometry), aligned_cache=str(args.aligned),
        sites=sites, active_threshold_N=ACTIVE_N, direction_min_displacement_m=MOVING_M,
        stationary_test_frames=stationary,
        splits={str(i): dict(clips=len(np.unique(clip[split == i])), frames=int((split == i).sum()))
                for i in range(3)},
        force=stats, prediction={},
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    predictions = {}
    for name in methods:
        if name == "state_only":
            features = np.zeros((len(state), len(sites) * 3), dtype=np.float32)
        else:
            flat = force[name].reshape(len(state), -1)
            features = (flat - flat[train].mean(axis=0)) / np.maximum(flat[train].std(axis=0), .1)
        x = np.c_[state, features].astype(np.float32)
        scores, predictions[name] = {}, []
        for seed in args.seeds:
            pred, _, epoch = fit(x, target, split, seed, args.output / f"{name}_{seed}.pt")
            predictions[name].append(pred)
            groups = {k: metrics(target[test, sl], pred[:, sl])["nrmse"]
                      for k, sl in GROUPS.items()}
            scores[str(seed)] = dict(epoch=epoch, groups=groups)
            print(name, seed, f"NRMSE {np.mean(list(groups.values())):.4f}", flush=True)
        group_means = {k: float(np.mean([s["groups"][k] for s in scores.values()])) for k in GROUPS}
        report["prediction"][name] = dict(
            mean=float(np.mean(list(group_means.values()))), groups=group_means, seeds=scores,
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    report["aligned8_minus_baseline_nrmse_ci95"] = paired_clip_intervals(
        predictions, target[test], clip[test],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "predictions.npz",
                        clip=clip[test], target=target[test], **predictions)


if __name__ == "__main__":
    main()
