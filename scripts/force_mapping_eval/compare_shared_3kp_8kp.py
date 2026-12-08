"""Compare shared contact ranking models on nested 3KP and 8KP layouts."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.force_mapping_eval.compare_contact_matched import contact_schedule
from scripts.force_mapping_eval.compare_fixed_3kp import reference_geometry
from scripts.force_mapping_eval.compare_offline_synthesis import (
    MOVING_M, force_stats, paired_clip_intervals,
)
from scripts.force_mapping_eval.evaluate_directional_jacobian8 import apply_requested, score
from scripts.force_mapping_eval.evaluate_jacobian_motion_objective import mlp
from scripts.force_mapping_eval.evaluate_v2 import GROUPS, fit


def cuda(values):
    return torch.as_tensor(values, device="cuda")


def frozen_mlp(weights):
    hidden, width = weights["0.weight"].shape
    output = weights["4.weight"].shape[0]
    net = mlp(width, output, hidden).cuda()
    net.load_state_dict(weights)
    return net.eval().requires_grad_(False)


def direct_reader(checkpoint, state, target, site_ids=None):
    weights = dict(checkpoint["reader"])
    if site_ids is not None:
        channels = len(state[0]) + (3 * site_ids[:, None] + np.arange(3)).ravel()
        weights["0.weight"] = weights["0.weight"][:, np.r_[np.arange(len(state[0])), channels]]
    pose = (state - np.asarray(checkpoint["state_mean"], np.float32)) / np.asarray(
        checkpoint["state_scale"], np.float32,
    )
    motion = target / np.asarray(checkpoint["target_scale"], np.float32)
    return frozen_mlp(weights), cuda(pose), cuda(motion)


def rank_contacts(blocks, small_sites, length, directions, model, weights, *, jacobian=False):
    """Score all 8KP subsets once and use those same scores for both layouts."""
    reader, pose, motion = model
    layouts = ("3kp", "8kp") if small_sites is not None else ("8kp",)
    choices = {name: np.full((len(blocks), 3), -1, dtype=int) for name in layouts}
    costs = {name: np.full(len(blocks), np.nan, np.float32) for name in choices}
    offsets = cuda(np.arange(0, 40, 4))
    n_sites = length.shape[1]
    for k in (1, 2, 3):
        subsets = np.asarray(list(combinations(range(n_sites), k)))
        small_columns = (cuda(np.flatnonzero(np.isin(subsets, small_sites).all(axis=1)))
                         if small_sites is not None else None)
        supports = cuda(np.eye(n_sites, dtype=np.float32)[subsets].sum(axis=1))
        qualified = np.flatnonzero(blocks[:, 2] == k)
        for batch in np.array_split(qualified, max(1, (len(qualified) + 31) // 32)):
            if not len(batch):
                continue
            start, end = cuda(blocks[batch, :2]).T
            rows = torch.minimum(start[:, None] + offsets, end[:, None] - 1)
            prior = (80. * length[rows]).clamp_max(1.5)[:, :, None] * supports
            direction = directions[rows][:, :, None]
            states = pose[rows][:, :, None].expand(-1, -1, len(subsets), -1)
            goal = motion[rows][:, :, None]
            valid = (length[rows] > 1e-8)[:, :, None] * supports

            def error(a):
                if jacobian:
                    feature = (direction @ a[..., None]).squeeze(-1)
                else:
                    feature = (direction * a[..., None]).flatten(-2) * 2.
                return ((reader(torch.cat((states, feature), dim=-1)) - goal) * weights).square()

            amp = nn.Parameter(prior.clone())
            optimizer = torch.optim.Adam([amp], lr=.05)
            for _ in range(12):
                loss = error(amp).mean() + .0001 * (amp - prior).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    amp.clamp_(0., 1.5).mul_(valid)
            with torch.no_grad():
                proxy = error(amp).mean(dim=(1, 3))
                chosen = {"8kp": proxy.argmin(1)}
                if small_columns is not None:
                    chosen["3kp"] = small_columns[proxy[:, small_columns].argmin(1)]
                for layout, index in chosen.items():
                    choices[layout][batch, :k] = subsets[index.cpu().numpy()]
                    costs[layout][batch] = proxy.gather(1, index[:, None]).squeeze(1).cpu().numpy()
    if small_sites is not None:
        assert (costs["8kp"] <= costs["3kp"]).all()
    return choices, costs


def synthesize(eligible, length, direction, basis, pose, motion, previous, weights, generator, reader):
    """Run the frozen 40 ms Jacobian amplitude model and its original refinement."""
    eligible = cuda(eligible)
    spring = 80. * length * eligible
    cap = (240. * length).clamp_max(5.) * eligible
    with torch.no_grad():
        source = torch.cat((pose[previous], motion.clamp(-8., 8.),
                            (direction * spring[..., None]).flatten(1).clamp(-6., 6.),
                            (cap > 0).float()), dim=1)
        logit = torch.logit((spring / cap.clamp_min(1e-7)).clamp(.01, .99))
        prior = (generator(source) + logit).sigmoid() * cap
    result = torch.empty_like(prior)
    for rows in torch.arange(len(pose), device="cuda").split(4096):
        amp = nn.Parameter(prior[rows].clone())
        optimizer = torch.optim.Adam([amp], lr=.035)
        for _ in range(64):
            effort = (basis[rows] @ amp[..., None]).squeeze(-1)
            error = ((reader(torch.cat((pose[rows], effort), dim=1)) - motion[rows])
                     * weights).square().sum(-1).mean()
            loss = error + .025 * (amp - prior[rows]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                amp.copy_(torch.minimum(amp.clamp_min(0.), cap[rows]))
        result[rows] = amp.detach()
    return (result[..., None] * direction).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--synthesis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-8kp-only", action="store_true",
                        help="Replay Jacobian synthesis on the archived random 8KP contacts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    ref = json.loads((args.reference / "report.json").read_text())
    source = Path(ref["source"])
    manifest = json.loads((source / "manifest.json").read_text())
    with np.load(source / "data.npz") as d:
        state, clip, step, split = (d[key] for key in ("state", "clip", "step", "split"))
        dq = d["delta_q"]
        target = np.c_[dq, d["delta_root_1"], d["delta_root_5"]]
    train, val, test, first = split == 0, split == 1, split == 2, step == 0
    with np.load(args.reference / "schedule_and_forces.npz") as d:
        for key, values in (("clip", clip), ("step", step), ("split", split)):
            np.testing.assert_array_equal(d[key], values)
        windows, random_contacts = d["windows"], d["random8"]
        scale_reference = float(np.linalg.norm(d["8kp_spring"][val], axis=-1).sum(-1).mean())
    site_ids = np.array(ref["layouts"]["8kp"])
    small_sites = np.array([np.flatnonzero(site_ids == site)[0] for site in ref["layouts"]["3kp"]])
    points = [ref["sites"][site] for site in site_ids]
    jacobian, _, rotation, displacement, _, mask = reference_geometry(
        manifest, clip, step, split, dq, points,
    )
    clip_lengths = mask.sum(axis=1)
    starts = np.cumsum(clip_lengths) - clip_lengths
    blocks = np.c_[windows[:, 1:3] + starts[windows[:, 0], None], windows[:, 3]]
    before = np.where(first, np.arange(len(step)), np.arange(len(step)) - 1)
    previous_delta = displacement[mask][before]
    previous_delta[first] = 0.
    delta = previous_delta + displacement[mask]
    delta[first] = 0.
    length = np.linalg.norm(delta, axis=-1)
    direction = delta / np.maximum(length[..., None], 1e-8)
    base_rotation = rotation[mask]
    local_direction = direction @ base_rotation
    projected = np.einsum("npcd,npc->ndp", jacobian[mask][before], direction)
    del jacobian
    projected[:, :3] = base_rotation.swapaxes(1, 2) @ projected[:, :3]
    projected[:, 3:6] = base_rotation.swapaxes(1, 2) @ projected[:, 3:6]
    checkpoint = torch.load(args.synthesis, map_location="cpu", weights_only=True)
    assert checkpoint["contact_torque_scale"] is None
    basis = cuda(projected / np.asarray(checkpoint["generalized_force_scale"], np.float32)[None, :, None])
    normalized_state = (state - state[train].mean(0)) / np.maximum(state[train].std(0), .01)
    pose = cuda(normalized_state)
    motion = cuda(target / np.asarray(checkpoint["target_scale"], np.float32))
    weights = cuda(np.ones(target.shape[1], dtype=np.float32))
    for group in GROUPS.values():
        weights[group] = (group.stop - group.start)**-.5
    summed_reader = frozen_mlp(checkpoint["reader"])
    generator = frozen_mlp(checkpoint["generator"])
    aligned_path = Path(ref["aligned_cache"]).with_name("solver.pt")
    shared_path = args.reference / "layout_selector.pt"
    scorers = {}
    if not args.random_8kp_only:
        aligned = torch.load(aligned_path, map_location="cpu", weights_only=True)
        shared = torch.load(shared_path, map_location="cpu", weights_only=False)
        scorers = {
            "aligned_point": (direct_reader(aligned, state, target), cuda(local_direction),
                              cuda(np.asarray(aligned["group_weights"], np.float32))),
            "shared_point": (direct_reader(shared, state, target, site_ids), cuda(local_direction), weights),
            "summed_jacobian": ((summed_reader, pose, motion), basis, weights),
        }
    length = cuda(length)
    direction = cuda(direction)
    before = cuda(before)
    adjacent = (np.diff(clip[test]) == 0) & (np.diff(step[test]) == 1)
    stationary = np.linalg.norm(displacement[mask], axis=-1).max(axis=1) < MOVING_M
    results, predictions, val_predictions, rankings, forces, selections = {}, {}, {}, {}, {}, {}
    seeds = (11, 22, 33)
    window_split = split[blocks[:, 0]]
    contact_sets = {}
    if args.random_8kp_only:
        remap = np.full(len(ref["sites"]) + 1, -1, dtype=int)
        remap[site_ids] = np.arange(len(site_ids))
        contact_sets["random"] = {"8kp": remap[random_contacts]}
    for name, (model, features, importance) in scorers.items():
        choices, costs = rank_contacts(
            blocks, small_sites, length, features, model, importance,
            jacobian=name == "summed_jacobian",
        )
        test_windows = window_split == 2
        different = (choices["3kp"] != choices["8kp"]).any(1)
        improved = costs["8kp"] + 1e-8 < costs["3kp"]
        rankings[name] = dict(
            changed_windows=int((different & test_windows).sum()),
            better_8kp_proxy_windows=int((improved & test_windows).sum()),
            relative_proxy_improvement=float(
                1. - costs["8kp"][test_windows].mean() / costs["3kp"][test_windows].mean(),
            ),
        )
        contact_sets[name] = choices
        for layout in choices:
            label = f"{layout}_{name}"
            selections[f"{label}_cost"] = costs[layout]
        print(f"{name}: contact search completed, {rankings[name]}", flush=True)
    for name, choices in contact_sets.items():
        for layout, selected in choices.items():
            label = f"{layout}_{name}"
            selections[f"{label}_sites"] = selected
            support = contact_schedule(windows, selected, mask, len(points))
            requested = np.zeros((*mask.shape, len(points), 3), dtype=np.float32)
            requested[mask] = synthesize(
                support[mask], length, direction, basis, pose, motion, before, weights, generator, summed_reader,
            )

            def replay(gain):
                return apply_requested(requested[:, 1:] * gain, rotation, mask)

            def val_mean(force):
                return float(np.linalg.norm(force[val], axis=-1).sum(axis=1).mean())

            lo, hi = 0., 1.
            while val_mean(replay(hi)) < scale_reference:
                hi *= 2.
                if hi > 16.:
                    raise RuntimeError(f"Cannot match validation mean force for {label}")
            for _ in range(13):
                gain = (lo + hi) / 2.
                force = replay(gain)
                if val_mean(force) < scale_reference:
                    lo = gain
                else:
                    hi = gain
            assert abs(val_mean(force) - scale_reference) < .005
            assert np.isfinite(force).all() and np.count_nonzero(force[first]) == 0
            norm = np.linalg.norm(force, axis=-1)
            assert (norm > 1e-6).sum(axis=1).max() <= 3
            assert norm.max() <= 30.0001 and norm.sum(-1).max() <= 60.0001
            stats = force_stats(force[test], base_rotation[test], previous_delta[test],
                                adjacent, stationary[test])
            assert stats["slew_max"] <= 150.001
            padded = np.zeros((len(force), len(ref["sites"]), 3), dtype=np.float32)
            padded[:, site_ids] = force
            flat = padded.reshape(len(force), -1)
            normalized = (flat - flat[train].mean(0)) / np.maximum(flat[train].std(0), .1)
            x = np.c_[normalized_state, normalized].astype(np.float32)
            predictions[label], val_predictions[label] = [], []
            for seed in seeds:
                pred, predict, epoch = fit(x, target, split, seed, args.output / f"{label}_{seed}.pt")
                predictions[label].append(pred)
                val_predictions[label].append(predict(x[val]))
                print(label, seed, f"epoch {epoch}, test NRMSE {score(target[test], pred)['mean']:.4f}",
                      flush=True)
            forces[label] = force
            results[label] = dict(
                validation=float(np.mean([score(target[val], p)["mean"] for p in val_predictions[label]])),
                test=float(np.mean([score(target[test], p)["mean"] for p in predictions[label]])),
                test_groups={group: float(np.mean([
                    score(target[test], p)["groups"][group] for p in predictions[label]
                ])) for group in GROUPS},
                scale=gain, validation_mean_force_N=val_mean(force), force=stats,
            )
            (args.output / "partial.json").write_text(json.dumps(results, indent=2) + "\n")

    layouts = ("3kp", "8kp")
    best = {layout: min(scorers, key=lambda name: results[f"{layout}_{name}"]["validation"])
            for layout in layouts} if scorers else {}
    pooled_val = {name: float(np.mean([results[f"{layout}_{name}"]["validation"] for layout in layouts]))
                  for name in scorers}
    if pooled_val:
        best["both"] = min(pooled_val, key=pooled_val.get)
    report = dict(
        reference=str(args.reference), synthesis=str(args.synthesis),
        scorer_checkpoints=({} if args.random_8kp_only else
                            dict(aligned_point=str(aligned_path), shared_point=str(shared_path),
                                 summed_jacobian=str(args.synthesis))),
        random_8kp_only=args.random_8kp_only,
        evaluator_seeds=seeds, validation_force_target_N=scale_reference,
        windows_by_split={str(part): np.bincount(windows[window_split == part, 3], minlength=4)[1:].tolist()
                          for part in (0, 1, 2)},
        evaluation_counts={name: dict(frames=int(part.sum()), clips=len(np.unique(clip[part])))
                           for name, part in (("train", train), ("val", val), ("test", test))},
        test_proxy=rankings, best_by_validation=best, pooled_validation=pooled_val, results=results,
        test_bootstrap_reference_minus_comparator={
            label: paired_clip_intervals(predictions, target[test], clip[test], reference=label)
            for label in predictions
        },
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "predictions.npz", target=target[test], clip=clip[test], **predictions)
    np.savez_compressed(args.output / "contact_choices.npz", windows=windows, window_split=window_split,
                        site_ids=site_ids, **selections)
    np.savez_compressed(args.output / "forces.npz", clip=clip, step=step, split=split, **forces)
    if best:
        print("Best by validation:", best, flush=True)


if __name__ == "__main__":
    main()
