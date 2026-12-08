"""Replay sparse force synthesis rules on the aligned 8KP contact-count schedule."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from active_adaptation.utils.body_guidance import aligned_force_target, consistent_force, slew_force
from active_adaptation.utils.jacobian_guidance import allocate_jacobian_forces
from scripts.force_mapping_eval.compare_fixed_3kp import reference_geometry
from scripts.force_mapping_eval.compare_offline_synthesis import (
    DT,
    MOVING_M,
    force_stats,
    paired_clip_intervals,
    point_key,
    replay_springs,
)
from scripts.force_mapping_eval.evaluate_v2 import GROUPS, fit, metrics


def point_layouts(manifest, geometry_path):
    cache = json.loads((Path(manifest["force_cache"]) / "manifest.json").read_text())
    aligned = json.loads((geometry_path / "points.json").read_text())
    origins = [dict(body=body, offset=[0., 0., 0.])
               for body in ["pelvis", *(edge["child"] for edge in cache["geometry"]["edges"])]]
    sites = list({point_key(p): p for p in [*aligned, *origins]}.values())
    keys = list(map(point_key, sites))
    return sites, {
        "3kp": [keys.index(point_key(p)) for p in manifest["layouts"]["spring3"]],
        "8kp": [keys.index(point_key(p)) for p in aligned],
        "whole_body": list(range(len(sites))),
    }


def read_schedule(blocks, clip, step, split, mask, records):
    start, end, count = blocks.T
    np.testing.assert_array_equal(start, np.r_[0, end[:-1]])
    assert end[-1] == len(clip) and np.isin(count, (1, 2, 3)).all()
    np.testing.assert_array_equal(clip[start], clip[end - 1])
    np.testing.assert_array_equal(step[start] % 40, 0)
    lengths = mask.sum(axis=1)
    clip_index = {rec["eval_id"]: i for i, rec in enumerate(records)}
    owners = np.array([clip_index[c] for c in clip[start]])
    first = step[start]
    last = np.minimum(first + 40, lengths[owners])
    np.testing.assert_array_equal(end - start, last - first)
    return np.column_stack((owners, first, last, count)), split[start]


def choose_contacts(windows, pool, jac, target, weights):
    """Greedily fit the same generalized-motion target for both force laws."""
    results = torch.full((len(windows), 3), -1, device=jac.device, dtype=torch.long)
    candidates = torch.as_tensor(pool, device=jac.device)
    for ids in torch.arange(len(windows), device=jac.device).split(96):
        owner, first, last, counts = windows[ids].T
        probes = torch.minimum(first[:, None] + torch.arange(0, 40, 10, device=jac.device),
                               last[:, None] - 1)
        j = jac[owner[:, None], probes]
        g = target[owner[:, None], probes]
        current = results[ids]
        for size in (1, 2, 3):
            previous = current[:, None, :size - 1].expand(-1, len(pool), -1)
            option = candidates[None, :, None].expand(len(ids), -1, -1)
            subsets = torch.cat((previous, option), dim=-1)
            # [window, time probe, candidate subset, point, xyz, generalized]
            picked = j[torch.arange(len(ids), device=jac.device)[:, None, None, None],
                       torch.arange(probes.shape[1], device=jac.device)[None, :, None, None],
                       subsets[:, None]]
            j_flat = picked.reshape(-1, size, *jac.shape[-2:])
            g_flat = g[:, :, None].expand(-1, -1, len(pool), -1).reshape(-1, g.shape[-1])
            force = allocate_jacobian_forces(
                j_flat, g_flat, weights, torch.ones_like(j_flat[:, :, 0, 0], dtype=torch.bool),
                torch.zeros_like(j_flat[:, :, :, 0]), smooth_penalty=0.,
            )
            error = (torch.einsum("nscd,nsc->nd", j_flat, force) - g_flat) * weights
            cost = error.square().sum(-1) + force.square().sum((-1, -2))
            cost = cost.reshape(len(ids), probes.shape[1], len(pool)).mean(1)
            cost.masked_fill_((option == previous).any(-1), torch.inf)
            current[:, size - 1] = candidates[cost.argmin(1)]
        results[ids] = current.masked_fill(torch.arange(3, device=jac.device) >= counts[:, None], -1)
    return results.cpu().numpy()


def contact_schedule(windows, chosen, mask, n_points):
    support = np.zeros((*mask.shape, n_points), dtype=bool)
    for (owner, start, end, count), points in zip(windows, chosen):
        points = points[:count]
        assert len(np.unique(points)) == count and (points >= 0).all()
        support[owner, start:end, points] = True
    np.testing.assert_array_equal(support[mask].sum(-1), np.repeat(windows[:, 3], windows[:, 2] - windows[:, 1]))
    # Like the aligned cache, keep common contacts at a switch and unload the
    # outgoing points before allowing a fourth contact during the handover.
    support[:, 1:] &= np.where(
        np.any(support[:, 1:] != support[:, :-1], axis=-1, keepdims=True), support[:, :-1], True,
    )
    support[:, 0] = False
    return support


def replay(mask, delta, jac, target, arms, weights, use_jacobian):
    previous = torch.zeros_like(delta[:, 0])
    rows = [previous]
    for t in range(delta.shape[1] - 1):
        contacts = mask[:, t + 1]
        if use_jacobian:
            slots = contacts.to(torch.int8).topk(3, dim=1).indices
            active = contacts.gather(1, slots)
            batch = torch.arange(len(slots), device=slots.device)[:, None]
            goal = target[:, t]
            forces = allocate_jacobian_forces(
                jac[batch, t, slots], goal, weights, active, previous[batch, slots],
            )
            forces = consistent_force(forces, arms[batch, t, slots], goal[:, :3], goal[:, 5], active)
            requested = torch.zeros_like(previous)
            requested[batch, slots] = forces
        else:
            requested = 80. * delta[:, t] * contacts[..., None]
        desired = aligned_force_target(previous, requested, 1.)
        for _ in range(4):
            previous = slew_force(previous, desired, DT / 4.)
        rows.append(previous)
    return torch.stack(rows, dim=1).cpu().numpy()


def replay_aligned(geometry_path, records, cached, rotations, mask, n_sites, aligned_indices):
    positions = np.zeros((*mask.shape, 8, 3), dtype=np.float32)
    with np.load(geometry_path / "geometry.npz") as data:
        for i, record in enumerate(records):
            n = record["eval_frames"]
            clip = record["eval_id"]
            positions[i, :n] = data[f"p{clip}"][:n]
            np.testing.assert_allclose(rotations[i, :n], data[f"r{clip}"][:n], atol=1e-6)
    prompts = np.zeros_like(positions)
    prompts[mask] = cached
    _, aligned = replay_springs(positions, rotations, prompts)
    result = np.zeros((len(cached), n_sites, 3), dtype=np.float32)
    result[:, aligned_indices] = aligned[mask]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--learned-selector", action="store_true",
                        help="Reuse the exact Aligned 8KP supports and extend its ranking objective to the other layouts")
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
    with np.load(args.aligned) as data:
        blocks, cached = data["blocks"], data["force"]
    assert cached.shape == (len(clip), 8, 3)
    sites, layouts = point_layouts(manifest, args.geometry)
    j, g, rotations, dx, arms, mask = reference_geometry(manifest, clip, step, split, delta_q, sites)
    windows, window_split = read_schedule(blocks, clip, step, split, mask, manifest["records"])
    print("Prepared geometry", len(sites), "points,", len(windows), "windows", flush=True)
    cuda = lambda array: torch.as_tensor(array, device="cuda")
    delta, jac, goal, r_arm = map(cuda, (dx, j, g, arms))
    weights = goal.new_full((goal.shape[-1],), 1. / .3)
    weights[:3] = 2.
    weights[3:6] = 2. / .3
    features, chosen = {}, {}
    n_sites = len(sites)
    if args.learned_selector:
        from scripts.force_mapping_eval.learned_contact_search import recover_aligned8, fit_selector, select_layout

        solver_path = args.aligned.with_name("solver.pt")
        solver = torch.load(solver_path, map_location="cpu", weights_only=True)
        with np.load(args.aligned.parents[2] / "inputs_h2.npz") as data:
            aligned_delta = data["displacement"]
        support = recover_aligned8(solver, blocks, state, target, step, aligned_delta, cached)
        indices8 = np.array(layouts["8kp"])
        chosen["8kp"] = np.array([np.pad(indices8[row], (0, 3 - row.sum()), constant_values=-1)
                                  for row in support])
        print("Recovered exact Aligned 8KP contacts", flush=True)
        step_delta = dx[mask]
        before = np.maximum(np.arange(len(step_delta)) - 1, 0)
        before[step == 0] = np.flatnonzero(step == 0)
        aligned_displacement = (step_delta[before] + step_delta) @ rotations[mask]
        model = fit_selector(state, target, split, step, aligned_displacement, layouts, args.output)
        for name in ("3kp", "whole_body"):
            chosen[name] = select_layout(blocks, layouts[name], model)
            print("Learned selection", name, flush=True)
    for name, pool in layouts.items():
        if not args.learned_selector:
            chosen[name] = choose_contacts(cuda(windows), pool, jac, goal, weights)
        support = cuda(contact_schedule(windows, chosen[name], mask, n_sites))
        for law in ("spring", "jacobian"):
            world = replay(support, delta, jac, goal, r_arm, weights, law == "jacobian")
            features[f"{name}_{law}"] = world[mask] @ rotations[mask]
        print("Synthesized", name, flush=True)
    rng = np.random.default_rng(20261127)
    chosen["random8"] = np.array([
        np.pad(rng.choice(layouts["8kp"], count, replace=False), (0, 3 - count), constant_values=-1)
        for count in windows[:, 3]
    ])
    support = cuda(contact_schedule(windows, chosen["random8"], mask, n_sites))
    world = replay(support, delta, jac, goal, r_arm, weights, False)
    features["random8_spring"] = world[mask] @ rotations[mask]
    features["aligned8"] = replay_aligned(args.geometry, manifest["records"], cached,
                                          rotations, mask, n_sites, layouts["8kp"])
    np.savez_compressed(args.output / "schedule_and_forces.npz", windows=windows,
                        clip=clip, step=step, split=split, **chosen, **features)

    train, test = split == 0, split == 2
    adjacent = (np.diff(clip[test]) == 0) & (np.diff(step[test]) == 1)
    previous_delta = np.roll(dx[mask], 1, axis=0)
    previous_delta[step == 0] = 0.
    stationary = np.linalg.norm(dx[mask], axis=-1).max(axis=-1) < MOVING_M
    force_reports = {}
    for name, force in features.items():
        assert np.isfinite(force).all() and np.count_nonzero(force[step == 0]) == 0
        norm = np.linalg.norm(force, axis=-1)
        assert (norm > 1e-6).sum(axis=1).max() <= 3
        assert norm.max() <= 30.0001 and norm.sum(-1).max() <= 60.0001
        stats = force_stats(force[test], rotations[mask][test], previous_delta[test],
                            adjacent, stationary[test])
        assert stats["slew_max"] <= 150.001
        force_reports[name] = stats
    report = dict(
        source=str(args.input), aligned_cache=str(args.aligned), sites=sites, layouts=layouts,
        contact_selection=(
            "Exact recovered Aligned 8KP supports; same learned scoring objective with a "
            "separate shared ranking model for 3KP and 34KP. 34KP uses an 8-point singleton shortlist."
            if args.learned_selector else "Greedy weighted Jacobian fit shared by both allocation laws."
        ),
        protocol="Exact aligned8 requested contact count per 0.8 s window. Shared contact "
                 "timing and force envelope: 30 N per point, 60 N total and 150 N/s.",
        requested_counts={str(i): dict(
            windows=np.bincount(windows[window_split == i, 3], minlength=4)[1:].tolist(),
            frames=np.bincount(windows[window_split == i, 3],
                               weights=np.diff(windows[window_split == i, 1:3], axis=1)[:, 0],
                               minlength=4)[1:].astype(int).tolist(),
        ) for i in range(3)},
        forces=force_reports, scores={},
    )
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    state = (state - state[train].mean(axis=0)) / np.maximum(state[train].std(axis=0), .01)
    features = {"state_only": np.zeros_like(features["aligned8"]), **features}
    predictions = {}
    for name, f in features.items():
        flat = f.reshape(len(f), -1)
        normalized = (flat - flat[train].mean(axis=0)) / np.maximum(flat[train].std(axis=0), .1)
        x = np.c_[state, normalized].astype(np.float32)
        predictions[name], scores = [], {}
        for seed in args.seeds:
            p, _, epoch = fit(x, target, split, seed, args.output / f"{name}_{seed}.pt")
            predictions[name].append(p)
            groups = {k: metrics(target[test, sl], p[:, sl])["nrmse"] for k, sl in GROUPS.items()}
            scores[str(seed)] = dict(epoch=epoch, groups=groups)
            print(name, seed, f"NRMSE {np.mean(list(groups.values())):.4f}", flush=True)
        groups = {k: float(np.mean([r["groups"][k] for r in scores.values()])) for k in GROUPS}
        report["scores"][name] = dict(mean=float(np.mean(list(groups.values()))), groups=groups, seeds=scores)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    report["aligned8_minus_baseline_ci95"] = paired_clip_intervals(
        predictions, target[test], clip[test],
    )
    report["paired_selection_ci95"] = paired_clip_intervals(
        {k: predictions[k] for k in ("random8_spring", "8kp_spring")},
        target[test], clip[test], reference="8kp_spring",
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "predictions.npz", clip=clip[test], target=target[test], **predictions)


if __name__ == "__main__":
    main()
