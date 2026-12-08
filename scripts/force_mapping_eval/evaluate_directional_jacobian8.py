"""Fit nonnegative point-force magnitudes on the exact Aligned 8KP contacts."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from active_adaptation.utils.body_guidance import aligned_force_target, slew_force
from scripts.force_mapping_eval.compare_contact_matched import contact_schedule
from scripts.force_mapping_eval.compare_fixed_3kp import reference_geometry
from scripts.force_mapping_eval.compare_offline_synthesis import (
    DT, MOVING_M, force_stats, paired_clip_intervals,
)
from scripts.force_mapping_eval.evaluate_v2 import GROUPS, fit, metrics


POINT_CAP = 30.
TOTAL_CAP = 60.
BASELINES = ("8kp_spring", "8kp_jacobian", "aligned8")


def solve_amplitudes(gram, linear, prior, penalty):
    """Solve convex 3D QPs by enumerating nonnegative faces and checking force caps."""
    hessian = gram + penalty * np.eye(3)
    linear = linear + penalty * prior
    best = np.zeros_like(linear)
    best_cost = np.zeros(len(linear))
    for count in (1, 2, 3):
        for subset in combinations(range(3), count):
            indices = np.array(subset)
            h = hessian[:, indices[:, None], indices]
            b = linear[:, indices]
            solved = np.linalg.solve(h, b[..., None])[..., 0]
            cost = -.5 * np.sum(b * solved, axis=1)
            better = (solved >= 0.).all(axis=1) & (cost < best_cost)
            best[better] = 0.
            best[np.flatnonzero(better)[:, None], indices] = solved[better]
            best_cost[better] = cost[better]
    # Most rows already satisfy both upper bounds. Solve genuinely constrained
    # rows on the same objective, with an analytic gradient and feasible seed.
    exceed = (best.max(axis=1) > POINT_CAP) | (best.sum(axis=1) > TOTAL_CAP)
    for idx in np.flatnonzero(exceed):
        h, b = hessian[idx], linear[idx]
        feasible = best[idx].clip(0., POINT_CAP)
        feasible *= min(1., TOTAL_CAP / feasible.sum())
        result = minimize(
            lambda x: (.5 * x @ h @ x - b @ x, h @ x - b),
            feasible, jac=True, bounds=[(0., POINT_CAP)] * 3, method="SLSQP",
            constraints=[dict(type="ineq", fun=lambda x: TOTAL_CAP - x.sum(),
                              jac=lambda x: -np.ones_like(x))],
            options=dict(ftol=1e-9, maxiter=100),
        )
        if not result.success:
            raise RuntimeError(f"Amplitude solver failed on row {idx}: {result.message}")
        best[idx] = result.x
    assert np.isfinite(best).all() and best.min() >= -1e-8
    assert best.max() <= POINT_CAP + 1e-7 and best.sum(axis=1).max() <= TOTAL_CAP + 1e-7
    return best, int(exceed.sum())


def apply_requested(requested, rotations, mask):
    """Apply the same switching gate, slew limiter and observation delay as the baselines."""
    requests = torch.as_tensor(requested, device="cuda")
    previous = torch.zeros_like(requests[:, 0])
    rows = [previous]
    for t in range(requests.shape[1]):
        desired = aligned_force_target(previous, requests[:, t], 1.)
        for _ in range(4):
            previous = slew_force(previous, desired, DT / 4.)
        rows.append(previous)
    return torch.stack(rows, dim=1).cpu().numpy()[mask] @ rotations[mask]


def score(target, prediction):
    groups = {k: metrics(target[:, sl], prediction[:, sl])["nrmse"]
              for k, sl in GROUPS.items()}
    return dict(groups=groups, mean=float(np.mean(list(groups.values()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Matched experiment directory with the exact Aligned 8KP schedule")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--penalties", nargs="+", type=float, default=[.05, .2, 1., 4., 16., 64.])
    args = parser.parse_args()
    if not args.penalties or not all(np.isfinite(x) and x > 0 for x in args.penalties):
        parser.error("Penalties must be finite and positive.")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)

    reference = json.loads((args.reference / "report.json").read_text())
    source = Path(reference["source"])
    manifest = json.loads((source / "manifest.json").read_text())
    with np.load(source / "data.npz") as d:
        state, clip, step, split = (d[k] for k in ("state", "clip", "step", "split"))
        dq = d["delta_q"]
        target = np.c_[dq, d["delta_root_1"], d["delta_root_5"]]
    site_ids = np.array(reference["layouts"]["8kp"])
    points = [reference["sites"][k] for k in site_ids]
    with np.load(args.reference / "schedule_and_forces.npz") as d:
        for key, values in (("clip", clip), ("step", step), ("split", split)):
            np.testing.assert_array_equal(d[key], values)
        windows, chosen = d["windows"], d["8kp"]
        spring_reference = d["8kp_spring"]
    remap = np.full(len(reference["sites"]) + 1, -1, dtype=int)
    remap[site_ids] = np.arange(len(site_ids))
    chosen = remap[chosen]
    jac, goal, rotations, delta, _, mask = reference_geometry(
        manifest, clip, step, split, dq, points,
    )
    support = contact_schedule(windows, chosen, mask, len(points))
    active = support[:, 1:]
    requests = 80. * delta[:, :-1] * active[..., None]
    spring = apply_requested(requests, rotations, mask)
    np.testing.assert_allclose(spring, spring_reference[:, site_ids], atol=1e-5, rtol=1e-5)
    train, val, test = split == 0, split == 1, split == 2
    observations = (state - state[train].mean(axis=0)) / np.maximum(state[train].std(axis=0), .01)

    # Gather exactly the requested contacts, with empty slots contributing zero.
    slots = np.argsort(~active, axis=-1, kind="stable")[..., :3]
    owner = np.arange(len(slots))[:, None, None]
    clock = np.arange(slots.shape[1])[None, :, None]
    direction = delta[owner, clock, slots]
    norm = np.linalg.norm(direction, axis=-1)
    active_slots = active[owner, clock, slots] & (norm > 1e-8)
    direction = direction / np.maximum(norm[..., None], 1e-8) * active_slots[..., None]
    prior = (80. * norm * active_slots).reshape(-1, 3)
    # Column i is the generalized force produced by 1 N along the spring direction.
    projected = np.einsum("bticd,btic->btdi", jac[owner, clock, slots], direction)
    weights = np.full(goal.shape[-1], 1. / .3)
    weights[:3] = 2.
    weights[3:6] = 2. / .3
    design = (projected * weights[None, None, :, None]).reshape(-1, len(weights), 3)
    projected_goal = (goal[:, :-1] * weights).reshape(-1, len(weights))
    gram = np.einsum("ndi,ndj->nij", design, design)
    linear = np.einsum("ndi,nd->ni", design, projected_goal)

    def simulate(penalty):
        magnitude, constrained = solve_amplitudes(gram, linear, prior, penalty)
        requested = np.zeros_like(requests)
        requested[owner, clock, slots] = magnitude.reshape(slots.shape)[..., None] * direction
        force = apply_requested(requested, rotations, mask)
        full = np.zeros_like(spring_reference)
        full[:, site_ids] = force
        flat = full.reshape(len(state), -1)
        normalized = (flat - flat[train].mean(axis=0)) / np.maximum(flat[train].std(axis=0), .1)
        return force, np.c_[observations, normalized].astype(np.float32), constrained

    val_results = {}
    selected = None
    for penalty in args.penalties:
        force, inputs, constrained = simulate(penalty)
        prediction, predict, epoch = fit(inputs, target, split, 11,
                                         args.output / f"lambda_{penalty:g}_seed11.pt")
        validation = score(target[val], predict(inputs[val]))
        val_results[str(penalty)] = dict(**validation, epoch=epoch, force_cap_rows=constrained)
        if selected is None or validation["mean"] < selected[0]:
            selected = (validation["mean"], penalty, force, inputs, prediction)
        print(f"lambda={penalty:g} validation NRMSE={validation['mean']:.4f}, capped QPs={constrained}", flush=True)
    _, penalty, force, inputs, first = selected
    predictions = [first]
    for seed in (22, 33):
        pred, _, _ = fit(inputs, target, split, seed, args.output / f"lambda_{penalty:g}_seed{seed}.pt")
        predictions.append(pred)
    reference_pred = {"hybrid": np.asarray(predictions)}
    with np.load(args.reference / "predictions.npz") as d:
        np.testing.assert_array_equal(d["target"], target[test])
        np.testing.assert_array_equal(d["clip"], clip[test])
        for name in BASELINES:
            reference_pred[name] = d[name]
    test_summary = {}
    for name, pred in reference_pred.items():
        rows = [score(target[test], output) for output in pred]
        test_summary[name] = dict(
            mean=float(np.mean([row["mean"] for row in rows])),
            groups={k: float(np.mean([row["groups"][k] for row in rows])) for k in GROUPS},
            seeds=rows,
        )
    previous_delta = np.roll(delta[mask], 1, axis=0)
    previous_delta[step == 0] = 0.
    stationary = np.linalg.norm(delta[mask], axis=-1).max(axis=-1) < MOVING_M
    adjacent = (np.diff(clip[test]) == 0) & (np.diff(step[test]) == 1)
    statistics = force_stats(force[test], rotations[mask][test], previous_delta[test],
                             adjacent, stationary[test])
    assert statistics["max_active"] <= 3 and statistics["slew_max"] <= 150.001
    report = dict(
        reference=str(args.reference), selected_lambda=penalty, validation_seed=11,
        validation=val_results, test=test_summary,
        test_counts=dict(clips=len(np.unique(clip[test])), frames=int(test.sum())),
        force=dict(hybrid=statistics, **{n: reference["forces"][n] for n in BASELINES}),
        test_ci95_hybrid_minus_baseline=paired_clip_intervals(
            reference_pred, target[test], clip[test], reference="hybrid",
        ),
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "forces_and_predictions.npz", force=force, clip=clip[test],
                        target=target[test], **reference_pred)
    print("Selected lambda", penalty, "test NRMSE",
          {name: round(result["mean"], 4) for name, result in test_summary.items()}, flush=True)


if __name__ == "__main__":
    main()
