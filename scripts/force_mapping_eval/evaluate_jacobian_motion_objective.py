"""Synthesize directional forces by reconstructing motion through J-transpose."""

import argparse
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
from scripts.force_mapping_eval.evaluate_directional_jacobian8 import (
    apply_requested, score,
)
from scripts.force_mapping_eval.evaluate_v2 import GROUPS, fit, metrics


def mlp(inputs, outputs, hidden=384):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                         nn.SiLU(), nn.Linear(hidden, outputs))


def learn_amplitudes(pose, target, split, first, basis, direction, spring, cap, output, seed,
                     *, contact_torques=False, refit=False):
    """Learn a reference-conditioned initializer and a pose-conditioned motion readout."""
    torch.manual_seed(seed)
    train, val = split == 0, split == 1
    dtype = np.float32
    coordinate = np.ones(target.shape[1], dtype)
    weight = np.ones_like(coordinate)
    groups = [group for group in GROUPS.values() if group.stop <= target.shape[1]]
    for group in groups:
        coordinate[group] = max(float(np.sqrt(np.square(target[train, group]).mean())), .0005)
        weight[group] = (group.stop - group.start)**-.5
    g_spring = (basis * spring[..., None, :]).sum(-1)
    g_scale = np.maximum(np.sqrt(np.square(g_spring[train]).mean(0)), .02)
    contact_scale = None
    if contact_torques:
        joint_effort = basis[train, 6:] * spring[train, None, :]
        contact_scale = np.maximum(np.sqrt(np.square(joint_effort).mean(0)), .02)
    device = "cuda"
    motion = torch.as_tensor(target / coordinate, device=device)
    group_weight = torch.as_tensor(weight, device=device)
    pose, basis, direction, spring, cap = (
        torch.as_tensor(x, device=device) for x in (pose, basis / g_scale[None, :, None],
                                                   direction, spring, cap)
    )
    contact_normalization = (
        torch.as_tensor(g_scale[6:, None] / contact_scale, device=device)
        if contact_torques else None
    )
    previous = (torch.arange(len(motion), device=device) - 1).clamp_min(0)
    previous[torch.as_tensor(first, device=device)] = torch.as_tensor(np.flatnonzero(first), device=device)
    source = torch.cat((pose[previous], motion.clamp(-8., 8.),
                        (direction * spring[..., None]).flatten(1).clamp(-6., 6.),
                        (cap > 0).float()), dim=1)
    logit = torch.logit((spring / cap.clamp_min(1e-7)).clamp(.01, .99))
    generator = mlp(source.shape[1], spring.shape[1]).cuda()
    nn.init.zeros_(generator[-1].weight)
    nn.init.zeros_(generator[-1].bias)
    force_width = basis.shape[1]
    if contact_torques:
        force_width += (basis.shape[1] - 6) * basis.shape[2]
    reader = mlp(pose.shape[1] + force_width, motion.shape[1]).cuda()
    optimizer = torch.optim.AdamW([*generator.parameters(), *reader.parameters()], lr=.001)
    tr, va = (torch.as_tensor(np.flatnonzero(mask), device=device) for mask in (train, val))

    def amplitudes(rows):
        return (generator(source[rows]) + logit[rows]).sigmoid() * cap[rows]

    def predict(rows, magnitude):
        generalized_force = (basis[rows] @ magnitude[..., None])[..., 0]
        if contact_torques:
            torques = basis[rows, 6:] * magnitude[:, None, :] * contact_normalization
            generalized_force = torch.cat((generalized_force, torques.flatten(1)), dim=1)
        return reader(torch.cat((pose[rows], generalized_force), dim=1))

    def validation_score(magnitude):
        with torch.no_grad():
            prediction = predict(va, magnitude).cpu().numpy() * coordinate
        return float(np.mean([metrics(target[val, group], prediction[:, group])["nrmse"]
                              for group in groups]))

    best, stale = float("inf"), 0
    for epoch in range(120):
        for rows in tr[torch.randperm(len(tr), device=device)].split(1024):
            magnitude = amplitudes(rows)
            error = ((predict(rows, magnitude) - motion[rows]) * group_weight).square().sum(-1).mean()
            near_spring = (magnitude - spring[rows]).square().mean()
            change = magnitude[..., None] * direction[rows] - amplitudes(previous[rows])[..., None] * direction[previous[rows]]
            loss = error + .006 * near_spring + .004 * change.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation = validation_score(amplitudes(va))
        if validation < best - 1e-6:
            best, stale = validation, 0
            weights = [{k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                       for model in (generator, reader)]
            best_epoch = epoch + 1
        else:
            stale += 1
        if stale == 14:
            break
    for model, fitted in zip((generator, reader), weights):
        model.load_state_dict(fitted)
        model.eval().requires_grad_(False)
    torch.save(dict(generator=weights[0], reader=weights[1], target_scale=coordinate.tolist(),
                    generalized_force_scale=g_scale.tolist(), validation_nrmse=best,
                    contact_torque_scale=contact_scale.tolist() if contact_torques else None,
                    best_epoch=best_epoch), output / "synthesis_models.pt")
    print(f"Generalized-force validation readout {best:.4f}, epoch {best_epoch}", flush=True)
    with torch.no_grad():
        initial = amplitudes(torch.arange(len(motion), device=device))

    def refine(prior, strength):
        output = torch.empty_like(prior)
        for rows in torch.arange(len(motion), device=device).split(4096):
            start = prior[rows]
            magnitude = nn.Parameter(start.clone())
            opt = torch.optim.Adam([magnitude], lr=.035)
            for _ in range(64):
                error = ((predict(rows, magnitude) - motion[rows]) * group_weight).square().sum(-1).mean()
                loss = error + strength * (magnitude - start).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    magnitude.copy_(torch.minimum(magnitude.clamp_min(0.), cap[rows]))
            output[rows] = magnitude.detach()
        return output

    refined = refine(initial, .025)
    candidates = dict(learned_initial=initial, learned_refined=refined)
    training = dict(readout_val_nrmse=best, epoch=best_epoch)
    if refit:
        reader.train().requires_grad_(True)
        optimizer = torch.optim.AdamW(reader.parameters(), lr=.0004)
        best_refit = validation_score(refined[va])
        fitted = {k: v.detach().cpu().clone() for k, v in reader.state_dict().items()}
        for _ in range(18):
            for rows in tr[torch.randperm(len(tr), device=device)].split(1024):
                error = ((predict(rows, refined[rows]) - motion[rows]) * group_weight).square().sum(-1).mean()
                optimizer.zero_grad(set_to_none=True)
                error.backward()
                optimizer.step()
            validation = validation_score(refined[va])
            if validation < best_refit:
                best_refit = validation
                fitted = {k: v.detach().cpu().clone() for k, v in reader.state_dict().items()}
        reader.load_state_dict(fitted)
        reader.eval().requires_grad_(False)
        torch.save(fitted, output / "refitted_readout.pt")
        training["refitted_readout_val_nrmse"] = best_refit
        candidates["learned_refit"] = refine(refined, .04)
    return {name: force.cpu().numpy() for name, force in candidates.items()}, training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=("3kp", "8kp", "whole_body"), default="8kp")
    parser.add_argument("--seed", type=int, default=11, help="Synthesis-model seed")
    parser.add_argument("--same-interval", action="store_true",
                        help="Fit the applied interval's motion without extra reference preview")
    parser.add_argument("--direction-steps", choices=(1, 2), type=int, default=1)
    parser.add_argument("--contact-torques", action="store_true",
                        help="Preserve each point's actuated-joint torques in the reconstruction objective")
    parser.add_argument("--refit-readout", action="store_true",
                        help="Refit the readout on refined training forces and refine once more")
    args = parser.parse_args()
    if args.same_interval and args.direction_steps != 1:
        parser.error("The same-interval control requires one-step directions.")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    reference = json.loads((args.reference / "report.json").read_text())
    source = Path(reference["source"])
    manifest = json.loads((source / "manifest.json").read_text())
    with np.load(source / "data.npz") as d:
        state, clip, step, split = (d[k] for k in ("state", "clip", "step", "split"))
        delta_q = d["delta_q"]
        target = np.c_[delta_q, d["delta_root_1"], d["delta_root_5"]]
    site_ids = np.array(reference["layouts"][args.layout])
    points = [reference["sites"][i] for i in site_ids]
    spring_name = f"{args.layout}_spring"
    baselines = (spring_name, f"{args.layout}_jacobian", "aligned8")
    with np.load(args.reference / "schedule_and_forces.npz") as d:
        for key, values in (("clip", clip), ("step", step), ("split", split)):
            np.testing.assert_array_equal(d[key], values)
        windows, chosen, old_spring = d["windows"], d[args.layout], d[spring_name]
    remap = np.full(len(reference["sites"]) + 1, -1, dtype=int)
    remap[site_ids] = np.arange(len(site_ids))
    jacobian, _, rotation, displacement, _, mask = reference_geometry(
        manifest, clip, step, split, delta_q, points,
    )
    support = contact_schedule(windows, remap[chosen], mask, len(points))
    spring_requests = 80. * displacement[:, :-1] * support[:, 1:, :, None]
    np.testing.assert_allclose(apply_requested(spring_requests, rotation, mask),
                               old_spring[:, site_ids], atol=1e-5, rtol=1e-5)

    # Each observed row uses the Jacobian and displacement of the interval
    # during which its force is applied. Move base wrench into observation axes.
    previous_delta = np.roll(displacement[mask], 1, axis=0)
    previous_jac = np.roll(jacobian[mask], 1, axis=0)
    first = step == 0
    previous_delta[first] = 0.
    previous_jac[first] = 0.
    del jacobian
    direction_delta = previous_delta.copy()
    if args.direction_steps == 2:
        direction_delta += displacement[mask]
        direction_delta[first] = 0.
    eligible = support[mask]
    length = np.linalg.norm(direction_delta, axis=-1) * eligible
    direction = np.divide(direction_delta, np.maximum(length[..., None], 1e-8),
                          out=np.zeros_like(direction_delta), where=eligible[..., None])
    direction[length <= 1e-8] = 0.
    projected = np.einsum("npcd,npc->ndp", previous_jac, direction)
    local_rotation = rotation[mask].swapaxes(1, 2)
    projected[:, :3] = local_rotation @ projected[:, :3]
    projected[:, 3:6] = local_rotation @ projected[:, 3:6]
    train, val, test = split == 0, split == 1, split == 2
    pose = (state - state[train].mean(0)) / np.maximum(state[train].std(0), .01)
    synthesis_target = target
    if args.same_interval:
        synthesis_target = np.roll(target[:, :35], 1, axis=0)
        synthesis_target[first] = 0.
    candidates, training = learn_amplitudes(
        pose, synthesis_target, split, first, projected, direction, 80. * length,
        np.minimum(5., 240. * length), args.output, args.seed,
        contact_torques=args.contact_torques, refit=args.refit_readout,
    )

    def replay(amplitudes, gain=1.):
        requested = np.zeros((*mask.shape, len(points), 3), dtype=np.float32)
        requested[mask] = amplitudes[..., None] * direction * gain
        return apply_requested(requested[:, 1:], rotation, mask)

    def probe_input(force):
        padded = np.zeros_like(old_spring)
        padded[:, site_ids] = force
        flat = padded.reshape(len(force), -1)
        normalized = (flat - flat[train].mean(0)) / np.maximum(flat[train].std(0), .1)
        return np.c_[pose, normalized].astype(np.float32)

    choices = {}
    for name, amplitudes in candidates.items():
        force = replay(amplitudes)
        inputs = probe_input(force)
        pred, predict, _ = fit(inputs, target, split, 11, args.output / f"{name}_11.pt")
        validation = score(target[val], predict(inputs[val]))
        choices[name] = (validation["mean"], amplitudes, force, inputs, pred)
        print(f"{name} independent validation NRMSE {validation['mean']:.4f}", flush=True)
    selected = min(choices, key=lambda name: choices[name][0])
    _, magnitudes, raw, inputs, first_prediction = choices[selected]

    def val_mean(force):
        return float(np.linalg.norm(force[val], axis=-1).sum(axis=1).mean())

    target_mean = val_mean(old_spring[:, site_ids])
    lo, hi = 0., 1.
    while val_mean(replay(magnitudes, hi)) < target_mean:
        hi *= 2.
        if hi > 16.:
            raise RuntimeError("Unable to match the spring's mean force.")
    for _ in range(13):
        gain = (lo + hi) / 2.
        matched = replay(magnitudes, gain)
        if val_mean(matched) < target_mean:
            lo = gain
        else:
            hi = gain
    assert abs(val_mean(matched) - target_mean) < .005

    force_variants = dict(motion_jacobian=raw, motion_jacobian_matched=matched)
    predictions = {"motion_jacobian": [first_prediction], "motion_jacobian_matched": []}
    for name, force in force_variants.items():
        inputs = probe_input(force)
        for seed in ((22, 33) if name == "motion_jacobian" else (11, 22, 33)):
            prediction, _, _ = fit(inputs, target, split, seed, args.output / f"{name}_{seed}.pt")
            predictions[name].append(prediction)
    with np.load(args.reference / "predictions.npz") as data:
        np.testing.assert_array_equal(data["target"], target[test])
        np.testing.assert_array_equal(data["clip"], clip[test])
        predictions.update({name: data[name] for name in baselines})

    adjacent = (np.diff(clip[test]) == 0) & (np.diff(step[test]) == 1)
    stationary = np.linalg.norm(displacement[mask], axis=-1).max(axis=1) < MOVING_M
    stats = {name: reference["forces"][name] for name in baselines}
    for name, force in force_variants.items():
        assert np.isfinite(force).all() and np.count_nonzero(force[first]) == 0
        norm = np.linalg.norm(force, axis=-1)
        assert (norm > 1e-6).sum(axis=1).max() <= 3
        assert norm.max() <= 30.0001 and norm.sum(-1).max() <= 60.0001
        stats[name] = force_stats(force[test], rotation[mask][test], previous_delta[test],
                                  adjacent, stationary[test])
        assert stats[name]["slew_max"] <= 150.001
    results = {}
    for name, p in predictions.items():
        rows = [score(target[test], output) for output in p]
        results[name] = dict(
            mean=float(np.mean([row["mean"] for row in rows])),
            groups={k: float(np.mean([row["groups"][k] for row in rows])) for k in GROUPS},
            seeds=rows,
        )
    report = dict(
        reference=str(args.reference), layout=args.layout, training=training, synthesis_seed=args.seed,
        synthesis_target=("applied interval joint and base increments" if args.same_interval else
                          "next joint increment and one-/five-step base increments after application"),
        direction_steps=args.direction_steps, contact_torques=args.contact_torques,
        refit_readout=args.refit_readout,
        selected_variant=selected,
        validation={name: value[0] for name, value in choices.items()},
        amplitude_calibration=dict(gain=gain, raw_val_mean_N=val_mean(raw),
                                   matched_val_mean_N=val_mean(matched), spring_val_mean_N=target_mean),
        test_counts=dict(clips=len(np.unique(clip[test])), frames=int(test.sum())),
        test=results, force=stats,
        confidence_intervals={name: paired_clip_intervals(predictions, target[test], clip[test], reference=name)
                              for name in force_variants},
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "predictions.npz", clip=clip[test], target=target[test], **predictions)
    np.savez_compressed(args.output / "forces.npz", clip=clip, step=step, split=split, **force_variants)
    print("Test", {name: round(row["mean"], 4) for name, row in results.items()}, flush=True)


if __name__ == "__main__":
    main()
