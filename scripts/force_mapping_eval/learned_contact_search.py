"""Select contact subsets by motion reconstruction with direction-aligned forces."""

from itertools import combinations

import numpy as np
import torch
from torch import nn

from scripts.force_mapping_eval.evaluate_v2 import GROUPS
from scripts.surface_contact_study.fixed8_learned_force import Refiner, readout, select_windows


def recover_aligned8(solver, blocks, state, target, step, displacement, cached):
    """Re-run the original selector and check that it explains the cached contacts."""
    tensor = lambda x: torch.as_tensor(x, device="cuda")
    pose = tensor((state - np.asarray(solver["state_mean"], np.float32))
                  / np.asarray(solver["state_scale"], np.float32))
    motion = tensor(target / np.asarray(solver["target_scale"], np.float32))
    weights = tensor(np.asarray(solver["group_weights"], np.float32))
    delta = tensor(displacement)
    reset = tensor(step == 0)
    prev = (torch.arange(len(pose), device="cuda") - 1).clamp_min(0)
    source = torch.cat((pose[prev], motion.clamp(-8., 8.),
                        (delta.flatten(1) * 40.).clamp(-4., 4.)), dim=1)
    refiner = Refiner(source.shape[1], 0, 1.5, solver["hidden"]).cuda()
    refiner.load_state_dict(solver["generator"])
    reader = readout(pose.shape[1] + 24, solver["hidden"], solver["reader"], "cuda")
    enabled = torch.ones_like(delta[:, :, 0], dtype=torch.bool)
    with torch.no_grad():
        force = refiner(source, delta, enabled, (~reset).float())
    mask = select_windows(tensor(blocks), enabled, force, pose, motion, weights, reader,
                          0, compact=True, reset=reset, length=solver["block"],
                          probe_steps=solver["probe_steps"], apply_switch=False).cpu().numpy()
    assert np.all((np.linalg.norm(cached, axis=-1) <= 1e-6) | mask)
    start, end, count = blocks.T
    np.testing.assert_array_equal(mask.sum(axis=-1), np.repeat(count, end - start))
    return mask[start]


def fit_selector(state, target, split, step, delta, layouts, directory):
    """Fit a single ranking model for layouts outside the original 8KP cache."""
    torch.manual_seed(20261127)
    train, val = split == 0, split == 1
    center = state[train].mean(0)
    scale = np.maximum(state[train].std(0), .01)
    coordinate = np.zeros(target.shape[1], np.float32)
    weights = np.ones_like(coordinate)
    for sl in GROUPS.values():
        coordinate[sl] = max(float(np.sqrt(np.square(target[train, sl]).mean())), .0005)
        weights[sl] = (sl.stop - sl.start)**-.5
    tensor = lambda x: torch.as_tensor(x, device="cuda")
    state, target, delta, weights = map(tensor, ((state-center)/scale, target/coordinate, delta, weights))
    prev = (torch.arange(len(state), device="cuda") - 1).clamp_min(0)
    source = torch.cat((state[prev], target.clamp(-8., 8.),
                        (delta.flatten(1) * 40.).clamp(-4., 4.)), dim=1)
    points = delta.shape[1]
    generator = nn.Sequential(nn.Linear(source.shape[1], 384), nn.SiLU(),
                              nn.Linear(384, 384), nn.SiLU(), nn.Linear(384, points)).cuda()
    reader = nn.Sequential(nn.Linear(state.shape[1] + points * 3, 384), nn.SiLU(),
                           nn.Linear(384, 384), nn.SiLU(), nn.Linear(384, target.shape[1])).cuda()
    optimizer = torch.optim.AdamW([*reader.parameters(), *generator.parameters()], lr=.001)
    norm = delta.norm(dim=-1)
    unit = delta / norm.clamp_min(1e-8)[..., None]
    cap = (160. * norm).clamp_max(1.5) * tensor(step != 0)[:, None]
    train_rows, val_rows = (tensor(np.flatnonzero(partition)) for partition in (train, val))
    sample_pools = [tensor(layouts[k]) for k in ("3kp", "whole_body")]

    def draw_mask(rows):
        count = torch.randint(1, 4, (len(rows), 1), device="cuda")
        arms = torch.arange(3, device="cuda") < count
        selections = [
            pool[torch.rand((len(rows), len(pool)), device="cuda").topk(3, dim=1).indices]
            for pool in sample_pools
        ]
        slots = torch.where((torch.arange(len(rows), device="cuda") % 2 == 0)[:, None], *selections)
        return torch.zeros((len(rows), points), device="cuda").scatter_(1, slots, arms.float())

    def loss(rows, support):
        mag = generator(source[rows]).sigmoid() * cap[rows] * support
        force = mag[..., None] * unit[rows]
        prediction = reader(torch.cat((state[rows], force.flatten(1)*2.), dim=1))
        return ((prediction - target[rows])*weights).square().mean() + .001*force.square().mean()

    fixed_val = draw_mask(val_rows)
    best, stale = float("inf"), 0
    for epoch in range(100):
        for rows in train_rows[torch.randperm(len(train_rows), device="cuda")].split(1024):
            error = loss(rows, draw_mask(rows))
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            optimizer.step()
        with torch.no_grad():
            score = float(loss(val_rows, fixed_val))
        if score < best - 1e-6:
            best, stale = score, 0
            saved = [{k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                     for model in (generator, reader)]
        else:
            stale += 1
        if stale == 12:
            break
    torch.save(dict(generator=saved[0], reader=saved[1], epoch=epoch + 1,
                    state_mean=center, state_scale=scale, target_scale=coordinate,
                    validation_loss=best), directory / "layout_selector.pt")
    for model, weights_dict in zip((generator, reader), saved):
        model.load_state_dict(weights_dict)
        model.eval().requires_grad_(False)
    with torch.no_grad():
        initial = generator(source).sigmoid() * cap
    return state, target, weights, unit, initial, reader


def score_subsets(rows, sites, model, steps=12):
    state, target, weights, unit, initial, reader = model
    inside = torch.zeros((sites.shape[0], sites.shape[1], initial.shape[1]),
                         device="cuda").scatter_(2, sites, 1.)
    magnitude = initial[rows, None] * inside[:, None]
    direction = unit[rows, None] * inside[:, None, :, :, None]
    pose = state[rows, None].expand(-1, -1, sites.shape[1], -1)
    goal = target[rows, None]
    with torch.enable_grad():
        amplitude = nn.Parameter(magnitude.clone())
        optimizer = torch.optim.Adam([amplitude], lr=.05)
        for _ in range(steps):
            force = direction * amplitude[..., None]
            prediction = reader(torch.cat((pose, force.flatten(-2) * 2.), dim=-1))
            error = ((prediction - goal) * weights).square().mean()
            loss = error + .0001 * (amplitude - magnitude).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                amplitude.clamp_(0., 1.5)
    with torch.no_grad():
        force = direction * amplitude[..., None]
        prediction = reader(torch.cat((pose, force.flatten(-2) * 2.), dim=-1))
        return ((prediction-goal)*weights).square().mean((1, 3))


def select_layout(blocks, pool, model, batch_size=24):
    """Enumerate small layouts and shortlist full-body contacts by singleton score."""
    cuda = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.long)
    result = np.full((len(blocks), 3), -1, dtype=np.int64)
    candidates = cuda(pool)
    for count in (1, 2, 3):
        subsets = cuda(list(combinations(range(min(len(pool), 8)), count)))
        windows = np.flatnonzero(blocks[:, 2] == count)
        if not len(windows):
            continue
        for batch in np.array_split(windows, (len(windows) + batch_size - 1) // batch_size):
            start, end = cuda(blocks[batch, :2]).T
            probes = torch.minimum(start[:, None] + torch.arange(0, 40, 4, device="cuda"),
                                   end[:, None] - 1)
            pool_rows = candidates.expand(len(batch), -1)
            if len(pool) > 8:
                singleton = score_subsets(probes, pool_rows[..., None], model)
                pool_rows = pool_rows.gather(1, singleton.topk(8, largest=False).indices)
            options = pool_rows[:, subsets]
            cost = score_subsets(probes, options, model)
            result[batch, :count] = options[torch.arange(len(batch), device="cuda"),
                                           cost.argmin(1)].cpu().numpy()
    return result
