"""Increase aligned force amplitudes without adding contacts or changing directions."""
import numpy as np


def rescale_aligned_forces(world, lengths, gain, *, point_cap=30., total_cap=60., step_cap=3.):
    """Limit changes in world coordinates while retaining each prescribed force ray.

    The backward pass finds the largest amplitude from which a feasible suffix
    exists. The forward pass then grows each force as much as the executed
    previous force and that suffix allow.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    if (world.ndim != 3 or world.shape[-1] != 3 or lengths.ndim != 1 or
            (lengths <= 0).any() or lengths.sum() != len(world)):
        raise ValueError("Expected contiguous force clips with valid frame counts")
    if not all(np.isfinite(x) and x > 0. for x in (gain, point_cap, total_cap, step_cap)):
        raise ValueError("Force gain and limits must be positive and finite")
    if not len(world):
        return world.copy()

    starts = np.cumsum(lengths) - lengths
    frame = np.arange(lengths.max())
    valid = frame[None, :] < lengths[:, None]
    index = np.minimum(starts[:, None] + frame, (starts + lengths - 1)[:, None])
    force = world[index].astype(np.float64)
    norm = np.linalg.norm(force, axis=-1)
    direction = np.divide(force, norm[..., None], out=np.zeros_like(force), where=norm[..., None] > 0.)
    axes = np.sum(direction[:, 1:] * direction[:, :-1], axis=-1).clip(-1., 1.)
    limit = np.minimum(norm * gain, point_cap)
    limit *= np.minimum(1., total_cap / np.maximum(limit.sum(axis=-1, keepdims=True), 1e-12))
    limit[~valid] = 0.
    limit[:, 0] = np.minimum(limit[:, 0], step_cap)

    # A small numerical margin keeps the float32 replay inside the physics cap.
    budget = step_cap * (1. - 1e-5)
    budget_sq = budget ** 2
    for t in range(limit.shape[1] - 2, -1, -1):
        nxt = limit[:, t + 1]
        cosine = np.maximum(axes[:, t], 0.)
        sine_sq = np.maximum(1. - cosine ** 2, 0.)
        tangent = budget / np.sqrt(np.maximum(sine_sq, 1e-16))
        projection = nxt * cosine
        intersection = projection + np.sqrt(np.maximum(budget_sq - nxt ** 2 * sine_sq, 0.))
        reachable = np.where(tangent * cosine <= nxt, tangent, intersection)
        # No fictitious outgoing edge is imposed on the last frame of a clip.
        limit[:, t] = np.where(valid[:, t + 1, None], np.minimum(limit[:, t], reachable), limit[:, t])

    actual = np.empty_like(limit)
    actual[:, 0] = np.minimum(limit[:, 0], budget)
    for t in range(1, limit.shape[1]):
        prev = actual[:, t - 1]
        cosine = axes[:, t - 1]
        perpendicular_sq = prev ** 2 * (1. - cosine ** 2)
        intersection = prev * cosine + np.sqrt(np.maximum(budget_sq - perpendicular_sq, 0.))
        actual[:, t] = np.maximum(0., np.minimum(limit[:, t], intersection))
    return (actual[..., None] * direction)[valid].astype(world.dtype)
