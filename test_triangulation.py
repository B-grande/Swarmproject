"""Compare random and geometry-aware range selection at the same packet budget."""

from functools import partial

import jax
import jax.numpy as jnp

from baselines import run_baselines
from outage import delivered_ids


def random_ids(key, pairs, budget):
    """Pick distinct sample IDs uniformly using this tick's random key."""
    count = min(budget, len(pairs))
    return jax.random.permutation(key, len(pairs))[:count].tolist()


def geometry_ids(xy, pairs, budget, sigma, eta, *, first=None):
    """Greedily pick samples, optionally starting with a required sample index."""
    count = min(budget, len(pairs))
    if count == 0:
        return []

    # Break ties by robot pair, then by original order for repeated pairs.
    order = sorted(range(len(pairs)), key=lambda k: tuple(sorted(pairs[k])))
    i, j = jnp.asarray([pairs[k] for k in order]).T

    delta = xy[i] - xy[j]
    length = jnp.linalg.norm(delta, axis=1, keepdims=True)
    direction = delta / jnp.where(length > 0, length, 1)

    eye = jnp.eye(len(xy), dtype=xy.dtype)
    edges = eye[i] - eye[j]
    rows = (edges[:, :, None] * direction[:, None, :]).reshape(len(pairs), -1)

    inverse_info = jnp.eye(xy.size, dtype=xy.dtype) / eta
    available = jnp.ones(len(pairs), dtype=bool)
    chosen = []

    for _ in range(count):
        v = rows @ inverse_info
        denom = sigma**2 + jnp.sum(rows * v, axis=1)
        gain = jnp.sum(v * v, axis=1) / denom

        if first is not None and not chosen:
            k = order.index(first)
        else:
            best = jnp.max(jnp.where(available, gain, -jnp.inf))
            tied = available & jnp.isclose(gain, best, rtol=1e-12, atol=0)
            k = int(jnp.argmax(tied))

        chosen.append(order[k])
        inverse_info = inverse_info - jnp.outer(v[k], v[k]) / denom[k]
        available = available.at[k].set(False)

    return chosen


def compare(trial, group_a, start, reconnect, budget, seed=42, eta=1.0):
    """Replay both policies and return their estimates and per-tick packet logs."""
    ids = trial["robot_ids"]
    group_a = set(group_a)

    if not group_a or not group_a < set(ids):
        raise ValueError("group_a must be a nonempty, proper subset of robot_ids")
    if not 1 <= start < reconnect:
        raise ValueError("Expected 1 <= start < reconnect")
    if budget < 0 or eta <= 0 or trial["range_std"] <= 0:
        raise ValueError("Expected a nonnegative budget and positive eta and range_std")

    group = {i for i, name in enumerate(ids) if name in group_a}
    key = jax.random.key(seed)
    logs = {"random": [], "geometry_aware": []}

    def select(mode, tick, poses, pairs):
        if mode == "random":
            tick_key = jax.random.fold_in(key, tick)
            attempted = random_ids(tick_key, pairs, budget)
        else:
            attempted = geometry_ids(
                poses[:, :2], pairs, budget, trial["range_std"], eta
            )

        delivered = delivered_ids(tick, pairs, attempted, group, start, reconnect)
        logs[mode].append({
            "tick": tick,
            "attempted": attempted,
            "delivered": delivered,
        })
        return delivered

    selectors = {mode: partial(select, mode) for mode in logs}
    return run_baselines(trial, selectors), logs
