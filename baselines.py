"""Replay noisy body-frame odometry and robot-to-robot ranges."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.scipy.linalg import block_diag


def wrap(angle):
    return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi


def _move(pose, motion):
    x, y, theta = pose
    forward, sideways, turn = motion
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.stack([
        x + c * forward - s * sideways,
        y + s * forward + c * sideways,
        wrap(theta + turn),
    ])


@jax.jit
def _predict(poses, P, motion, odom_std):
    result = jax.vmap(_move)(poses, motion)

    # Each robot moves independently, but the prior can correlate different robots.
    F_blocks, G_blocks = jax.vmap(jax.jacfwd(_move, argnums=(0, 1)))(poses, motion)
    F = block_diag(*F_blocks)
    Q_blocks = G_blocks @ jnp.diag(odom_std**2) @ G_blocks.mT
    return result, F @ P @ F.T + block_diag(*Q_blocks)


@jax.enable_x64(True)
def predict(poses, P, odometry, odom_std):
    """Predict joint poses and covariance from one step of body-frame motion."""
    poses = jnp.asarray(poses, dtype=jnp.float64)
    motion = jnp.asarray(odometry, dtype=jnp.float64)
    if motion.shape != poses.shape:
        raise ValueError("Expected one [forward, sideways, turn] per robot")

    return _predict(
        poses,
        jnp.asarray(P, dtype=jnp.float64),
        motion,
        jnp.asarray(odom_std, dtype=jnp.float64),
    )


@jax.jit
def _correct(poses, P, pairs, measured, range_std):
    i, j = pairs.T
    delta = poses[i, :2] - poses[j, :2]
    distance = jnp.linalg.norm(delta, axis=1)

    # A coincident pair has no defined range direction.
    direction = delta / jnp.where(distance > 0, distance, 1)[:, None]
    rows = jnp.arange(measured.size)
    H = jnp.zeros((measured.size, *poses.shape), dtype=poses.dtype)
    H = H.at[rows, i, :2].add(direction).at[rows, j, :2].add(-direction)
    H = H.reshape(measured.size, poses.size)

    R = jnp.eye(measured.size) * range_std**2
    PHt = P @ H.T
    K = jnp.linalg.solve(H @ PHt + R, PHt.T).T
    result = poses + (K @ (measured - distance)).reshape(poses.shape)
    result = result.at[:, 2].set(wrap(result[:, 2]))

    # Joseph form updates the full covariance, including cross-robot correlations.
    A = jnp.eye(poses.size) - K @ H
    updated = A @ P @ A.T + K @ R @ K.T
    return result, (updated + updated.T) / 2


@jax.enable_x64(True)
def correct_ranges(poses, P, ranges, range_std):
    """Apply one joint EKF update. Each range is (robot index, robot index, meters)."""
    if len(ranges) == 0:
        return poses, P
    if range_std <= 0:
        raise ValueError("range_std must be positive")

    pairs = jnp.asarray([(i, j) for i, j, _ in ranges], dtype=jnp.int32)
    measured = jnp.asarray([z for _, _, z in ranges], dtype=jnp.float64)
    return _correct(
        jnp.asarray(poses, dtype=jnp.float64),
        jnp.asarray(P, dtype=jnp.float64),
        pairs,
        measured,
        range_std,
    )


@jax.enable_x64(True)
def run_baselines(trial, selectors=None):
    """Replay each mode from the same initial estimate using its delivered ranges."""
    ids = trial["robot_ids"]
    index = {name: i for i, name in enumerate(ids)}
    initial = jnp.asarray(trial["initial_poses"], dtype=jnp.float64)

    if initial.shape != (len(ids), 3) or len(index) != len(ids):
        raise ValueError("Expected one initial pose per unique robot ID")

    initial_std = jnp.asarray(trial["initial_std"], dtype=jnp.float64)
    prior = jnp.diag(jnp.tile(initial_std**2, len(ids)))

    def snapshot(step, poses, P):
        return {
            "step": step,
            "poses": poses.tolist(),
            "covariance": P.tolist(),
        }

    if selectors is None:
        selectors = {
            "odometry_only": lambda tick, poses, pairs: (),
            "full_communication": lambda tick, poses, pairs: range(len(pairs)),
        }

    output = {"robot_ids": ids}

    for mode, select in selectors.items():
        poses, P = initial, prior
        history = [snapshot(0, poses, P)]

        for step, data in enumerate(trial["steps"], start=1):
            poses, P = predict(poses, P, data["odometry"], trial["odom_std"])

            samples = data["ranges"]
            pairs = [(index[a], index[b]) for a, b, _ in samples]
            delivered = select(step, poses, pairs)

            ranges = [(*pairs[i], samples[i][2]) for i in sorted(delivered)]
            poses, P = correct_ranges(poses, P, ranges, trial["range_std"])
            history.append(snapshot(step, poses, P))

        output[mode] = history

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()

    trial = json.loads(args.trial.read_text())
    print(json.dumps(run_baselines(trial), allow_nan=False))
