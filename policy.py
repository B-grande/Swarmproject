"""Wheel speeds in cm/s for a robot with the given number of neighbors."""

import jax.numpy as jnp


# Counts above this limit use the last row of the exported policy.
MAX_NEIGHBORS = 3


def wheel_speeds(neighbor_count):
    """With fewer than two neighbors, drive in an arc. Otherwise go straight."""
    left = jnp.where(neighbor_count < 2, 2.0, 4.0)
    right = jnp.float32(4.0)
    return left, right

def drive_straight(neighbor_count):
    left = jnp.float32(2.0)
    right = jnp.float32(2.0)
    return left, right