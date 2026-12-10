"""Evaluate the JAX policy and write the wheel commands as a Buzz table."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from policy import MAX_NEIGHBORS, drive_straight


def export():
    if type(MAX_NEIGHBORS) is not int or MAX_NEIGHBORS < 0:
        raise ValueError("MAX_NEIGHBORS must be a nonnegative integer")

    counts = jnp.arange(MAX_NEIGHBORS + 1, dtype=jnp.int32)
    left, right = jax.vmap(drive_straight)(counts)
    wheels = np.asarray(jnp.stack((left, right), axis=-1))
    if wheels.shape != (len(counts), 2) or wheels.dtype.kind not in "fiu":
        raise ValueError("wheel_speeds must return two real scalar speeds per robot")
    wheels = wheels.astype(np.float32)
    if not np.isfinite(wheels).all():
        raise ValueError("Every wheel speed must be finite")

    lines = ["# Generated from policy.py", "function make_policy() {", "   var rows = {}"]
    for count, pair in enumerate(wheels):
        # Buzz accepts decimal float literals. Avoid scientific notation.
        l_speed, r_speed = [np.format_float_positional(v, trim="0") for v in pair]
        lines.append(f"   rows[{count}] = {{ .left = {l_speed}, .right = {r_speed} }}")
        print(f"{count} neighbors -> left {l_speed}, right {r_speed} cm/s")
    lines.extend(["   return rows", "}", ""])
    output = Path("build/wheel_policy.bzz")
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    export()
