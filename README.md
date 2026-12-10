# Swarmproject

Write a robot’s behavior in JAX in `policy.py`. The exporter evaluates that behavior for each possible neighbor count and writes the resulting wheel speeds into a Buzz lookup table. In ARGoS3, each simulated Khepera IV robot reads its own sensors and uses that table to drive.

## First run with Docker (Mac, Windows, or Linux)

Install Git and start Docker with the Compose plugin. Docker Desktop includes Compose. The image includes `uv`, so Docker users do not need to install it locally. On Windows, use Linux containers. [Get Git](https://git-scm.com/downloads) · [Get Docker](https://docs.docker.com/get-started/get-docker/)

```sh
git clone https://github.com/B-grande/Swarmproject.git
cd Swarmproject
docker compose run --build --rm simulator
```

If you already cloned the repo, run just the last command from the folder containing `compose.yaml`. The first build installs Python 3.13, JAX, ARGoS3, Buzz, and the Khepera IV plugin inside the image. The simulation runs in the terminal for ten simulated seconds. With the starter policy, all four robots should report three neighbors and wheel speeds of 4 and 4 cm/s.

Run the same command after editing your code. `--build` picks up your edits and reuses cached dependencies. `--rm` removes the finished container.

## Write a behavior in JAX

Edit `wheel_speeds(neighbor_count)` in `policy.py`. Its input is one robot’s neighbor count. Return two finite scalar speeds in cm/s, left wheel first. For example, to make robots stop when they hear at least two neighbors, replace the function with:

```python
def wheel_speeds(neighbor_count):
    speed = jnp.where(neighbor_count >= 2, 0.0, 4.0)
    return speed, speed
```

Keep the existing `import jax.numpy as jnp`. Run the Docker command again. In the default arena, each robot should report three neighbors and wheel speeds of 0 and 0.

| Step | What happens |
| --- | --- |
| Export | `export_buzz.py` uses `jax.vmap` to evaluate counts 0 through `MAX_NEIGHBORS` (3 by default). It writes one row per count to `build/wheel_policy.bzz`. |
| Compile | `bzzc` compiles `controllers/main.bzz`, including the generated table, into `build/main.bo`. |
| Simulate | Each tick, the Buzz controller calls `neighbors.count()`, selects a row, and passes its speeds to `set_wheels()`. Counts above the limit use the last row. |

Make behavior edits in Python because each export regenerates the table. This interface supports deterministic decisions based on the current neighbor count. A policy that uses distance, memory, or randomness needs corresponding changes to the exporter and Buzz controller. Edit `experiments/demo.argos` to change the arena, robot count, radio range, or duration.

## Run the graphical simulator locally (macOS or Linux)

Check whether `uv` is installed: run `uv --version`. If the command is not found, run `brew install uv` on macOS with Homebrew, or follow the [official uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/) for macOS or Linux. Confirm `uv --version` prints a version before continuing.

You also need `make` and the native simulator tools. Install [ARGoS3](https://github.com/ilpincy/argos3) with Qt-OpenGL support, then [Buzz](https://github.com/NESTLab/Buzz) with ARGoS integration, then the [Khepera IV simulator plugin](https://github.com/ilpincy/argos3-kheperaiv) with Buzz support.

From the repo root, set up Python once:

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
make run
```

In the ARGoS simulation window (not the Buzz editor), press **F2** for the top-down arena view or **F1** to return to the default view. On a Mac, you may need to hold **Fn** with the function key. Press **Play** to run the simulation. Once `.venv` is set up, `make run` uses it automatically, even in a new terminal. Use `make export` to inspect the generated Buzz table, `make build` to compile it, or `make run` to rebuild and open the GUI.

## Replay the localization baselines (JAX)

With the Python environment active, run `make view-plot` from the repo root to replay the sample trial and open its plot in your image viewer. Use `make plot` to save the plot without opening a window. These targets read `experiments/trail.json` and write `build/estimates.json` and `build/localization.png`; `make build` and `make run` do not run the replay.

To replay a different trial, pass its path to `python baselines.py` and redirect the output to `estimates.json`, then run `python plot_estimates.py`. To check the estimators, run `python -m unittest -v test_baselines`.

Both estimators replay the same trial, starting from the same poses and covariance. JAX predicts each robot’s motion from body-frame odometry; only the full-communication estimator applies the available pairwise ranges. With no ranges, the correction leaves the prediction unchanged. The plot is written to `build/localization.png`. The example trial is synthetic; these commands do not record a live ARGoS run.

## Reproduce the six-robot recovery experiment

Install `uv`, `make`, ARGoS3, Buzz, and the Khepera IV plugin as described in the local setup section above. From a fresh checkout, run:

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
make recovery
```

With the environment already set up, just run `make recovery`.

The experiment runs 40 matched seeds (42–81). For each seed, the random and geometry-aware selectors replay the same six-robot trial at budgets of 0, 1, 2, 4, and 8 packet attempts per tick. Cross-group packets are dropped on ticks 30–59. Communication resumes at tick 60.

A trial recovers when both the whole-swarm position error (E) and the between-group drift (D) are at or below 0.10 m for three consecutive ticks within ticks 60–79. Tick 60 counts as update 1, so the earliest confirmation is update 3. A trial fails if it reaches the end of the window without confirmation.

| Output | Contents |
| --- | --- |
| `build/recovery-example.png` | Error over time for both selectors at seed 42 and budget 2. |
| `build/recovery-failure.png` | Failure percentage by packet budget, with odometry-only and full-communication baselines. |
| `build/recovery-outcomes.csv` | One row per seed and replay, with failure status and confirmation update. The update is blank for failed trials. |
| `build/recovery-packets.csv` | Delivered packet counts by robot pair during ticks 60–79, for each seed and selector at budget 2. |

## Check your code and push

Ruff checks the Python source for issues such as undefined names and unused imports. Its rules are in `ruff.toml`. With uv installed, run the same pinned version as GitHub:

```sh
uvx ruff@0.17.5 check --no-cache .
```

After you commit and push, open **GitHub → Actions → Swarm simulation**. The workflow in `.github/workflows/simulation.yml` runs on pushes and pull requests. It runs Ruff first. If lint passes, two jobs build the Docker image and run the experiment on Linux AMD64 and ARM64. Green simulation checks mean the demo built and completed on both architectures. Use the robot output to check that your behavior does what you intended.
