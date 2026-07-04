# MuJoCo Mobile Manipulator RL Pushing

A compact MuJoCo robotics/RL project where a planar mobile pusher learns to move a cube to a target under randomized mass, friction, and start poses.

This is designed as the fast RL counterpart to the Isaac Sim warehouse project: Isaac proves high-fidelity multi-sensor robotics, while this project proves custom environment design, contact-rich simulation, domain randomization, and a learned control policy.

![MuJoCo DQN pushing overview](artifacts/portfolio_hero.png)

## Project Goal

Train a learned policy that drives robot action in MuJoCo:

- Robot: a two-axis planar pusher controlled by x/y motor forces.
- Object: a dynamic cube with randomized mass and floor friction.
- Task: push the cube into a circular target region.
- Model: DQN policy over discrete push directions.
- Metrics: success rate, reward, episode length, and final cube-target error.

## Quickstart

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts\train_dqn.py --episodes 200 --eval-episodes 40 --seed 7
python scripts\evaluate_policy.py --policy artifacts\dqn_policy.pt --episodes 50 --seed 100
python scripts\render_episode.py --policy artifacts\dqn_policy.pt --output artifacts\eval_episode.gif
python scripts\render_portfolio_images.py --policy artifacts\dqn_policy.pt --seed 100
```

## Current Artifacts

After training, the scripts write:

- `artifacts/dqn_policy.pt`
- `artifacts/training_curve.csv`
- `artifacts/training_curve.png`
- `artifacts/training_metrics.json`
- `artifacts/eval_metrics.json`
- `artifacts/eval_episode.gif`
- `artifacts/eval_still.png`
- `artifacts/portfolio_hero.png`

## Current Results

The current checked-in policy was trained for 450 episodes on the CPU-safe local path and evaluated on 100 held-out randomized episodes:

| Metric | Value |
| --- | ---: |
| Held-out success rate | 73% |
| Mean reward | 8.1198 |
| Mean episode length | 45.39 steps |
| Mean final cube-target error | 0.1961 m |
| Training device | CPU PyTorch |

![Training curve](artifacts/training_curve.png)

![Evaluation episode](artifacts/eval_episode.gif)

## Visual Tour

The still below is rendered directly from MuJoCo using the checked-in policy. It gives the repo a quick physical read: blue pusher, orange cube, green target, and a bounded contact arena.

![MuJoCo evaluation still](artifacts/eval_still.png)

## Why This Is Internship-Legit

- It uses MuJoCo for contact dynamics instead of a hand-written toy physics loop.
- The policy is learned with reinforcement learning and directly controls robot forces.
- Domain randomization is built into reset: mass, friction, cube pose, pusher pose, and target pose vary across episodes.
- Evaluation is separated from training and reports held-out success rate.
- The environment, model, scripts, metrics, and tests are small enough for a reviewer to run.

## Compute Notes

MuJoCo physics runs on CPU. The DQN trainer uses CUDA automatically if `torch.cuda.is_available()` is true; the current local Python environment has CPU-only PyTorch, so this project also includes a CPU-safe training path. For heavier sweeps, the same scripts can run in a Kaggle notebook after installing `mujoco`.

## Resume Bullet

- Built a custom MuJoCo contact-pushing environment and trained a DQN policy to control a planar mobile pusher under randomized cube mass, friction, and start poses, reporting held-out success rate, reward curves, and final target error.
