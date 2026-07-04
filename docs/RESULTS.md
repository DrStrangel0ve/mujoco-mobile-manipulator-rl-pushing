# Results

## Current Policy

The checked-in DQN policy was trained for 450 episodes and evaluated on 100 held-out randomized episodes.

| Metric | Value |
| --- | ---: |
| Success rate | 0.73 |
| Mean reward | 8.1198 |
| Mean steps | 45.39 |
| Mean final cube-target error | 0.1961 m |
| Device | CPU |

## Domain Randomization

Each reset randomizes:

- Cube mass.
- Floor/cube friction.
- Cube pose.
- Target pose.
- Pusher pose behind the cube relative to the target direction.

## Baseline Sanity Check

A simple expert direction policy succeeded in 75% of 20 randomized episodes. The learned DQN policy reached 73% over a larger 100-episode held-out evaluation, which is a reasonable first shipped result for the compact environment.

## Next Improvements

- Run multi-seed training and report mean/std success.
- Add PPO or SAC baseline for comparison.
- Use rendered camera observations instead of state vectors.
- Try CUDA PyTorch or Kaggle for larger sweeps.
