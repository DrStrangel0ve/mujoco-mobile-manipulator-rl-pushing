# Compute Notes

MuJoCo physics runs on CPU, and this project is intentionally small enough to train without a cloud bill.

## Local Status From This Run

- MuJoCo is installed locally.
- PyTorch is installed locally, but the detected build is CPU-only.
- The DQN trainer automatically uses CUDA if `torch.cuda.is_available()` returns true.
- The 450-episode checked-in policy was trained on the CPU path.
- The RTX 3080 Ti was idle after the run, with no active CUDA training process reported by `nvidia-smi`.

## When To Use The RTX 3080 Ti

Use the local GPU after installing a CUDA-enabled PyTorch build. Useful next steps:

- Larger DQN/PPO sweeps.
- Multiple seeds for confidence intervals.
- Vision-based observations rendered from MuJoCo frames.

## When To Use Kaggle

Kaggle is useful if local PyTorch remains CPU-only or the desktop GPU is busy with Isaac Sim. Good Kaggle jobs for this project:

- Run 5-10 random seeds for the DQN trainer.
- Compare fixed-physics versus randomized training.
- Try a larger neural policy or PPO baseline.

For Kaggle, keep outputs portable:

- `dqn_policy.pt`
- `training_curve.csv`
- `training_curve.png`
- `training_metrics.json`
- `eval_metrics.json`
