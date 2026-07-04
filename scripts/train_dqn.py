from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mujoco_pusher.dqn import evaluate_policy, save_policy, train_dqn  # noqa: E402
from mujoco_pusher.env import PushEnv  # noqa: E402
from mujoco_pusher.plotting import render_training_curve  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    args = parser.parse_args()

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    env = PushEnv(seed=args.seed)
    policy, history = train_dqn(env, episodes=args.episodes, seed=args.seed)
    metrics = evaluate_policy(PushEnv(seed=args.seed + 1000), policy, args.eval_episodes, args.seed + 1000)
    metrics["training_episodes"] = args.episodes

    policy_path = args.artifact_dir / "dqn_policy.pt"
    curve_path = args.artifact_dir / "training_curve.csv"
    curve_png_path = args.artifact_dir / "training_curve.png"
    metrics_path = args.artifact_dir / "training_metrics.json"
    save_policy(policy_path, policy, env.observation_size, env.action_size)
    with curve_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    render_training_curve(curve_path, curve_png_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    recent = history[-min(25, len(history)) :]
    recent_success_rate = sum(int(row["success"]) for row in recent) / max(len(recent), 1)
    print(f"trained_episodes={args.episodes}")
    print(f"recent_train_success_rate={recent_success_rate:.3f}")
    print(f"eval_success_rate={metrics['success_rate']:.3f}")
    print(f"mean_final_cube_target_error_m={metrics['mean_final_cube_target_error_m']:.3f}")
    print(f"device={metrics['device']}")
    print(f"policy={policy_path}")
    print(f"curve={curve_png_path}")
    print(f"metrics={metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
