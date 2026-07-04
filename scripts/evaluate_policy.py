from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mujoco_pusher.dqn import evaluate_policy, load_policy  # noqa: E402
from mujoco_pusher.env import PushEnv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=PROJECT_ROOT / "artifacts" / "dqn_policy.pt")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "eval_metrics.json")
    args = parser.parse_args()

    policy = load_policy(args.policy)
    metrics = evaluate_policy(PushEnv(seed=args.seed), policy, args.episodes, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"metrics={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
