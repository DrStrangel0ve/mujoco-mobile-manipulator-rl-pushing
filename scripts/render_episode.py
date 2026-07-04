from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mujoco_pusher.dqn import load_policy, select_action  # noqa: E402
from mujoco_pusher.env import PushEnv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=PROJECT_ROOT / "artifacts" / "dqn_policy.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "eval_episode.gif")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--max-frames", type=int, default=90)
    args = parser.parse_args()

    env = PushEnv(seed=args.seed)
    policy = load_policy(args.policy)
    obs = env.reset(seed=args.seed)
    renderer = mujoco.Renderer(env.model, height=360, width=480)
    frames: list[Image.Image] = []
    for frame_index in range(args.max_frames):
        renderer.update_scene(env.data)
        pixels = renderer.render()
        if frame_index % 2 == 0:
            frames.append(Image.fromarray(np.asarray(pixels)))
        action = select_action(policy, obs.vector, 0.0, env.rng, next(policy.parameters()).device)
        outcome = env.step(action)
        obs = outcome.observation
        if outcome.terminated:
            break
    renderer.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.output, save_all=True, append_images=frames[1:], duration=70, loop=0)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
