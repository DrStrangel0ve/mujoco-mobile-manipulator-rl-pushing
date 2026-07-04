from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mujoco_pusher.dqn import load_policy, select_action  # noqa: E402
from mujoco_pusher.env import PushEnv  # noqa: E402


def render_success_still(policy_path: Path, seed: int, output: Path) -> Image.Image:
    env = PushEnv(seed=seed)
    policy = load_policy(policy_path)
    device = next(policy.parameters()).device
    obs = env.reset(seed=seed)
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    frame = None
    for _ in range(env.max_steps):
        renderer.update_scene(env.data)
        frame = Image.fromarray(np.asarray(renderer.render()))
        action = select_action(policy, obs.vector, 0.0, env.rng, device)
        outcome = env.step(action)
        obs = outcome.observation
        if outcome.terminated:
            renderer.update_scene(env.data)
            frame = Image.fromarray(np.asarray(renderer.render()))
            break
    renderer.close()
    if frame is None:
        raise RuntimeError("No MuJoCo frame rendered.")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.save(output)
    return frame


def paste_image_card(
    canvas: Image.Image,
    image_path: Path,
    box: tuple[int, int, int, int],
    title: str,
    font: ImageFont.ImageFont,
) -> None:
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, radius=18, fill="#ffffff", outline="#cbd5e1", width=2)
    draw.text((box[0] + 18, box[1] + 14), title, fill="#111827", font=font)
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((box[2] - box[0] - 36, box[3] - box[1] - 58))
    x = box[0] + (box[2] - box[0] - image.width) // 2
    y = box[1] + 46 + (box[3] - box[1] - 58 - image.height) // 2
    canvas.paste(image, (x, y))


def metric_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    value: str,
    caption: str,
    font: ImageFont.ImageFont,
) -> None:
    draw.rounded_rectangle(box, radius=16, fill="#ffffff", outline="#cbd5e1", width=2)
    draw.text((box[0] + 18, box[1] + 14), label, fill="#475569", font=font)
    draw.text((box[0] + 18, box[1] + 44), value, fill="#0f172a", font=font)
    draw.text((box[0] + 18, box[1] + 76), caption, fill="#64748b", font=font)


def render_hero(artifact_dir: Path) -> Path:
    font = ImageFont.load_default()
    metrics = json.loads((artifact_dir / "eval_metrics.json").read_text(encoding="utf-8"))
    canvas = Image.new("RGB", (1500, 900), "#edf2f7")
    draw = ImageDraw.Draw(canvas)
    draw.text((48, 32), "MuJoCo DQN contact pushing", fill="#0f172a", font=font)
    draw.text((48, 54), "A learned policy controls a planar pusher under randomized mass, friction, and starts.", fill="#475569", font=font)
    paste_image_card(canvas, artifact_dir / "eval_still.png", (48, 96, 902, 600), "policy in MuJoCo", font)
    paste_image_card(canvas, artifact_dir / "training_curve.png", (932, 96, 1452, 360), "training dynamics", font)
    paste_image_card(canvas, artifact_dir / "eval_episode.gif", (932, 388, 1452, 600), "evaluation episode", font)
    metric_card(
        draw,
        (48, 650, 348, 824),
        "held-out success",
        f"{metrics['success_rate'] * 100:.0f}%",
        f"{metrics['episodes']} randomized episodes",
        font,
    )
    metric_card(
        draw,
        (386, 650, 686, 824),
        "mean final error",
        f"{metrics['mean_final_cube_target_error_m']:.3f} m",
        "cube to target",
        font,
    )
    metric_card(
        draw,
        (724, 650, 1024, 824),
        "mean steps",
        f"{metrics['mean_steps']:.1f}",
        "to success/truncation",
        font,
    )
    metric_card(
        draw,
        (1062, 650, 1452, 824),
        "model",
        "DQN",
        "discrete push directions",
        font,
    )
    output = artifact_dir / "portfolio_hero.png"
    canvas.save(output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=PROJECT_ROOT / "artifacts" / "dqn_policy.pt")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    artifact_dir = PROJECT_ROOT / "artifacts"
    still_path = artifact_dir / "eval_still.png"
    render_success_still(args.policy, args.seed, still_path)
    hero_path = render_hero(artifact_dir)
    print(still_path)
    print(hero_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
