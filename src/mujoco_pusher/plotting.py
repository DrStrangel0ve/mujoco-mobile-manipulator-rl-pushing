from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def render_training_curve(csv_path: Path, output_path: Path) -> None:
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "episode": float(row["episode"]),
                    "reward": float(row["total_reward"]),
                    "success": 1.0 if row["success"] == "True" else 0.0,
                    "error": float(row["final_cube_target_error_m"]),
                }
            )
    if not rows:
        raise ValueError(f"No rows in {csv_path}")

    width, height = 1100, 640
    plot = (80, 82, 1050, 520)
    image = Image.new("RGB", (width, height), "#f7f8fb")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.rectangle(plot, fill="#ffffff", outline="#cbd5e1", width=2)
    draw.text((80, 30), "MuJoCo DQN pushing training", fill="#111827", font=font)
    draw.text(
        (80, 52),
        "Rolling reward, success rate, and final cube-target error",
        fill="#4b5563",
        font=font,
    )
    for i in range(6):
        y = plot[3] - int(i / 5 * (plot[3] - plot[1]))
        draw.line((plot[0], y, plot[2], y), fill="#e5e7eb")

    episodes = [row["episode"] for row in rows]
    rewards = rolling([row["reward"] for row in rows], 15)
    successes = rolling([row["success"] for row in rows], 25)
    errors = rolling([row["error"] for row in rows], 15)
    draw_series(draw, episodes, rewards, plot, min(rewards), max(rewards), "#2563eb")
    draw_series(draw, episodes, successes, plot, 0.0, 1.0, "#16a34a")
    draw_series(draw, episodes, errors, plot, min(errors), max(errors), "#dc2626")
    draw.text((80, 555), "blue: reward | green: success rate | red: final cube-target error", fill="#374151", font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def rolling(values: list[float], window: int) -> list[float]:
    out = []
    for index in range(len(values)):
        sample = values[max(0, index - window + 1) : index + 1]
        out.append(sum(sample) / len(sample))
    return out


def draw_series(
    draw: ImageDraw.ImageDraw,
    xs: list[float],
    ys: list[float],
    plot: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
    color: str,
) -> None:
    if len(xs) < 2:
        return
    left, top, right, bottom = plot
    x_min = min(xs)
    x_span = max(max(xs) - x_min, 1.0)
    y_span = max(y_max - y_min, 1e-6)
    points = []
    for x, y in zip(xs, ys, strict=True):
        px = left + int((x - x_min) / x_span * (right - left))
        py = bottom - int((y - y_min) / y_span * (bottom - top))
        points.append((px, py))
    draw.line(points, fill=color, width=3)
