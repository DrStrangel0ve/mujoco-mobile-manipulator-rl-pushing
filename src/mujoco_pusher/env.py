from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "assets" / "planar_pusher.xml"


@dataclass(frozen=True)
class PushObservation:
    vector: np.ndarray
    pusher_xy: np.ndarray
    cube_xy: np.ndarray
    target_xy: np.ndarray
    cube_target_distance: float


@dataclass(frozen=True)
class PushStep:
    observation: PushObservation
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, float | bool]


class PushEnv:
    """Small MuJoCo planar pushing environment with domain randomization."""

    action_vectors = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [0.7, 0.7],
            [0.7, -0.7],
            [-0.7, 0.7],
            [-0.7, -0.7],
        ],
        dtype=np.float32,
    )

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        seed: int = 0,
        max_steps: int = 140,
        frame_skip: int = 5,
        success_radius: float = 0.16,
    ) -> None:
        self.model_path = Path(model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.success_radius = success_radius
        self.step_count = 0
        self.last_distance = 0.0

        self.pusher_x_qpos = int(self.model.joint("pusher_x").qposadr[0])
        self.pusher_y_qpos = int(self.model.joint("pusher_y").qposadr[0])
        self.pusher_x_qvel = int(self.model.joint("pusher_x").dofadr[0])
        self.pusher_y_qvel = int(self.model.joint("pusher_y").dofadr[0])
        self.cube_qpos = int(self.model.joint("cube_free").qposadr[0])
        self.cube_qvel = int(self.model.joint("cube_free").dofadr[0])
        self.cube_body = self.model.body("cube").id
        self.cube_geom = self.model.geom("cube_geom").id
        self.floor_geom = self.model.geom("floor").id
        self.target_body = self.model.body("target").id
        self.target_xy = np.array([0.55, 0.0], dtype=np.float32)

    @property
    def observation_size(self) -> int:
        return 14

    @property
    def action_size(self) -> int:
        return int(self.action_vectors.shape[0])

    def reset(self, seed: int | None = None) -> PushObservation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_count = 0
        mujoco.mj_resetData(self.model, self.data)

        angle = float(self.rng.uniform(-np.pi, np.pi))
        target_distance = float(self.rng.uniform(0.42, 0.72))
        cube_xy = np.array([0.0, 0.0], dtype=np.float32) + self.rng.uniform(-0.08, 0.08, size=2)
        self.target_xy = cube_xy + np.array(
            [np.cos(angle) * target_distance, np.sin(angle) * target_distance],
            dtype=np.float32,
        )
        self.target_xy = np.clip(self.target_xy, -0.78, 0.78)

        push_direction = self.target_xy - cube_xy
        push_direction /= max(float(np.linalg.norm(push_direction)), 1e-6)
        lateral = np.array([-push_direction[1], push_direction[0]], dtype=np.float32)
        pusher_xy = cube_xy - push_direction * float(self.rng.uniform(0.22, 0.32))
        pusher_xy += lateral * float(self.rng.uniform(-0.08, 0.08))
        pusher_xy = np.clip(pusher_xy, -0.85, 0.85)

        cube_mass = float(self.rng.uniform(0.30, 0.80))
        friction = float(self.rng.uniform(0.55, 1.25))
        self.model.body_mass[self.cube_body] = cube_mass
        self.model.geom_friction[self.cube_geom, 0] = friction
        self.model.geom_friction[self.floor_geom, 0] = friction
        self.model.body_pos[self.target_body, :2] = self.target_xy

        self.data.qpos[self.pusher_x_qpos] = pusher_xy[0]
        self.data.qpos[self.pusher_y_qpos] = pusher_xy[1]
        self.data.qpos[self.cube_qpos : self.cube_qpos + 7] = np.array(
            [cube_xy[0], cube_xy[1], 0.08, 1.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        observation = self._observation()
        self.last_distance = observation.cube_target_distance
        return observation

    def step(self, action: int) -> PushStep:
        action = int(action)
        self.step_count += 1
        control = self.action_vectors[action]
        self.data.ctrl[:] = control
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        observation = self._observation()
        distance_delta = self.last_distance - observation.cube_target_distance
        self.last_distance = observation.cube_target_distance
        pusher_cube_distance = float(np.linalg.norm(observation.pusher_xy - observation.cube_xy))
        control_cost = 0.004 * float(np.linalg.norm(control))
        reward = 8.0 * distance_delta - 0.015 - control_cost
        reward += 0.08 * max(0.0, 0.30 - pusher_cube_distance)
        success = observation.cube_target_distance <= self.success_radius
        if success:
            reward += 8.0
        truncated = self.step_count >= self.max_steps
        return PushStep(
            observation=observation,
            reward=float(reward),
            terminated=success,
            truncated=truncated,
            info={
                "success": success,
                "cube_target_distance": observation.cube_target_distance,
                "pusher_cube_distance": pusher_cube_distance,
            },
        )

    def expert_action(self) -> int:
        observation = self._observation()
        if np.linalg.norm(observation.pusher_xy - observation.cube_xy) > 0.18:
            desired = observation.cube_xy - observation.pusher_xy
        else:
            desired = observation.target_xy - observation.cube_xy
        return nearest_action(desired)

    def _observation(self) -> PushObservation:
        pusher_xy = np.array(
            [self.data.qpos[self.pusher_x_qpos], self.data.qpos[self.pusher_y_qpos]],
            dtype=np.float32,
        )
        cube_xy = np.array(self.data.qpos[self.cube_qpos : self.cube_qpos + 2], dtype=np.float32)
        cube_vel = np.array(self.data.qvel[self.cube_qvel : self.cube_qvel + 2], dtype=np.float32)
        pusher_vel = np.array(
            [self.data.qvel[self.pusher_x_qvel], self.data.qvel[self.pusher_y_qvel]],
            dtype=np.float32,
        )
        cube_to_target = self.target_xy - cube_xy
        pusher_to_cube = cube_xy - pusher_xy
        distance = float(np.linalg.norm(cube_to_target))
        vector = np.concatenate(
            [
                pusher_xy,
                cube_xy,
                self.target_xy,
                cube_to_target,
                pusher_to_cube,
                cube_vel * 0.2,
                pusher_vel * 0.2,
            ]
        ).astype(np.float32)
        return PushObservation(vector, pusher_xy, cube_xy, self.target_xy.copy(), distance)


def nearest_action(vector: np.ndarray) -> int:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        return 0
    unit = vector.astype(np.float32) / norm
    scores = PushEnv.action_vectors @ unit
    return int(np.argmax(scores))
