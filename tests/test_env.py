from __future__ import annotations

import numpy as np

from mujoco_pusher.env import PushEnv, nearest_action


def test_reset_observation_shape() -> None:
    env = PushEnv(seed=1)
    obs = env.reset(seed=2)
    assert obs.vector.shape == (14,)
    assert np.isfinite(obs.vector).all()
    assert obs.cube_target_distance > 0.0


def test_step_returns_reward_and_info() -> None:
    env = PushEnv(seed=1, max_steps=3)
    env.reset(seed=3)
    outcome = env.step(1)
    assert isinstance(outcome.reward, float)
    assert "cube_target_distance" in outcome.info
    assert not outcome.truncated


def test_nearest_action_points_toward_vector() -> None:
    assert nearest_action(np.array([1.0, 0.0], dtype=np.float32)) == 1
    assert nearest_action(np.array([-1.0, 0.0], dtype=np.float32)) == 2
