from __future__ import annotations

import numpy as np
import torch

from mujoco_pusher.dqn import DqnPolicy, ReplayBuffer, Transition, optimize_step


def test_policy_output_shape() -> None:
    policy = DqnPolicy(observation_size=14, action_size=9)
    q_values = policy(torch.zeros((4, 14), dtype=torch.float32))
    assert q_values.shape == (4, 9)


def test_optimize_step_updates_without_nan() -> None:
    policy = DqnPolicy(14, 9)
    target = DqnPolicy(14, 9)
    target.load_state_dict(policy.state_dict())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    replay = ReplayBuffer()
    for index in range(16):
        replay.append(
            Transition(
                state=np.full(14, index / 10.0, dtype=np.float32),
                action=index % 9,
                reward=1.0,
                next_state=np.full(14, (index + 1) / 10.0, dtype=np.float32),
                done=False,
            )
        )
    loss = optimize_step(policy, target, optimizer, replay.sample(8, np.random.default_rng(0)), 0.95, torch.device("cpu"))
    assert np.isfinite(loss)
