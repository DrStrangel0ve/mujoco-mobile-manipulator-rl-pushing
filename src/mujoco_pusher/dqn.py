from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque

import numpy as np
import torch
from torch import nn

from .env import PushEnv


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int = 50000) -> None:
        self.items: Deque[Transition] = deque(maxlen=capacity)

    def append(self, transition: Transition) -> None:
        self.items.append(transition)

    def __len__(self) -> int:
        return len(self.items)

    def sample(self, batch_size: int, rng: np.random.Generator) -> list[Transition]:
        indices = rng.choice(len(self.items), size=batch_size, replace=False)
        return [self.items[int(index)] for index in indices]


class DqnPolicy(nn.Module):
    def __init__(self, observation_size: int, action_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


def select_action(
    policy: DqnPolicy,
    state: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
    device: torch.device,
    expert_action: int | None = None,
    expert_mix: float = 0.0,
) -> int:
    if expert_action is not None and rng.random() < expert_mix:
        return expert_action
    if rng.random() < epsilon:
        return int(rng.integers(0, policy.net[-1].out_features))
    with torch.no_grad():
        tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return int(torch.argmax(policy(tensor), dim=1).item())


def optimize_step(
    policy: DqnPolicy,
    target_policy: DqnPolicy,
    optimizer: torch.optim.Optimizer,
    batch: list[Transition],
    gamma: float,
    device: torch.device,
) -> float:
    states = torch.as_tensor(np.stack([item.state for item in batch]), dtype=torch.float32, device=device)
    actions = torch.as_tensor([item.action for item in batch], dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor([item.reward for item in batch], dtype=torch.float32, device=device)
    next_states = torch.as_tensor(
        np.stack([item.next_state for item in batch]),
        dtype=torch.float32,
        device=device,
    )
    done = torch.as_tensor([item.done for item in batch], dtype=torch.float32, device=device)

    q_values = policy(states).gather(1, actions).squeeze(1)
    with torch.no_grad():
        next_q = target_policy(next_states).max(dim=1).values
        target = rewards + gamma * (1.0 - done) * next_q
    loss = nn.functional.smooth_l1_loss(q_values, target)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), max_norm=5.0)
    optimizer.step()
    return float(loss.item())


def train_dqn(
    env: PushEnv,
    episodes: int,
    seed: int,
    batch_size: int = 96,
    gamma: float = 0.97,
    lr: float = 3e-4,
    warmup_steps: int = 256,
    target_update_interval: int = 12,
) -> tuple[DqnPolicy, list[dict[str, float | int | bool | str]]]:
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = DqnPolicy(env.observation_size, env.action_size).to(device)
    target_policy = DqnPolicy(env.observation_size, env.action_size).to(device)
    target_policy.load_state_dict(policy.state_dict())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    replay = ReplayBuffer()
    history: list[dict[str, float | int | bool | str]] = []
    global_step = 0

    for episode in range(episodes):
        obs = env.reset(seed=seed + episode)
        epsilon = max(0.05, 0.55 * (1.0 - episode / max(episodes * 0.85, 1)))
        expert_mix = max(0.0, 0.35 * (1.0 - episode / max(episodes * 0.45, 1)))
        total_reward = 0.0
        losses: list[float] = []
        success = False

        for step in range(env.max_steps):
            action = select_action(
                policy,
                obs.vector,
                epsilon,
                rng,
                device,
                expert_action=env.expert_action(),
                expert_mix=expert_mix,
            )
            outcome = env.step(action)
            replay.append(
                Transition(
                    state=obs.vector,
                    action=action,
                    reward=outcome.reward,
                    next_state=outcome.observation.vector,
                    done=outcome.terminated or outcome.truncated,
                )
            )
            total_reward += outcome.reward
            obs = outcome.observation
            global_step += 1

            if len(replay) >= max(batch_size, warmup_steps):
                batch = replay.sample(batch_size, rng)
                losses.append(optimize_step(policy, target_policy, optimizer, batch, gamma, device))

            if outcome.terminated or outcome.truncated:
                success = bool(outcome.info["success"])
                break

        if episode % target_update_interval == 0:
            target_policy.load_state_dict(policy.state_dict())
        history.append(
            {
                "episode": episode,
                "epsilon": round(epsilon, 4),
                "expert_mix": round(expert_mix, 4),
                "total_reward": round(total_reward, 4),
                "steps": step + 1,
                "success": success,
                "final_cube_target_error_m": round(obs.cube_target_distance, 4),
                "mean_loss": round(float(np.mean(losses)) if losses else 0.0, 6),
                "device": str(device),
                "global_step": global_step,
            }
        )
    return policy, history


def evaluate_policy(
    env: PushEnv,
    policy: DqnPolicy,
    episodes: int,
    seed: int,
) -> dict[str, float | int | str]:
    device = next(policy.parameters()).device
    successes = 0
    rewards: list[float] = []
    steps: list[int] = []
    distances: list[float] = []
    for episode in range(episodes):
        obs = env.reset(seed=seed + episode)
        total_reward = 0.0
        success = False
        for step in range(env.max_steps):
            action = select_action(policy, obs.vector, 0.0, env.rng, device)
            outcome = env.step(action)
            obs = outcome.observation
            total_reward += outcome.reward
            if outcome.terminated or outcome.truncated:
                success = bool(outcome.info["success"])
                break
        successes += int(success)
        rewards.append(total_reward)
        steps.append(step + 1)
        distances.append(obs.cube_target_distance)
    return {
        "episodes": episodes,
        "success_rate": round(successes / max(episodes, 1), 4),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_steps": round(float(np.mean(steps)), 2),
        "mean_final_cube_target_error_m": round(float(np.mean(distances)), 4),
        "device": str(device),
    }


def save_policy(path: Path, policy: DqnPolicy, observation_size: int, action_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "observation_size": observation_size,
            "action_size": action_size,
        },
        path,
    )


def load_policy(path: Path, device: torch.device | None = None) -> DqnPolicy:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(path, map_location=device)
    policy = DqnPolicy(int(checkpoint["observation_size"]), int(checkpoint["action_size"])).to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy
