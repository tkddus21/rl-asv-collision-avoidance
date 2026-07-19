"""2D 그리드월드 기반 자율운항선박(ASV) 충돌회피 환경."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# 행동: 정지, 상, 하, 좌, 우
_ACTION_DELTAS = np.array(
    [
        [0, 0],
        [0, 1],
        [0, -1],
        [-1, 0],
        [1, 0],
    ],
    dtype=np.int32,
)


class ASVGridEnv(gym.Env):
    """자율운항선박이 정적/동적 장애물(타 선박)을 회피하며 목표에 도달하는 그리드월드 환경.

    Args:
        grid_size: 정사각형 그리드의 한 변 크기.
        n_static_obstacles: 정적 장애물 개수.
        n_dynamic_obstacles: 동적 장애물(타 선박) 개수. 매 스텝 무작위 방향으로 이동.
        safety_radius: 이 거리(체비셰프) 이내로 장애물에 접근하면 근접 페널티 부여.
        max_steps: 에피소드 최대 스텝 수.
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        grid_size: int = 12,
        n_static_obstacles: int = 4,
        n_dynamic_obstacles: int = 3,
        safety_radius: int = 1,
        max_steps: int = 200,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.n_static_obstacles = n_static_obstacles
        self.n_dynamic_obstacles = n_dynamic_obstacles
        self.safety_radius = safety_radius
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(len(_ACTION_DELTAS))

        n_obstacles = n_static_obstacles + n_dynamic_obstacles
        # [agent_x, agent_y, goal_x, goal_y] + n_obstacles * [obs_x, obs_y]
        obs_dim = 4 + n_obstacles * 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self._rng: np.random.Generator = np.random.default_rng()
        self._agent_pos = np.zeros(2, dtype=np.int32)
        self._goal_pos = np.zeros(2, dtype=np.int32)
        self._static_obstacles = np.zeros((n_static_obstacles, 2), dtype=np.int32)
        self._dynamic_obstacles = np.zeros((n_dynamic_obstacles, 2), dtype=np.int32)
        self._step_count = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0

        occupied: set[tuple[int, int]] = set()
        self._agent_pos = self._sample_free_cell(occupied)
        occupied.add(tuple(self._agent_pos))
        self._goal_pos = self._sample_free_cell(occupied)
        occupied.add(tuple(self._goal_pos))

        for i in range(self.n_static_obstacles):
            pos = self._sample_free_cell(occupied)
            occupied.add(tuple(pos))
            self._static_obstacles[i] = pos

        for i in range(self.n_dynamic_obstacles):
            pos = self._sample_free_cell(occupied)
            occupied.add(tuple(pos))
            self._dynamic_obstacles[i] = pos

        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1

        delta = _ACTION_DELTAS[action]
        self._agent_pos = np.clip(
            self._agent_pos + delta, 0, self.grid_size - 1
        )
        self._move_dynamic_obstacles()

        collided = self._check_collision()
        reached_goal = np.array_equal(self._agent_pos, self._goal_pos)
        near_miss = self._min_obstacle_distance() <= self.safety_radius

        reward = -0.01  # 매 스텝 이동 비용
        if near_miss and not collided:
            reward -= 0.5
        if collided:
            reward -= 10.0
        if reached_goal:
            reward += 10.0

        terminated = bool(collided or reached_goal)
        truncated = self._step_count >= self.max_steps

        info = self._get_info()
        info["collision"] = collided
        info["reached_goal"] = reached_goal

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        grid = np.full((self.grid_size, self.grid_size), ".", dtype="<U1")
        for x, y in self._static_obstacles:
            grid[y, x] = "#"
        for x, y in self._dynamic_obstacles:
            grid[y, x] = "o"
        gx, gy = self._goal_pos
        grid[gy, gx] = "G"
        ax, ay = self._agent_pos
        grid[ay, ax] = "A"

        rows = ["".join(row) for row in grid[::-1]]
        frame = "\n".join(rows)
        if self.render_mode == "ansi":
            return frame
        print(frame)
        return None

    def _sample_free_cell(self, occupied: set[tuple[int, int]]) -> np.ndarray:
        while True:
            pos = self._rng.integers(0, self.grid_size, size=2, dtype=np.int32)
            if tuple(pos) not in occupied:
                return pos

    def _move_dynamic_obstacles(self) -> None:
        if self.n_dynamic_obstacles == 0:
            return
        choices = self._rng.integers(0, len(_ACTION_DELTAS), size=self.n_dynamic_obstacles)
        deltas = _ACTION_DELTAS[choices]
        self._dynamic_obstacles = np.clip(
            self._dynamic_obstacles + deltas, 0, self.grid_size - 1
        )

    def _all_obstacles(self) -> np.ndarray:
        if self.n_static_obstacles == 0 and self.n_dynamic_obstacles == 0:
            return np.empty((0, 2), dtype=np.int32)
        return np.concatenate([self._static_obstacles, self._dynamic_obstacles], axis=0)

    def _check_collision(self) -> bool:
        obstacles = self._all_obstacles()
        if len(obstacles) == 0:
            return False
        return bool(np.any(np.all(obstacles == self._agent_pos, axis=1)))

    def _min_obstacle_distance(self) -> float:
        obstacles = self._all_obstacles()
        if len(obstacles) == 0:
            return float("inf")
        dists = np.max(np.abs(obstacles - self._agent_pos), axis=1)
        return float(np.min(dists))

    def _get_obs(self) -> np.ndarray:
        scale = self.grid_size - 1
        parts = [self._agent_pos, self._goal_pos, self._all_obstacles().reshape(-1, 2)]
        flat = np.concatenate([p.reshape(-1) for p in parts]).astype(np.float32)
        return flat / scale

    def _get_info(self) -> dict[str, Any]:
        return {
            "agent_pos": self._agent_pos.copy(),
            "goal_pos": self._goal_pos.copy(),
            "min_obstacle_distance": self._min_obstacle_distance(),
            "step_count": self._step_count,
        }
