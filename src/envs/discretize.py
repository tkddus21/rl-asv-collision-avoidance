"""연속 행동공간(Box)을 이산 버튼(Discrete)으로 바꾸는 래퍼.

가치기반 알고리즘(DQN, Expected SARSA)은 행동마다 Q(s,a)를 하나씩 계산하므로
연속 행동공간에 적용할 수 없다. 이 래퍼가 그 간극을 메운다.

설계 근거 (실측):
- 러더 단계는 **비균등**이다. 선회 반경이 러더각에 반비례하지 않기 때문 —
  러더 0.125/0.25/0.5/1.0에서 반경은 각각 509/254/127/63 m다. 즉 의미 있는
  해상도가 0 근처에 몰려 있어서, 균등 분할은 완만한 선회를 통째로 잃는다.
- 회두 시정수(8 s)가 제어 주기(1 s)보다 훨씬 길어 배가 러더 명령을 물리적으로
  평활화한다. 그래서 이산 명령을 번갈아 내면 중간값이 근사된다(PWM 효과):
  러더 0.5/0 교대는 연속 0.25 대비 300초 후 위치 오차 0.8 m에 불과했다.
  덕분에 이산화로 잃는 표현력은 실질적으로 크지 않다.

자세한 배경은 docs/simulator.md 참고.
"""
from __future__ import annotations

from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# 러더: 0 근처를 촘촘하게 (완만한 선회를 살리기 위해)
DEFAULT_RUDDER_LEVELS: tuple[float, ...] = (-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0)
# 스로틀: 정지 / 절반 / 전속
DEFAULT_THROTTLE_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0)


class DiscretizeActionWrapper(gym.ActionWrapper):
    """Box(2) 행동공간을 Discrete(n_rudder * n_throttle)로 변환.

    행동 인덱스 a는 (rudder_idx, throttle_idx)로 분해된다:
        rudder_idx   = a // n_throttle
        throttle_idx = a %  n_throttle

    Args:
        env: 연속 행동공간 Box(2)를 갖는 환경 (ASVOceanEnv 등).
        rudder_levels: 러더 명령 후보값. 원 행동공간의 [low, high] 안이어야 한다.
        throttle_levels: 스로틀 명령 후보값.

    관측·보상·info는 전혀 건드리지 않는다 — evaluate.py가 의존하는 info 키
    (reached_goal, collision, min_obstacle_distance)가 그대로 통과한다.
    """

    def __init__(
        self,
        env: gym.Env,
        rudder_levels: Sequence[float] = DEFAULT_RUDDER_LEVELS,
        throttle_levels: Sequence[float] = DEFAULT_THROTTLE_LEVELS,
    ) -> None:
        super().__init__(env)

        if not isinstance(env.action_space, spaces.Box):
            raise TypeError(
                f"DiscretizeActionWrapper는 Box 행동공간에만 적용할 수 있습니다: {env.action_space}"
            )
        if env.action_space.shape != (2,):
            raise ValueError(
                f"현재 (2,) 형태의 행동공간만 지원합니다(러더, 스로틀): {env.action_space.shape}"
            )
        if len(rudder_levels) < 2 or len(throttle_levels) < 2:
            raise ValueError("rudder_levels와 throttle_levels는 각각 2개 이상이어야 합니다.")

        low, high = env.action_space.low, env.action_space.high
        self.rudder_levels = np.asarray(rudder_levels, dtype=np.float32)
        self.throttle_levels = np.asarray(throttle_levels, dtype=np.float32)
        for name, vals, lo, hi in (
            ("rudder_levels", self.rudder_levels, low[0], high[0]),
            ("throttle_levels", self.throttle_levels, low[1], high[1]),
        ):
            if vals.min() < lo - 1e-6 or vals.max() > hi + 1e-6:
                raise ValueError(
                    f"{name}가 행동공간 범위 [{lo}, {hi}]를 벗어납니다: "
                    f"[{vals.min()}, {vals.max()}]"
                )

        self.n_throttle = len(self.throttle_levels)
        self.n_rudder = len(self.rudder_levels)
        self.action_space = spaces.Discrete(self.n_rudder * self.n_throttle)

        # 인덱스 -> [러더, 스로틀] 조회표 (매 스텝 재계산하지 않도록 미리 만든다)
        self._table = np.array(
            [
                [self.rudder_levels[i], self.throttle_levels[j]]
                for i in range(self.n_rudder)
                for j in range(self.n_throttle)
            ],
            dtype=np.float32,
        )

    def action(self, action: Any) -> np.ndarray:
        """이산 인덱스를 연속 명령 [러더, 스로틀]로 변환.

        SB3는 np.int64나 0-d ndarray를 넘길 수 있으므로 int()로 정규화한다.
        """
        idx = int(np.asarray(action).reshape(()).item())
        if not 0 <= idx < self._table.shape[0]:
            raise ValueError(
                f"행동 인덱스가 범위를 벗어났습니다: {idx} (0 ~ {self._table.shape[0] - 1})"
            )
        return self._table[idx].copy()

    def describe(self, action: int) -> str:
        """디버깅/문서용: 인덱스가 실제로 어떤 명령인지 사람이 읽는 문자열로."""
        rudder, throttle = self.action(action)
        params = getattr(self.unwrapped, "ship_params", None)
        max_deg = float(np.rad2deg(params.max_rudder_rad)) if params is not None else 35.0
        max_speed = float(params.max_speed_mps) if params is not None else 1.0
        return (f"#{int(action):2d} 러더 {rudder:+.2f} ({rudder * max_deg:+5.1f}도)"
                f" · 스로틀 {throttle:.2f} ({throttle * max_speed:.1f} m/s)")
