"""제어 조건을 바꾸는 래퍼 두 종.

둘 다 **행동공간의 성격은 유지**한 채(Discrete는 Discrete로, Box는 Box로) 제어의
조건만 바꾼다. 그래야 6개 알고리즘에 똑같이 적용해도 비교가 통제된 상태로 남는다.

설계 근거 (실측):

- **ActionRepeat** — 가치기반 정책이 "갈까 말까"를 Q값의 0.6% 마진으로 결정하고 있었다
  (정지 Q − 최선 이동 Q = 0.025, |Q| = 4.43). 상태 가치가 4.43인데 결정에 쓰이는
  부분이 0.025면 추정 잡음에 묻힌다. 한 결정을 k스텝 유지하면 그 결정의 무게가
  커진다 — 전타 좌/우를 k스텝 유지했을 때 60스텝 뒤 위치 차이는
  k=1에서 54 m, k=5에서 254 m(4.7배), k=10에서 441 m(8.1배)였다.
  회두 시정수 8초가 제어주기 1초보다 훨씬 긴 이 선박에서는 물리적으로도 자연스럽다.

- **MinThrottle** — 같은 진단의 다른 처방. 정지를 아예 선택지에서 빼면 정지 함정이
  사라진다. 학습된 정책에 추론 시점에만 적용해도 시간초과가 0.27 → 0.00으로
  사라졌다(5시드). 다만 좌초가 0.12 → 0.18로 옮겨갔으므로, 학습 단계에서
  적용해 정책이 대안 회피법을 배울 기회를 주는 것이 이 래퍼의 목적이다.
"""
from __future__ import annotations


import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ActionRepeatWrapper(gym.Wrapper):
    """한 번 고른 행동을 `repeat` 스텝 동안 유지한다.

    보상은 구간 합으로 돌려주고, 중간에 종료되면 즉시 멈춘다. 관측·행동공간은
    그대로라 어떤 알고리즘에도 붙는다.

    주의: 에피소드의 **환경 스텝 수**는 그대로이고 **결정 횟수**만 1/repeat로 준다.
    학습 예산(total_timesteps)은 SB3 기준 환경 스텝이므로 비교가 유지된다.
    """

    def __init__(self, env: gym.Env, repeat: int = 5) -> None:
        super().__init__(env)
        if repeat < 1:
            raise ValueError(f"repeat는 1 이상이어야 합니다: {repeat}")
        self.repeat = int(repeat)

    def step(self, action):
        total = 0.0
        terminated = truncated = False
        obs, info = None, {}
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        return obs, total, terminated, truncated, info


class MinThrottleWrapper(gym.Wrapper):
    """스로틀 하한을 `min_throttle`로 올려 '정지'를 선택지에서 없앤다.

    - 연속 행동(Box): 행동공간의 스로틀 하한 자체를 올린다. 정책이 내는 값의
      의미가 바뀌지 않도록 공간을 바꾸고 그대로 전달한다.
    - 이산 행동(Discrete): 하한 미만인 스로틀 단계를 행동표에서 제거한다.
      행동 개수가 줄어드므로 Discrete(n)의 n이 바뀐다.

    이산의 경우 `DiscretizeActionWrapper` **바깥에** 씌우면 인덱스 해석이 어긋나므로,
    래퍼가 아니라 설정(`throttle_levels`)으로 처리하는 편이 안전하다. 그래서 이 래퍼는
    연속 행동공간에만 적용한다.
    """

    def __init__(self, env: gym.Env, min_throttle: float = 0.5) -> None:
        super().__init__(env)
        if not isinstance(env.action_space, spaces.Box):
            raise TypeError(
                "MinThrottleWrapper는 연속 행동공간(Box)에만 쓴다. 이산 설정은 "
                "env.discretize.throttle_levels에서 0을 빼는 방식으로 처리하라."
            )
        low, high = env.action_space.low.copy(), env.action_space.high.copy()
        if not low.shape == (2,):
            raise ValueError(f"행동공간이 (rudder, throttle) 2차원이 아닙니다: {low.shape}")
        if not (low[1] <= min_throttle <= high[1]):
            raise ValueError(
                f"min_throttle({min_throttle})이 스로틀 범위 [{low[1]}, {high[1]}] 밖입니다."
            )
        self.min_throttle = float(min_throttle)
        low[1] = self.min_throttle
        self.action_space = spaces.Box(low=low, high=high, dtype=env.action_space.dtype)

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).copy()
        a[1] = np.clip(a[1], self.min_throttle, self.action_space.high[1])
        return self.env.step(a)
