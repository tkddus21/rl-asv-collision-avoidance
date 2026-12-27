"""Dueling Q-network — 환경을 바꾸지 않고 가치기반의 행동 분해능을 높인다.

**왜 이것인가 (실측 근거)**

이 과제에서 학습된 Q함수는 이렇다.

    |Q| 평균          4.43      <- 상태의 가치. 어떤 행동을 고르든 거의 같다
    행동 격차          0.14      <- 결정에 실제로 쓰이는 부분
    정지 vs 최선이동   0.025      <- 성공률 0.56과 0.95를 가르는 차이
    비율             180 : 1

하나의 출력층이 4.43과 0.025를 동시에 표현해야 하므로, 상대오차 1%만 나도 행동 순위가
뒤집힌다. 실제로 1등·2등 행동의 53%가 '스로틀이 다른'(가느냐 마느냐) 선택이었다.

Dueling(Wang et al. 2016)은 이를 구조로 분리한다.

    Q(s,a) = V(s) + ( A(s,a) - mean_a A(s,a) )

V 스트림이 큰 값을 흡수하므로 A 스트림은 **행동 간 차이만** 학습하면 된다. 원 논문이
드는 대표 사례가 정확히 이 상황이다 — "대부분의 상태에서 행동 선택이 중요하지 않은 과제".

평균을 빼는 것은 V와 A의 분해가 유일해지도록 하는 표준 처리다(빼지 않으면 V에 상수를
더하고 A에서 같은 값을 빼는 무한한 해가 생긴다).

**환경은 전혀 건드리지 않는다.** 관측·행동공간·보상·에피소드 구성이 그대로이므로 다른
알고리즘과 동일 조건 비교가 유지된다.
"""
from __future__ import annotations

from typing import Any

import torch as th
from gymnasium import spaces
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from torch import nn


class DuelingQNetwork(QNetwork):
    """SB3 QNetwork의 출력부만 V/A 두 갈래로 바꾼다.

    은닉층(net_arch)은 두 갈래가 공유한다 — 파라미터 수를 baseline과 비슷하게 유지해
    "용량이 늘어서 좋아진 것" 이라는 해석을 배제하기 위해서다.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        net_arch = self.net_arch if self.net_arch else [64, 64]
        hidden = net_arch[-1]

        # 공유 몸통 (마지막 은닉층까지)
        self.shared = nn.Sequential(*create_mlp(self.features_dim, -1, net_arch,
                                                self.activation_fn))
        self.value_head = nn.Linear(hidden, 1)
        self.advantage_head = nn.Linear(hidden, int(self.action_space.n))
        # 부모가 만든 q_net은 쓰지 않는다 (파라미터로 남으면 옵티마이저가 헛돈다)
        del self.q_net

    def forward(self, obs: th.Tensor) -> th.Tensor:
        h = self.shared(self.extract_features(obs, self.features_extractor))
        value = self.value_head(h)                       # (B, 1)
        adv = self.advantage_head(h)                     # (B, n)
        return value + adv - adv.mean(dim=1, keepdim=True)

    def value_and_advantage(self, obs: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """진단용 — 학습된 V와 A를 따로 꺼내 본다."""
        h = self.shared(self.extract_features(obs, self.features_extractor))
        adv = self.advantage_head(h)
        return self.value_head(h), adv - adv.mean(dim=1, keepdim=True)


class DuelingDQNPolicy(DQNPolicy):
    """QNetwork만 Dueling으로 갈아끼운 정책. 나머지는 SB3 기본과 동일."""

    def make_q_net(self) -> DuelingQNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


def is_discrete(space: spaces.Space) -> bool:
    return isinstance(space, spaces.Discrete)
