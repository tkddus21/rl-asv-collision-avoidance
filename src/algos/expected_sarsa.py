"""Expected SARSA — SB3 DQN을 상속해 **타깃 계산식만** 교체한 구현.

왜 DQN을 상속하는가
-------------------
SARSA vs DQN 비교에서 알고자 하는 것은 **on-policy 타깃과 off-policy 타깃의 차이**뿐이다.
직접 구현하면 리플레이 버퍼·탐색 스케줄·타깃망 동기화·시간초과 처리 같은 요소가 미묘하게
달라져, 성능 차이가 어디서 왔는지 알 수 없게 된다(교락). DQN을 상속하고 `train()`만
재정의하면 그 외 모든 것이 **비트 단위로 동일**해져 비교가 깨끗해진다.

덤으로 SB3의 검증된 기능을 그대로 얻는다:
- `handle_timeout_termination=True` — 시간초과(truncated)는 부트스트랩하고,
  진짜 종료(terminated)만 부트스트랩을 끊는다. 직접 구현 시 1순위 버그 지점이다.
- save/load/predict/learn/TensorBoard 로깅

왜 '보통 SARSA'가 아니라 'Expected SARSA'인가
---------------------------------------------
보통 SARSA의 타깃은 `r + γ·Q(s', a')`이고 a'는 **저장 당시** 정책이 뽑은 행동이다.
리플레이 버퍼에 넣으면 그 a'가 낡아 타깃이 편향된다(SARSA는 on-policy이므로).
그래서 원본 구현(examples/rl_agents_demo.py)은 버퍼 없이 매 스텝 샘플 1개로 갱신하는데,
관측 62차원·행동 21개 규모에서는 분산이 너무 커 학습이 사실상 되지 않는다.
게다가 "리플레이 유무"라는 두 번째 변수가 끼어들어 DQN과의 비교가 오염된다.

Expected SARSA는 타깃을 **갱신하는 시점의 정책으로 기대값을 다시 계산**한다:

    DQN            : r + γ · max_a Q(s', a)                 (최선을 가정 — 낙관적)
    Expected SARSA : r + γ · Σ_a π(a|s') · Q(s', a)          (실제로 둘 수를 반영 — 신중)

버퍼에서 온 것은 상태 s'뿐이고 기대값은 현재 π로 새로 구하므로 낡음 문제가 없다.
ε-greedy(무작위 행동은 전체 행동에 균등)에서 이 기대값은 닫힌 형태로 계산된다:

    E[Q(s',·)] = (1 - ε) · max_a Q(s',a) + ε · mean_a Q(s',a)

참고: van Seijen et al. (2009), "A Theoretical and Empirical Analysis of Expected Sarsa".

해석 시 주의
------------
ε → 0이면 위 식은 `max`로 수렴한다. 즉 **탐색률이 0에 가까우면 Expected SARSA는 DQN과
같아진다.** 두 알고리즘의 차이를 보려면 `exploration_final_eps`를 0이 아닌 값(예: 0.1)으로
두어야 하며, 공정한 비교를 위해 DQN에도 **같은 탐색 스케줄**을 써야 한다.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch as th
from stable_baselines3 import DQN
from torch.nn import functional as F


class ExpectedSarsa(DQN):
    """ε-greedy 기대값을 타깃으로 쓰는 DQN 변형.

    DQN과 달라지는 부분은 `train()`의 타깃 한 줄뿐이다. 나머지 하이퍼파라미터·동작은
    `stable_baselines3.DQN`과 완전히 동일하므로 설정 파일도 그대로 호환된다.
    """

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            with th.no_grad():
                next_q_values = self.q_net_target(replay_data.next_observations)
                # ── DQN과 유일하게 다른 지점 ────────────────────────────────
                # DQN:            next_q_values, _ = next_q_values.max(dim=1)
                # Expected SARSA: 현재 ε-greedy 정책에 대한 기대값
                next_q_values = self._expected_q(next_q_values)
                # ───────────────────────────────────────────────────────────
                next_q_values = next_q_values.reshape(-1, 1)
                # replay_data.dones는 SB3가 시간초과를 제외한 '진짜 종료'만 1로 준다
                # (handle_timeout_termination=True) — 시간초과는 부트스트랩된다.
                target_q_values = (
                    replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values
                )

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
        # 타깃이 탐색률에 직접 의존하므로 함께 기록해 둔다 (해석에 필요)
        self.logger.record("train/target_exploration_rate", self.exploration_rate)

    def _expected_q(self, q_values: th.Tensor) -> th.Tensor:
        """ε-greedy 정책 하에서의 E[Q(s', ·)].

        ε-greedy는 확률 (1-ε)로 탐욕 행동을, 확률 ε로 **전체 행동 중 균등 무작위**를
        고른다(SB3 `predict()`가 `action_space.sample()`을 쓰는 방식과 일치). 따라서

            E[Q] = (1 - ε)·max_a Q + ε·mean_a Q

        Args:
            q_values: (batch, n_actions) 타깃망 Q값.
        Returns:
            (batch,) 기대 Q값.
        """
        eps = float(self.exploration_rate)
        greedy_q = q_values.max(dim=1).values
        mean_q = q_values.mean(dim=1)
        return (1.0 - eps) * greedy_q + eps * mean_q

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params()

    def __repr__(self) -> str:  # pragma: no cover - 디버깅 편의
        return f"ExpectedSarsa(exploration_rate={getattr(self, 'exploration_rate', None)})"


def expected_q_numpy(q_values: np.ndarray, epsilon: float) -> np.ndarray:
    """테스트/문서용 참조 구현 (순수 numpy). `_expected_q`와 같은 식."""
    q = np.asarray(q_values, dtype=np.float64)
    return (1.0 - epsilon) * q.max(axis=-1) + epsilon * q.mean(axis=-1)
