"""직접 구현한 학습 알고리즘 + 알고리즘 레지스트리."""
from stable_baselines3 import A2C, DQN, PPO, SAC

from src.algos.expected_sarsa import ExpectedSarsa, expected_q_numpy

# YAML의 `algo:` 값 -> SB3 클래스.
#
# train.py · evaluate.py · watch_ocean_policy.py · viz/recorder.py가 모두 이 하나를 쓴다.
# 예전에는 각 파일이 사본을 들고 있어서, 알고리즘을 추가할 때 한 군데를 빠뜨리면
# "학습은 되는데 평가가 안 되는" 상태가 조용히 만들어졌다.
ALGOS: dict[str, type] = {
    "dqn": DQN,
    "ppo": PPO,
    "sac": SAC,
    "a2c": A2C,
    "sarsa": ExpectedSarsa,
}

# 이산 행동공간만 지원하는 알고리즘 (가치기반)
DISCRETE_ONLY = ("dqn", "sarsa")


def resolve_algo(name: str) -> type:
    """`algo:` 문자열을 SB3 클래스로. 오타를 SB3의 불친절한 에러 대신 여기서 잡는다."""
    key = name.lower()
    if key not in ALGOS:
        raise ValueError(
            f"지원하지 않는 알고리즘입니다: {name} ({'|'.join(sorted(ALGOS))} 중 선택)"
        )
    return ALGOS[key]


# YAML의 `policy.policy` 값 -> 정책 클래스.
# SB3 기본 문자열("MlpPolicy" 등)은 그대로 통과시키고, 이 저장소가 추가한 것만 매핑한다.
def resolve_policy(name: str):
    """정책 문자열을 클래스로. 모르는 이름은 SB3에 그대로 넘긴다."""
    if name == "DuelingMlpPolicy":
        from src.algos.dueling import DuelingDQNPolicy

        return DuelingDQNPolicy
    return name


__all__ = ["ExpectedSarsa", "expected_q_numpy", "ALGOS", "DISCRETE_ONLY",
           "resolve_algo", "resolve_policy"]
