"""에피소드 기록의 자료구조와 파일 형식.

한 에피소드 = npz 파일 하나. 폴더에 index.json을 같이 둔다.

    results/records/<run_name>/
    ├── index.json      결과 요약 목록 — 파일을 열지 않고 '실패만 고르기'가 가능해진다
    ├── ep000.npz
    └── ep001.npz

해양 필드는 `ocean_field.update_interval_s`(기본 60초)마다만 바뀌므로 매 스텝이 아니라
바뀌는 시점만 저장한다. 30분(1800스텝) 에피소드라면 31장이라 용량이 작다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# reward_breakdown의 항목 순서. ASVOceanEnv._compute_reward가 만드는 키와 일치해야 한다.
# 새 항목은 반드시 뒤에만 추가한다 — 예전 기록은 앞쪽 5열만 갖고 있다.
BREAKDOWN_KEYS = ("shaping", "cpa", "seakeeping", "fuel", "terminal", "colregs", "cross_track", "stop", "pass", "side")

# 결과 라벨 — evaluate.py의 판정 규칙과 같은 순서로 매긴다
OUTCOME_SUCCESS = "성공"
OUTCOME_GROUNDED = "좌초"
OUTCOME_COLLISION = "선박충돌"
OUTCOME_TIMEOUT = "시간초과"
OUTCOMES = (OUTCOME_SUCCESS, OUTCOME_COLLISION, OUTCOME_GROUNDED, OUTCOME_TIMEOUT)

INDEX_NAME = "index.json"


def classify_outcome(info: dict[str, Any], truncated: bool) -> str:
    """종료 정보를 4가지 결말 중 하나로. evaluate.py와 같은 우선순위를 쓴다.

    ocean 환경은 info["collision"]에 좌초를 합산하므로 좌초를 먼저 본다.
    """
    if info.get("reached_goal"):
        return OUTCOME_SUCCESS
    if info.get("grounded"):
        return OUTCOME_GROUNDED
    if info.get("collision"):
        return OUTCOME_COLLISION
    if truncated:
        return OUTCOME_TIMEOUT
    return OUTCOME_TIMEOUT


@dataclass
class EpisodeRecord:
    """에피소드 하나의 전체 기록.

    T = **프레임 수**, N = 타선박 수, F = 필드 스냅샷 수, G = 필드 격자 크기.

    프레임 0은 `reset()` 직후(출발 순간, 속도 0, 행동 없음)이고, 프레임 k는 환경을
    k스텝 진행한 뒤다. 따라서 **T = 환경 스텝 수 + 1**이며 `meta["steps"]`는
    환경 스텝 수(evaluate.py의 `avg_steps`와 같은 뜻)를 담는다.
    """

    own: np.ndarray                  # (T, 5)  x, y, heading, u, r
    action: np.ndarray               # (T, 2)  rudder, throttle
    reward: np.ndarray               # (T,)
    breakdown: np.ndarray            # (T, 10)  BREAKDOWN_KEYS 순서 (예전 기록은 T, 5)
    traffic: np.ndarray              # (T, N, 3)  x, y, heading
    min_obstacle_distance: np.ndarray  # (T,)
    field_step: np.ndarray           # (F,)  각 필드 스냅샷이 속한 스텝
    field_current: np.ndarray        # (F, G, G, 2)
    field_wind: np.ndarray           # (F, G, G, 2)
    field_wave: np.ndarray           # (F, G, G)
    meta: dict[str, Any]

    def __len__(self) -> int:
        return int(self.own.shape[0])

    @property
    def world_size_m(self) -> float:
        return float(self.meta["world_size_m"])

    @property
    def goal(self) -> np.ndarray:
        return np.asarray(self.meta["goal"], dtype=np.float32)

    @property
    def hazards(self) -> np.ndarray:
        return np.asarray(self.meta["hazards"], dtype=np.float32).reshape(-1, 2)

    @property
    def outcome(self) -> str:
        return str(self.meta["outcome"])

    def field_index(self, t: int) -> int:
        """스텝 t에 해당하는 필드 스냅샷의 인덱스.

        field_step은 오름차순이므로 이분 탐색으로 't 이하의 마지막 것'을 찾는다.
        """
        return int(np.clip(np.searchsorted(self.field_step, t, side="right") - 1,
                           0, len(self.field_step) - 1))

    def frame(self, t: int) -> dict[str, Any]:
        """스텝 t를 그리는 데 필요한 값 묶음."""
        t = int(np.clip(t, 0, len(self) - 1))
        fi = self.field_index(t)
        own = self.own[t]
        return {
            "t": t,
            "own_xy": own[:2],
            "heading": float(own[2]),
            "speed": float(own[3]),
            "yaw_rate": float(own[4]),
            "trail": self.own[: t + 1, :2],
            "traffic": self.traffic[t],
            "action": self.action[t],
            "reward": float(self.reward[t]),
            "breakdown": {**dict.fromkeys(BREAKDOWN_KEYS, 0.0),   # 예전 기록에 없는 항목은 0
                          **dict(zip(BREAKDOWN_KEYS, self.breakdown[t].tolist()))},
            "min_obstacle_distance": float(self.min_obstacle_distance[t]),
            "goal_distance": float(np.hypot(*(self.goal - own[:2]))),
            "current": self.field_current[fi],
            "wind": self.field_wind[fi],
            "wave": self.field_wave[fi],
        }


_ARRAY_FIELDS = ("own", "action", "reward", "breakdown", "traffic",
                 "min_obstacle_distance", "field_step", "field_current",
                 "field_wind", "field_wave")


def save_episode(path: str | Path, record: EpisodeRecord) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: getattr(record, k) for k in _ARRAY_FIELDS}
    # meta는 JSON 문자열 하나로 넣는다 — npz에 중첩 dict를 그대로 넣으면 pickle이 필요해진다
    np.savez_compressed(path, meta=np.array(json.dumps(record.meta, ensure_ascii=False)),
                        **arrays)
    return path


def load_episode(path: str | Path) -> EpisodeRecord:
    with np.load(Path(path), allow_pickle=False) as data:
        arrays = {k: data[k] for k in _ARRAY_FIELDS}
        meta = json.loads(str(data["meta"]))
    return EpisodeRecord(meta=meta, **arrays)


def write_index(dir_path: str | Path, entries: list[dict[str, Any]]) -> Path:
    """폴더의 에피소드 목록을 index.json으로 저장.

    이 파일이 있어야 npz를 전부 열지 않고도 '실패한 것만 보기'를 할 수 있다.
    """
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    path = dir_path / INDEX_NAME
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_index(dir_path: str | Path) -> list[dict[str, Any]]:
    path = Path(dir_path) / INDEX_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 가 없습니다. watch_gui.py로 먼저 기록을 만드세요."
        )
    return json.loads(path.read_text(encoding="utf-8"))
