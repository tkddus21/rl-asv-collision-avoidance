"""COLREGs 조우 상황 판정과 충돌 위험 추적.

좌표계 주의: x=동, y=북(위), heading은 x축 기준 반시계(CCW)가 양수다. 따라서
    heading 증가(r > 0) = 좌현 회전,  heading 감소(r < 0) = 우현 회전
    상대 방위 양수 = 상대가 좌현 쪽,  상대 방위 음수 = 상대가 우현 쪽
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ship_dynamics import wrap_angle

HEAD_ON = "head_on"                        # 마주침: 둘 다 우현으로 피한다
CROSSING_GIVE_WAY = "crossing_give_way"    # 상대가 우현에서 횡단: 내가 피한다
CROSSING_STAND_ON = "crossing_stand_on"    # 상대가 좌현에서 횡단: 상대가 피한다
OVERTAKING = "overtaking"                  # 내가 추월: 좌우 어느 쪽이든 허용
OVERTAKEN = "overtaken"                    # 상대가 나를 추월
NO_ENCOUNTER = "none"

# 좌회전이 금지되는 상황
NO_PORT_TURN_ROLES = frozenset({HEAD_ON, CROSSING_GIVE_WAY})

HEAD_ON_TOLERANCE_RAD = float(np.deg2rad(15.0))
ABAFT_BEAM_RAD = float(np.deg2rad(112.5))   # 정횡 뒤 22.5도 (COLREGs 13조)


def classify_encounter(relative_bearing_rad: float, course_difference_rad: float) -> str:
    """상대 방위와 침로 차이만으로 '내 배 입장의' 조우 상황을 판정하는 순수 함수.

    Args:
        relative_bearing_rad: 내 선수 기준 상대의 방위 (양수 = 좌현).
        course_difference_rad: 상대 침로 - 내 침로 (양수 = 상대가 반시계로 더 돌아 있음).
    """
    bearing = wrap_angle(relative_bearing_rad)
    course_diff = wrap_angle(course_difference_rad)
    # 상대 선수 기준으로 본 내 배의 방위
    aspect = wrap_angle(bearing + np.pi - course_diff)

    behind_other = abs(aspect) > ABAFT_BEAM_RAD
    other_behind = abs(bearing) > ABAFT_BEAM_RAD
    if behind_other and other_behind:
        return NO_ENCOUNTER   # 서로 등지고 멀어지는 배치
    if behind_other:
        return OVERTAKING
    if other_behind:
        return OVERTAKEN
    if (abs(bearing) <= HEAD_ON_TOLERANCE_RAD
            and abs(wrap_angle(course_diff - np.pi)) <= HEAD_ON_TOLERANCE_RAD):
        return HEAD_ON
    return CROSSING_STAND_ON if bearing > 0.0 else CROSSING_GIVE_WAY


@dataclass
class _Track:
    role: str = NO_ENCOUNTER
    active: bool = False
    passed_s: float = 0.0
    clear_s: float = 0.0


class CollisionRiskTracker:
    """배마다 충돌 위험의 시작·끝을 추적하고, 시작 시점의 판정을 고정한다.

    시작: DCPA < enter_dcpa_m 이고 0 < TCPA <= horizon_s.
    끝:   passed_time_s 연속으로 멀어지거나(TCPA = 0),
          clear_time_s 연속으로 DCPA > exit_dcpa_m.

    후자로 끝난 경우는 아직 지나치기 전이므로 판정을 기억해 둔다. 피하던 배가 원래
    침로로 돌아오다 위험이 재발해도 처음 판정을 그대로 써야 도중에 규칙이 바뀌지 않는다.
    """

    def __init__(self, enter_dcpa_m: float, horizon_s: float, exit_dcpa_m: float,
                 clear_time_s: float, passed_time_s: float) -> None:
        if exit_dcpa_m < enter_dcpa_m:
            raise ValueError("exit_dcpa_m은 위험 시작 기준(cpa_safety_domain_m) 이상이어야 합니다.")
        self.enter_dcpa_m = float(enter_dcpa_m)
        self.horizon_s = float(horizon_s)
        self.exit_dcpa_m = float(exit_dcpa_m)
        self.clear_time_s = float(clear_time_s)
        self.passed_time_s = float(passed_time_s)
        self._tracks: dict[int, _Track] = {}

    def reset(self) -> None:
        self._tracks = {}

    def drop(self, ship_id: int) -> None:
        self._tracks.pop(ship_id, None)

    def update(self, ship_id: int, dcpa_m: float, tcpa_s: float,
               relative_bearing_rad: float, course_difference_rad: float, dt_s: float) -> None:
        track = self._tracks.setdefault(ship_id, _Track())

        track.passed_s = track.passed_s + dt_s if tcpa_s <= 0.0 else 0.0
        if track.passed_s >= self.passed_time_s:
            self._tracks[ship_id] = _Track(passed_s=track.passed_s)   # 조우 종료: 판정도 잊는다
            return

        if not track.active:
            if 0.0 < tcpa_s <= self.horizon_s and dcpa_m < self.enter_dcpa_m:
                track.active = True
                track.clear_s = 0.0
                if track.role == NO_ENCOUNTER:
                    track.role = classify_encounter(relative_bearing_rad, course_difference_rad)
            return

        track.clear_s = track.clear_s + dt_s if dcpa_m > self.exit_dcpa_m else 0.0
        if track.clear_s >= self.clear_time_s:
            track.active = False

    def role_of(self, ship_id: int) -> str | None:
        """그 배에 고정된 판정(위험이 한 번도 시작되지 않았거나 조우가 끝났으면 None).

        위험이 이미 끝난 뒤(멀리 피한 뒤)에도 지나치기 전까지는 판정이 남아 있다.
        """
        track = self._tracks.get(ship_id)
        return track.role if track is not None and track.role != NO_ENCOUNTER else None

    def active_roles(self) -> dict[int, str]:
        """지금 충돌 위험이 있는 배와 고정된 판정."""
        return {i: t.role for i, t in self._tracks.items() if t.active}
