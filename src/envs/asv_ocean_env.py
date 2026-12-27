"""기후·해양 데이터를 결합한 연속 운동학 기반 자율운항선박(ASV) 환경.

ASVGridEnv(이산 좌표·이산 행동)와 달리 연속 좌표·연속 행동(러더/스로틀)을 쓰며,
선박은 1차 노모토 모델로 관성·회두 지연을 갖는다. 기후(에피소드 단위 통계적 레짐)가
해양(에피소드 중 서서히 변하는 순간 필드: 해류/바람/파고)의 하이퍼파라미터를 정하는
2계층 구조다. 세부 설계 근거는 docs/simulator.md 참고.

ASVGridEnv는 그대로 두고 병렬로 추가된 세 번째 세대의 환경이다.
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.envs.ocean.colregs import (CROSSING_GIVE_WAY, CROSSING_STAND_ON, HEAD_ON, NO_PORT_TURN_ROLES,
                                    OVERTAKING, CollisionRiskTracker)
from src.envs.ocean.encounter import (
    DEFAULT_ENCOUNTER,
    ENCOUNTER_TYPES,
    Encounter,
    generate_encounter,
    straight_run_progress,
)
from src.envs.ocean.fields import CLIMATE_REGISTRY, OceanState, sample_climate_regime
from src.envs.ocean.rewards import (
    closest_point_of_approach,
    cpa_risk_penalty,
    cross_track_error,
    cross_track_penalty,
    fuel_cost,
    port_turn_penalty,
    potential_shaping,
    seakeeping_penalty,
)
from src.envs.ocean.ship_dynamics import ShipParams, ShipState, step_ship, wrap_angle
from src.envs.ocean.traffic import TrafficManager

_CLIMATE_NAMES = list(CLIMATE_REGISTRY.keys())

# 관측 블록 차원 상수 — __init__(observation_space 계산)과 _get_obs()가 항상 일치하도록
# 여기 한 곳에서만 정의한다.
_ROLE_OBS_ORDER = (HEAD_ON, CROSSING_GIVE_WAY, CROSSING_STAND_ON, OVERTAKING)
_OWN_BLOCK_DIM = 7       # dist, bearing(sin,cos), speed, r, heading(sin,cos)
_LOCAL_OCEAN_DIM = 9     # current(speed,sin,cos) + wind(speed,sin,cos) + wave(hs,sin,cos)
_HAZARD_FIELD_DIM = 3    # dist, bearing(sin,cos)
_SHIP_FIELD_DIM = 8      # dist, bearing(sin,cos), rel_vx, rel_vy, dcpa, tcpa, closing_rate

_DEFAULT_CLIMATE: dict[str, Any] = {"mode": "random", "fixed_regime": "calm", "weights": None}
_DEFAULT_OCEAN_FIELD: dict[str, Any] = {
    "resolution": 32,
    "update_interval_s": 60.0,
    "current_correlation_length_m": 800.0,
    "wind_correlation_length_m": 1500.0,
    "wave_correlation_length_m": 1000.0,
    "time_correlation_s": 600.0,
}
_DEFAULT_SHIP: dict[str, Any] = {
    "length_m": 30.0,
    "max_speed_mps": 7.0,
    "max_rudder_deg": 35.0,
    "nomoto_T": 8.0,
    "nomoto_K": 0.15,
    "surge_time_const_s": 15.0,
    # 항력 계수 캘리브레이션 근거는 ship_dynamics.ShipParams 주석 참고
    "water_drag_coef": 0.002,
    "wind_drag_coef": 0.0003,
    "wave_drag_coef": 0.004,
    "hs_limit_m": 3.0,
}
_DEFAULT_TRAFFIC: dict[str, Any] = {
    "n_dynamic_ships": 4,
    "reactive_fraction": 0.3,
    "reaction_radius_m": 200.0,
}
_DEFAULT_HAZARDS: dict[str, Any] = {"n_static": 3, "min_hazard_radius_m": 20.0}
_DEFAULT_OBSERVATION: dict[str, Any] = {
    "max_tracked_ships": 5,
    "max_tracked_hazards": 3,
    "forecast_points_m": [200.0, 500.0],
    "include_climate_onehot": True,
    # True면 관측 맨 뒤에 현재 고정된 충돌 위험 판정 4개(마주침, 피할 의무 횡단, 상대가 피할 횡단,
    # 추월)의 유무를 0/1로 붙인다. 충돌 위험 추적기가 필요하다(조우/COLREGs/이탈 중 하나를 켠다).
    "include_risk_roles": False,
}
_DEFAULT_REWARD: dict[str, Any] = {
    "shaping_alpha": 0.01,
    # 1.0 = 순수 진행 보상(prev_dist - next_dist에 비례). 1보다 작게 주면 정지 상태에서도
    # 거리에 비례하는 양(+alpha*d*(1-gamma))의 보상이 매 스텝 발생해, 목표에서 멀리 떨어져
    # 가만히 있는 것만으로 목표 보너스보다 큰 누적 보상을 얻는 부작용이 있다(실측 확인).
    "shaping_gamma": 1.0,
    "cpa_safety_domain_m": 100.0,
    "cpa_time_horizon_s": 120.0,
    "cpa_penalty_scale": 5.0,
    "seakeeping_penalty_scale": 2.0,
    "fuel_cost_scale": 0.01,
    "collision_penalty": -100.0,
    "grounding_penalty": -100.0,
    "goal_bonus": 100.0,
}
# 아래 항목은 reward/traffic 안의 하위 블록이며 기본은 모두 꺼짐이다.
_DEFAULT_COLREGS: dict[str, Any] = {
    "enabled": False,
    "penalty_scale": 1.0,     # 최대 각속도로 좌회전할 때의 스텝당 벌점
    "deadband": 0.1,          # 최대 각속도의 이 비율 이하는 벌하지 않는다
    # 좌회전을 벌하는 위험 구간을 CPA 벌점과 따로 넓힐 수 있다. None이면 reward의
    # cpa_safety_domain_m / cpa_time_horizon_s를 그대로 쓴다(기본). 이 값을 주면 충돌 위험
    # 추적기 전체(판정 고정, 항로 이탈 면제 구간 포함)가 이 기준으로 바뀐다.
    "risk_enter_dcpa_m": None,
    "risk_horizon_s": None,
    # 마주침·피할 의무 횡단에서 규칙과 반대쪽으로 지나쳤을 때 최근접을 지나는 순간 한 번만 받는 벌점
    # (양수로 적는다. 0이면 끈다). 마주침은 상대를 내 우현에 두고 지난 경우, 횡단은 상대의 앞을
    # 가로지른 경우가 해당한다.
    "pass_penalty": 0.0,
    # 위험 중(마주침·피할 의무 횡단)에 지금 침로를 유지하면 규칙과 반대쪽으로 지나치게 될 때
    # 스텝마다 받는 벌점(양수, 0이면 끈다). pass_penalty가 지나친 뒤 한 번 주는 희소 신호라면
    # 이쪽은 지나치기 전 매 스텝의 촘촘한 신호다. 예측은 현재 속도 유지(CPA) 기준이다.
    "side_penalty": 0.0,
    "rudder_lock": None,      # 아래 _DEFAULT_RUDDER_LOCK의 덮어쓰기 (좌현 타 제한)
}
# 규칙상 우현으로만 피해야 하는 동안 좌현 타를 막는 제약(벌점이 아니라 행동 제한). 기본은 꺼짐이다.
# 막는 조건: 충돌 위험이 진행 중(추적기 active)이고 아직 최근접을 지나치지 않았으며(TCPA > 0),
# 그 배에 고정된 판정이 roles에 들어 있을 때. 위험이 시작되는 시점은 위험 추적기 기준이라
# reward.colregs.risk_horizon_s를 키우면 제약도 그만큼 일찍 켜진다.
# 이때 양의 러더(좌현)를 0으로 잘라낸다. 우현 러더와 스로틀은 건드리지 않는다.
# 다만 우현 앞쪽(정선수 ~ 우현 110도) 안에 위험물이나 다른 배가 override 거리 안에 있으면
# 제약을 풀어 좌현으로 틀 수 있게 한다(우현으로만 피하다 좌초·충돌하지 않도록).
_DEFAULT_RUDDER_LOCK: dict[str, Any] = {
    "enabled": False,
    "roles": ["head_on", "crossing_give_way"],   # 14조 마주침, 15조 우현 횡단(피할 의무)
    "override_hazard_m": 200.0,
    "override_ship_m": 300.0,
    "override_sector_deg": 110.0,
}
_DEFAULT_STOP_PENALTY: dict[str, Any] = {
    "enabled": False,
    "scale": 0.1,             # 스로틀이 threshold 이하인 스텝마다 받는 벌점
    "threshold": 0.01,
    # True면 충돌 위험 판정이 없는 스텝에서만 벌한다. 위험할 때의 감속은 규칙상 허용되는 회피다.
    "only_without_risk": False,
    # only_without_risk가 True일 때 위험 중의 스텝당 벌점(기본 0 = 면제). 위험 중에도 약하게 벌한다.
    "scale_in_risk": 0.0,
}
_DEFAULT_CROSS_TRACK: dict[str, Any] = {
    "enabled": False,
    "max_penalty": 0.02,      # 스텝당 상한
    "saturation_m": 200.0,    # 이 거리에서 상한에 닿는다 (관측값 정규화에도 쓴다)
    "risk_weight": 0.0,       # 충돌 위험 중의 벌점 비율 (0 = 면제, 1 = 똑같이)
}
# 위험 시작 기준은 기존 cpa_safety_domain_m / cpa_time_horizon_s를 그대로 쓴다.
_DEFAULT_COLLISION_RISK: dict[str, Any] = {
    "exit_dcpa_m": 150.0,
    "clear_time_s": 10.0,
    "passed_time_s": 5.0,
}
# 조우 배 난수를 기존 난수열과 분리하는 상수. 같은 시드면 조우 배를 켜도 맵이 그대로다.
_ENCOUNTER_STREAM = 0x454E43


def _merged_block(overrides: dict[str, Any] | None, defaults: dict[str, Any], name: str) -> dict[str, Any]:
    """새 설정 블록용 병합. 오타가 조용히 무시되지 않도록 모르는 키는 거부한다."""
    unknown = set(overrides or {}) - set(defaults)
    if unknown:
        raise ValueError(f"{name}에 알 수 없는 설정이 있습니다: {sorted(unknown)}")
    return _merged(overrides, defaults)


def _merged(overrides: dict[str, Any] | None, defaults: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    if overrides:
        merged.update(overrides)
    return merged


class ASVOceanEnv(gym.Env):
    """기후·해양 데이터를 결합한 연속제어 ASV 충돌회피/기상회피 환경.

    Args:
        world_size_m: 정사각 연속 평면의 한 변 길이[m].
        dt_s: 물리 스텝 간격[s].
        physics_substeps: step()당 오일러 적분 서브스텝 수.
        max_episode_time_s: 에피소드 최대 시뮬레이션 시간[s] (초과 시 truncated).
        goal_radius_m: 이 반경 이내 도달 시 목표 달성.
        climate: {"mode": "random"|"fixed", "fixed_regime": str, "weights": dict|None}
        ocean_field: 필드 생성기 하이퍼파라미터 (해상도, 갱신주기, 상관길이 등).
        ship: ShipParams에 대응하는 선박 제원.
        traffic: 타선박 트래픽 설정.
        hazards: 정적 위험물 설정.
        observation: 관측 벡터 구성 설정.
        reward: 보상 항별 가중치.
        render_mode: "human" | "rgb_array" | None.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        world_size_m: float = 2000.0,
        dt_s: float = 1.0,
        physics_substeps: int = 4,
        max_episode_time_s: float = 1800.0,
        goal_radius_m: float = 30.0,
        climate: dict[str, Any] | None = None,
        ocean_field: dict[str, Any] | None = None,
        ship: dict[str, Any] | None = None,
        traffic: dict[str, Any] | None = None,
        hazards: dict[str, Any] | None = None,
        observation: dict[str, Any] | None = None,
        reward: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.world_size_m = float(world_size_m)
        self.dt_s = float(dt_s)
        self.physics_substeps = int(physics_substeps)
        self.max_episode_time_s = float(max_episode_time_s)
        self.goal_radius_m = float(goal_radius_m)
        self.render_mode = render_mode

        self.climate_cfg = _merged(climate, _DEFAULT_CLIMATE)
        self.ocean_field_cfg = _merged(ocean_field, _DEFAULT_OCEAN_FIELD)
        ship_cfg = _merged(ship, _DEFAULT_SHIP)
        self.ship_params = ShipParams(
            length_m=ship_cfg["length_m"],
            max_speed_mps=ship_cfg["max_speed_mps"],
            max_rudder_rad=np.deg2rad(ship_cfg["max_rudder_deg"]),
            nomoto_T=ship_cfg["nomoto_T"],
            nomoto_K=ship_cfg["nomoto_K"],
            surge_time_const_s=ship_cfg["surge_time_const_s"],
            water_drag_coef=ship_cfg["water_drag_coef"],
            wind_drag_coef=ship_cfg["wind_drag_coef"],
            wave_drag_coef=ship_cfg["wave_drag_coef"],
            hs_limit_m=ship_cfg["hs_limit_m"],
        )
        self.traffic_cfg = _merged(traffic, _DEFAULT_TRAFFIC)
        self.hazards_cfg = _merged(hazards, _DEFAULT_HAZARDS)
        self.observation_cfg = _merged(observation, _DEFAULT_OBSERVATION)
        self.reward_cfg = _merged(reward, _DEFAULT_REWARD)

        self.encounter_cfg = _merged_block(
            self.traffic_cfg.get("encounter"), DEFAULT_ENCOUNTER, "traffic.encounter")
        bad_types = set(self.encounter_cfg["types"]) - set(ENCOUNTER_TYPES)
        if bad_types or not self.encounter_cfg["types"]:
            raise ValueError(
                f"traffic.encounter.types는 {ENCOUNTER_TYPES} 중에서 하나 이상 골라야 합니다: "
                f"{self.encounter_cfg['types']}")
        self.colregs_cfg = _merged_block(
            self.reward_cfg.get("colregs"), _DEFAULT_COLREGS, "reward.colregs")
        self.cross_track_cfg = _merged_block(
            self.reward_cfg.get("cross_track"), _DEFAULT_CROSS_TRACK, "reward.cross_track")
        self.stop_cfg = _merged_block(
            self.reward_cfg.get("stop_penalty"), _DEFAULT_STOP_PENALTY, "reward.stop_penalty")
        self._use_stop_penalty = bool(self.stop_cfg["enabled"])
        self.lock_cfg = _merged_block(
            self.colregs_cfg["rudder_lock"],
            _DEFAULT_RUDDER_LOCK, "reward.colregs.rudder_lock")
        self._use_lock = bool(self.lock_cfg["enabled"])
        self._lock_roles = frozenset(self.lock_cfg["roles"])
        risk_cfg = _merged_block(
            self.reward_cfg.get("collision_risk"), _DEFAULT_COLLISION_RISK, "reward.collision_risk")
        self._use_encounter = bool(self.encounter_cfg["enabled"])
        self._use_colregs = bool(self.colregs_cfg["enabled"])
        self._use_cross_track = bool(self.cross_track_cfg["enabled"])
        self._risk: CollisionRiskTracker | None = None
        self._prev_tcpa: dict[int, float] = {}
        self._pass_done: set[int] = set()
        self._use_role_obs = bool(self.observation_cfg["include_risk_roles"])
        if (self._use_encounter or self._use_colregs or self._use_cross_track or self._use_role_obs
                or self._use_lock):
            self._risk = CollisionRiskTracker(
                enter_dcpa_m=self.colregs_cfg["risk_enter_dcpa_m"] or self.reward_cfg["cpa_safety_domain_m"],
                horizon_s=self.colregs_cfg["risk_horizon_s"] or self.reward_cfg["cpa_time_horizon_s"],
                **risk_cfg,
            )

        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        n_forecast = len(self.observation_cfg["forecast_points_m"])
        self._k_ship = int(self.observation_cfg["max_tracked_ships"])
        self._k_hazard = int(self.observation_cfg["max_tracked_hazards"])
        self._n_climate = len(_CLIMATE_NAMES) if self.observation_cfg["include_climate_onehot"] else 0
        obs_dim = (
            _OWN_BLOCK_DIM
            + _LOCAL_OCEAN_DIM
            + 2 * n_forecast
            + self._n_climate
            + _HAZARD_FIELD_DIM * self._k_hazard
            + _SHIP_FIELD_DIM * self._k_ship
            + (1 if self._use_cross_track else 0)
            + (len(_ROLE_OBS_ORDER) if self._use_role_obs else 0)
        )
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        self._rng: np.random.Generator = np.random.default_rng()
        self._encounter_rng: np.random.Generator = np.random.default_rng()
        self._encounter: Encounter | None = None
        self._traffic = TrafficManager(
            n_ships=self.traffic_cfg["n_dynamic_ships"],
            world_size_m=self.world_size_m,
            rng=self._rng,
            reactive_fraction=self.traffic_cfg["reactive_fraction"],
            reaction_radius_m=self.traffic_cfg["reaction_radius_m"],
        )

        self._ocean: OceanState | None = None
        self._climate = None
        self._own = ShipState(x=0.0, y=0.0, heading_rad=0.0)
        self._start = np.zeros(2)
        self._goal = np.zeros(2)
        self._hazards = np.zeros((0, 2))
        self._sim_time = 0.0
        self._step_count = 0
        self._prev_dist_to_goal = 0.0
        self._renderer = None

    # ------------------------------------------------------------------ reset

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._traffic.rng = self._rng
            self._encounter_rng = np.random.default_rng([seed, _ENCOUNTER_STREAM])
        self._sim_time = 0.0
        self._step_count = 0

        if self.climate_cfg["mode"] == "fixed":
            self._climate = CLIMATE_REGISTRY[self.climate_cfg["fixed_regime"]]
        else:
            self._climate = sample_climate_regime(self._rng, self.climate_cfg.get("weights"))

        self._ocean = OceanState(
            climate=self._climate,
            resolution=self.ocean_field_cfg["resolution"],
            extent_m=self.world_size_m,
            field_update_interval_s=self.ocean_field_cfg["update_interval_s"],
            rng=self._rng,
            current_correlation_length_m=self.ocean_field_cfg["current_correlation_length_m"],
            wind_correlation_length_m=self.ocean_field_cfg["wind_correlation_length_m"],
            wave_correlation_length_m=self.ocean_field_cfg["wave_correlation_length_m"],
            time_correlation_s=self.ocean_field_cfg["time_correlation_s"],
        )

        min_sep = max(self.world_size_m * 0.3, self.goal_radius_m * 3)
        start = self._sample_free_point([])
        goal = self._sample_free_point([(start, min_sep)])
        self._start = start
        self._goal = goal

        exclude = [(start, self.goal_radius_m * 2), (goal, self.goal_radius_m * 2)]
        hazard_positions = []
        min_hazard_radius = self.hazards_cfg["min_hazard_radius_m"]
        for _ in range(int(self.hazards_cfg["n_static"])):
            pos = self._sample_free_point(exclude, min_radius=min_hazard_radius * 2)
            hazard_positions.append(pos)
            exclude.append((pos, min_hazard_radius * 2))
        self._hazards = np.array(hazard_positions) if hazard_positions else np.zeros((0, 2))

        heading0 = float(np.arctan2(goal[1] - start[1], goal[0] - start[0]))
        self._own = ShipState(x=float(start[0]), y=float(start[1]), heading_rad=heading0, u_mps=0.0, r_rad_s=0.0)

        self._traffic.reset(exclude_zones=exclude)
        if self._risk is not None:
            self._risk.reset()
        self._prev_tcpa, self._pass_done = {}, set()
        if self._use_encounter:
            self._add_encounter_ship(heading0)

        own_pos = np.array([self._own.x, self._own.y])
        self._prev_dist_to_goal = float(np.hypot(*(self._goal - own_pos)))

        return self._get_obs(), self._get_info()

    def _add_encounter_ship(self, heading0: float) -> None:
        """기존 배들 뒤에 조우 배 1척을 덧붙인다. 기존 난수열은 소비하지 않는다."""
        def query(pos: np.ndarray):
            wave_hs, wave_dir = self._ocean.query_wave(pos)
            return self._ocean.query_current(pos), self._ocean.query_wind(pos), wave_hs, wave_dir

        longest = float(np.hypot(*(self._goal - self._start))) * self.encounter_cfg["meet_fraction"][1]
        progress = straight_run_progress(
            self._start, heading0, longest, self.ship_params, query,
            self.dt_s, self.physics_substeps, self.max_episode_time_s,
        )
        self._encounter = generate_encounter(
            self._encounter_rng, self.encounter_cfg, self._start, self._goal, progress,
            self.dt_s, self.world_size_m, self._hazards, self.hazards_cfg["min_hazard_radius_m"] * 2,
        )
        if self._encounter is not None:
            self._traffic.ships.append(self._encounter.ship)

    def _sample_free_point(
        self, exclude_zones: list[tuple[np.ndarray, float]], min_radius: float = 0.0
    ) -> np.ndarray:
        margin = self.world_size_m * 0.05
        pos = np.zeros(2)
        for _ in range(200):
            pos = self._rng.uniform(margin, self.world_size_m - margin, size=2)
            if all(float(np.hypot(*(pos - c))) >= max(r, min_radius) for c, r in exclude_zones):
                return pos
        return pos

    # ------------------------------------------------------------------- step

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        action = np.asarray(action, dtype=np.float32)
        rudder_cmd = float(np.clip(action[0], -1.0, 1.0))
        throttle_cmd = float(np.clip(action[1], 0.0, 1.0))

        pos = np.array([self._own.x, self._own.y])
        current_uv = self._ocean.query_current(pos)
        wind_uv = self._ocean.query_wind(pos)
        wave_hs, wave_dir = self._ocean.query_wave(pos)

        rudder_locked, lock_state = False, 0
        if self._use_lock:
            lock_state = self._lock_state(pos, self._own_ground_velocity(current_uv))
            if lock_state == 1 and rudder_cmd > 0.0:
                rudder_locked, rudder_cmd = True, 0.0

        self._own, _physics_info = step_ship(
            self._own, rudder_cmd, throttle_cmd, self.ship_params,
            current_uv, wind_uv, wave_hs, wave_dir, self.dt_s,
            substeps=self.physics_substeps,
        )
        self._traffic.step(self.dt_s, self._own, self._own_ground_velocity(current_uv))
        self._ocean.advance(self.dt_s)
        self._sim_time += self.dt_s

        own_pos = np.array([self._own.x, self._own.y])
        dist_to_goal = float(np.hypot(*(self._goal - own_pos)))
        reached_goal = dist_to_goal <= self.goal_radius_m

        traffic_pos = self._traffic.positions()
        if len(traffic_pos) > 0:
            traffic_dists = np.hypot(*(traffic_pos - own_pos).T)
            min_ship_dist = float(traffic_dists.min())
        else:
            traffic_dists = np.zeros(0)
            min_ship_dist = float("inf")
        collision = min_ship_dist < max(self.ship_params.length_m, 10.0)

        if len(self._hazards) > 0:
            hazard_dists = np.hypot(*(self._hazards - own_pos).T)
            min_hazard_dist = float(hazard_dists.min())
        else:
            hazard_dists = np.zeros(0)
            min_hazard_dist = float("inf")
        grounded_hazard = min_hazard_dist < self.hazards_cfg["min_hazard_radius_m"]
        out_of_bounds = not (0.0 <= self._own.x <= self.world_size_m and 0.0 <= self._own.y <= self.world_size_m)
        grounded = bool(grounded_hazard or out_of_bounds)

        terminated = bool(reached_goal or collision or grounded)
        truncated = self._sim_time >= self.max_episode_time_s

        reward, breakdown = self._compute_reward(
            dist_to_goal, traffic_pos, wave_hs, rudder_cmd, throttle_cmd,
            current_uv, reached_goal, collision, grounded,
        )
        self._prev_dist_to_goal = dist_to_goal

        info = self._get_info()
        info["collision"] = bool(collision or grounded)
        info["grounded"] = grounded
        info["reached_goal"] = bool(reached_goal)
        info["reward_breakdown"] = breakdown
        info["rudder_locked"] = rudder_locked
        info["lock_state"] = lock_state      # 0 해당 없음, 1 좌현 타 제한 중, 2 제한 대상이지만 예외로 풀림
        finite_dists = [d for d in (min_ship_dist, min_hazard_dist) if np.isfinite(d)]
        info["min_obstacle_distance"] = min(finite_dists) if finite_dists else float("inf")

        return self._get_obs(), reward, terminated, truncated, info

    def _own_ground_velocity(self, current_uv: np.ndarray) -> np.ndarray:
        return np.array([
            self._own.u_mps * np.cos(self._own.heading_rad) + current_uv[0],
            self._own.u_mps * np.sin(self._own.heading_rad) + current_uv[1],
        ])

    def _cross_track_error(self) -> float:
        return cross_track_error(np.array([self._own.x, self._own.y]), self._start, self._goal)

    def _port_turn_locked(self, own_pos: np.ndarray, own_vel: np.ndarray) -> bool:
        """지금 좌현 타를 막아야 하는가(진행 중인 위험 + 최근접 전 + 해당 판정, 우현 앞 장애물 없음)."""
        return self._lock_state(own_pos, own_vel) == 1

    def _lock_state(self, own_pos: np.ndarray, own_vel: np.ndarray) -> int:
        """0 = 제한 대상 아님, 1 = 좌현 타 제한 중, 2 = 제한 대상이지만 우현 앞 장애물 때문에 예외로 풀림."""
        if self._risk is None or len(self._traffic.ships) == 0:
            return 0
        traffic_pos = self._traffic.positions()
        traffic_vel = self._traffic.velocities()
        active = self._risk.active_roles()
        locked_ids = []
        for i, role in active.items():
            if role not in self._lock_roles or i >= len(traffic_pos):
                continue
            _, tcpa = closest_point_of_approach(own_pos, own_vel, traffic_pos[i], traffic_vel[i])
            if tcpa > 0.0:
                locked_ids.append(i)
        if not locked_ids:
            return 0
        return 2 if self._starboard_blocked(own_pos, traffic_pos, set(locked_ids)) else 1

    def _starboard_blocked(self, own_pos: np.ndarray, traffic_pos: np.ndarray, skip: set[int]) -> bool:
        """우현 앞쪽 부채꼴에 위험물이나 (피해야 할 배가 아닌) 다른 배가 가까이 있는가."""
        lock = self.lock_cfg
        sector = float(np.deg2rad(lock["override_sector_deg"]))

        def starboard_side(point: np.ndarray) -> bool:
            off = point - own_pos
            bearing = float(wrap_angle(np.arctan2(off[1], off[0]) - self._own.heading_rad))
            return -sector <= bearing <= 0.0

        if len(self._hazards) > 0:
            d = np.hypot(*(self._hazards - own_pos).T)
            for k in np.flatnonzero(d < lock["override_hazard_m"]):
                if starboard_side(self._hazards[k]):
                    return True
        for i in range(len(traffic_pos)):
            if i in skip:
                continue
            if np.hypot(*(traffic_pos[i] - own_pos)) < lock["override_ship_m"] and starboard_side(traffic_pos[i]):
                return True
        return False

    def _update_risk(self, own_pos, own_vel, traffic_pos, traffic_vel) -> None:
        for i, ship in enumerate(self._traffic.ships):
            x, y = traffic_pos[i]
            if not (0.0 < x < self.world_size_m and 0.0 < y < self.world_size_m):
                # 맵 경계에 막힌 배는 멈춰 있어도 속도가 남아 있어 가짜 위험을 만든다
                self._risk.drop(i)
                continue
            dcpa, tcpa = closest_point_of_approach(own_pos, own_vel, traffic_pos[i], traffic_vel[i])
            bearing = float(np.arctan2(y - own_pos[1], x - own_pos[0])) - self._own.heading_rad
            self._risk.update(i, dcpa, tcpa, bearing, ship.heading_rad - self._own.heading_rad, self.dt_s)

    def _side_penalty(self, own_pos, own_vel, traffic_pos, traffic_vel) -> float:
        """현재 속도를 유지했을 때 최근접에서 규칙과 반대쪽이면 스텝당 벌점(배가 여러 척이어도 한 번)."""
        speed = float(np.hypot(*own_vel))
        if speed < 1e-6:
            return 0.0
        for i in range(len(traffic_pos)):
            role = self._risk.role_of(i)
            if role not in (HEAD_ON, CROSSING_GIVE_WAY):
                continue
            _, tcpa = closest_point_of_approach(own_pos, own_vel, traffic_pos[i], traffic_vel[i])
            if tcpa <= 0.0:
                continue                                    # 이미 지나쳤다
            own_cpa = own_pos + own_vel * tcpa
            other_cpa = traffic_pos[i] + traffic_vel[i] * tcpa
            if role == HEAD_ON:
                r = other_cpa - own_cpa
                wrong = own_vel[0] * r[1] - own_vel[1] * r[0] < 0.0     # 상대가 내 우현 쪽을 지난다
            else:
                v = traffic_vel[i]
                vn = float(np.hypot(*v))
                wrong = vn > 1e-6 and float(np.dot(own_cpa - other_cpa, v / vn)) > 0.0   # 상대 앞을 지난다
            if wrong:
                return -self.colregs_cfg["side_penalty"]
        return 0.0

    def _pass_penalty(self, own_pos, own_vel, traffic_pos, traffic_vel) -> float:
        """최근접을 지나는 순간(TCPA가 양수에서 0 이하로) 규칙과 반대쪽이면 한 번만 벌한다."""
        total = 0.0
        for i, ship in enumerate(self._traffic.ships):
            _, tcpa = closest_point_of_approach(own_pos, own_vel, traffic_pos[i], traffic_vel[i])
            prev, self._prev_tcpa[i] = self._prev_tcpa.get(i), tcpa
            role = self._risk.role_of(i)
            if role not in (HEAD_ON, CROSSING_GIVE_WAY) or i in self._pass_done:
                continue
            if prev is None or not (prev > 0.0 >= tcpa):
                continue
            self._pass_done.add(i)
            offset = traffic_pos[i] - own_pos
            if role == HEAD_ON:
                bearing = float(wrap_angle(np.arctan2(offset[1], offset[0]) - self._own.heading_rad))
                wrong = bearing < 0.0                      # 상대가 내 우현 쪽: 우현 대 우현
            else:
                wrong = float(np.dot(-offset, [np.cos(ship.heading_rad), np.sin(ship.heading_rad)])) > 0.0
            if wrong:
                total -= self.colregs_cfg["pass_penalty"]
        return total

    def _compute_reward(
        self, dist_to_goal, traffic_pos, wave_hs, rudder_cmd, throttle_cmd,
        current_uv, reached_goal, collision, grounded,
    ) -> tuple[float, dict[str, float]]:
        rc = self.reward_cfg
        own_pos = np.array([self._own.x, self._own.y])
        own_vel = self._own_ground_velocity(current_uv)

        shaping = potential_shaping(
            self._prev_dist_to_goal, dist_to_goal, rc["shaping_alpha"], rc["shaping_gamma"]
        )

        cpa_total = 0.0
        traffic_vel = self._traffic.velocities()
        for i in range(len(traffic_pos)):
            dcpa, tcpa = closest_point_of_approach(own_pos, own_vel, traffic_pos[i], traffic_vel[i])
            cpa_total += cpa_risk_penalty(
                dcpa, tcpa, rc["cpa_safety_domain_m"], rc["cpa_time_horizon_s"], rc["cpa_penalty_scale"]
            )

        sea_penalty = seakeeping_penalty(wave_hs, self.ship_params.hs_limit_m, rc["seakeeping_penalty_scale"])

        heading_vec = np.array([np.cos(self._own.heading_rad), np.sin(self._own.heading_rad)])
        current_along = float(np.dot(current_uv, heading_vec))
        fuel = fuel_cost(throttle_cmd, rudder_cmd, current_along, rc["fuel_cost_scale"])

        terminal = 0.0
        if reached_goal:
            terminal += rc["goal_bonus"]
        if grounded:
            terminal += rc["grounding_penalty"]
        elif collision:
            terminal += rc["collision_penalty"]

        total = shaping + cpa_total + sea_penalty + fuel + terminal
        breakdown = {
            "shaping": shaping, "cpa": cpa_total, "seakeeping": sea_penalty,
            "fuel": fuel, "terminal": terminal,
        }

        stopped = throttle_cmd <= self.stop_cfg["threshold"]
        if self._use_stop_penalty and not (self.stop_cfg["only_without_risk"] and self._risk is not None):
            breakdown["stop"] = -self.stop_cfg["scale"] if stopped else 0.0
            total += breakdown["stop"]

        if self._risk is not None:
            self._update_risk(own_pos, own_vel, traffic_pos, traffic_vel)
            roles = list(self._risk.active_roles().values())
            if self._use_stop_penalty and self.stop_cfg["only_without_risk"]:
                breakdown["stop"] = (-(self.stop_cfg["scale_in_risk"] if roles else self.stop_cfg["scale"])
                                     if stopped else 0.0)
                total += breakdown["stop"]
            if self.colregs_cfg["side_penalty"] > 0.0:
                breakdown["side"] = self._side_penalty(own_pos, own_vel, traffic_pos, traffic_vel)
                total += breakdown["side"]
            if self.colregs_cfg["pass_penalty"] > 0.0:
                breakdown["pass"] = self._pass_penalty(own_pos, own_vel, traffic_pos, traffic_vel)
                total += breakdown["pass"]
            if self._use_colregs:
                # 해당하는 배가 여러 척이어도 스텝당 한 번만 벌한다
                forbidden = any(role in NO_PORT_TURN_ROLES for role in roles)
                max_yaw_rate = self.ship_params.nomoto_K * self.ship_params.max_rudder_rad
                breakdown["colregs"] = port_turn_penalty(
                    self._own.r_rad_s, max_yaw_rate,
                    self.colregs_cfg["penalty_scale"], self.colregs_cfg["deadband"],
                ) if forbidden else 0.0
                total += breakdown["colregs"]
            if self._use_cross_track:
                ct = self.cross_track_cfg
                breakdown["cross_track"] = cross_track_penalty(
                    self._cross_track_error(), ct["max_penalty"], ct["saturation_m"],
                    weight=ct["risk_weight"] if roles else 1.0,
                )
                total += breakdown["cross_track"]
        return float(total), breakdown

    # -------------------------------------------------------------- 관측 구성

    def _get_obs(self) -> np.ndarray:
        own_pos = np.array([self._own.x, self._own.y])
        scale = self.world_size_m
        max_speed = max(self.ship_params.max_speed_mps, 1e-6)

        to_goal = self._goal - own_pos
        dist_goal = float(np.hypot(*to_goal))
        bearing_goal = wrap_angle(float(np.arctan2(to_goal[1], to_goal[0])) - self._own.heading_rad)
        own_block = np.array([
            np.clip(dist_goal / scale, 0.0, 1.0),
            np.sin(bearing_goal), np.cos(bearing_goal),
            np.clip(self._own.u_mps / max_speed, 0.0, 1.0),
            np.clip(self._own.r_rad_s / (2 * np.pi), -1.0, 1.0),
            np.sin(self._own.heading_rad), np.cos(self._own.heading_rad),
        ], dtype=np.float32)

        current_uv = self._ocean.query_current(own_pos)
        wind_uv = self._ocean.query_wind(own_pos)
        wave_hs, wave_dir = self._ocean.query_wave(own_pos)

        def _vec_block(vec: np.ndarray, ref_scale: float) -> np.ndarray:
            speed = float(np.hypot(*vec))
            if speed > 1e-6:
                angle = wrap_angle(float(np.arctan2(vec[1], vec[0])) - self._own.heading_rad)
            else:
                angle = 0.0
            return np.array(
                [np.clip(speed / ref_scale, 0.0, 1.0), np.sin(angle), np.cos(angle)], dtype=np.float32
            )

        current_ref = max(self._climate.current_speed_mean + 3 * self._climate.current_speed_std, 1e-3)
        wind_ref = max(self._climate.wind_speed_mean + 3 * self._climate.wind_speed_std, 1e-3)
        current_block = _vec_block(current_uv, current_ref)
        wind_block = _vec_block(wind_uv, wind_ref)

        wave_angle = wrap_angle(wave_dir - self._own.heading_rad)
        hs_limit = max(self.ship_params.hs_limit_m, 1e-3)
        wave_block = np.array([
            np.clip(wave_hs / hs_limit, 0.0, 2.0) / 2.0,
            np.sin(wave_angle), np.cos(wave_angle),
        ], dtype=np.float32)
        local_ocean_block = np.concatenate([current_block, wind_block, wave_block])

        forecast_points = self.observation_cfg["forecast_points_m"]
        if forecast_points:
            heading_vec = np.array([np.cos(self._own.heading_rad), np.sin(self._own.heading_rad)])
            offsets = np.array([heading_vec * d for d in forecast_points])
            query_pts = own_pos + offsets
            hs_forecast, _ = self._ocean.query_wave(query_pts)
            current_forecast = self._ocean.query_current(query_pts)
            current_along = current_forecast @ heading_vec
            forecast_rows = np.stack([
                np.clip(np.atleast_1d(hs_forecast) / hs_limit, 0.0, 2.0) / 2.0,
                np.clip(current_along / max_speed, -1.0, 1.0),
            ], axis=-1)
            forecast_block = forecast_rows.reshape(-1).astype(np.float32)
        else:
            forecast_block = np.zeros(0, dtype=np.float32)

        if self._n_climate > 0:
            climate_block = np.array(
                [1.0 if name == self._climate.name else 0.0 for name in _CLIMATE_NAMES], dtype=np.float32
            )
        else:
            climate_block = np.zeros(0, dtype=np.float32)

        hazard_block = self._topk_hazard_block(scale)
        ship_block = self._topk_ship_block(scale)

        blocks = [own_block, local_ocean_block, forecast_block, climate_block, hazard_block, ship_block]
        if self._use_cross_track:
            # 기존 관측의 위치가 바뀌지 않도록 맨 뒤에 붙인다. 양수 = 항로의 우현 쪽
            blocks.append(np.array([self._cross_track_error() / self.cross_track_cfg["saturation_m"]]))
        if self._use_role_obs:
            active = set(self._risk.active_roles().values())
            blocks.append(np.array([1.0 if role in active else 0.0 for role in _ROLE_OBS_ORDER]))
        obs = np.concatenate(blocks).astype(np.float32)
        return np.clip(obs, -1.0, 1.0)

    def _topk_hazard_block(self, scale: float) -> np.ndarray:
        k = self._k_hazard
        own_pos = np.array([self._own.x, self._own.y])
        positions = self._hazards
        if len(positions) == 0:
            return np.tile(np.array([1.0, 0.0, 1.0], dtype=np.float32), k)
        rel = positions - own_pos
        dists = np.hypot(rel[:, 0], rel[:, 1])
        order = np.argsort(dists)[:k]
        rows = []
        for idx in order:
            bearing = wrap_angle(float(np.arctan2(rel[idx, 1], rel[idx, 0])) - self._own.heading_rad)
            rows.append([np.clip(dists[idx] / scale, 0.0, 1.0), np.sin(bearing), np.cos(bearing)])
        block = np.array(rows, dtype=np.float32).reshape(-1) if rows else np.zeros(0, dtype=np.float32)
        pad_n = k - len(order)
        if pad_n > 0:
            pad_row = np.array([1.0, 0.0, 1.0], dtype=np.float32)
            block = np.concatenate([block, np.tile(pad_row, pad_n)])
        return block

    def _topk_ship_block(self, scale: float) -> np.ndarray:
        k = self._k_ship
        own_pos = np.array([self._own.x, self._own.y])
        own_vel = np.array([
            self._own.u_mps * np.cos(self._own.heading_rad), self._own.u_mps * np.sin(self._own.heading_rad)
        ])
        positions = self._traffic.positions()
        velocities = self._traffic.velocities()
        pad_row = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
        if len(positions) == 0:
            return np.tile(pad_row, k)

        rel = positions - own_pos
        dists = np.hypot(rel[:, 0], rel[:, 1])
        order = np.argsort(dists)[:k]
        max_speed = max(self.ship_params.max_speed_mps * 2, 1e-6)
        time_horizon = max(self.reward_cfg["cpa_time_horizon_s"], 1e-6)
        rows = []
        for idx in order:
            d = dists[idx]
            bearing = wrap_angle(float(np.arctan2(rel[idx, 1], rel[idx, 0])) - self._own.heading_rad)
            rel_vel = velocities[idx] - own_vel
            dcpa, tcpa = closest_point_of_approach(own_pos, own_vel, positions[idx], velocities[idx])
            closing_rate = -float(np.dot(rel[idx], rel_vel)) / max(d, 1e-6)
            tcpa_norm = np.clip(tcpa / time_horizon, 0.0, 1.0) if tcpa >= 0 else 1.0
            rows.append([
                np.clip(d / scale, 0.0, 1.0), np.sin(bearing), np.cos(bearing),
                np.clip(rel_vel[0] / max_speed, -1.0, 1.0), np.clip(rel_vel[1] / max_speed, -1.0, 1.0),
                np.clip(dcpa / scale, 0.0, 1.0), tcpa_norm,
                np.clip(closing_rate / max_speed, -1.0, 1.0),
            ])
        block = np.array(rows, dtype=np.float32).reshape(-1) if rows else np.zeros(0, dtype=np.float32)
        pad_n = k - len(order)
        if pad_n > 0:
            block = np.concatenate([block, np.tile(pad_row, pad_n)])
        return block

    def _get_info(self) -> dict[str, Any]:
        info = {
            "agent_pos": np.array([self._own.x, self._own.y]),
            "goal_pos": self._goal.copy(),
            "climate_regime": self._climate.name if self._climate else None,
            "sim_time_s": self._sim_time,
            "step_count": self._step_count,
        }
        if self._use_encounter:
            enc = self._encounter
            # None이면 이 맵에는 조우 배를 놓을 자리가 없었다는 뜻이다
            info["encounter"] = None if enc is None else {
                "type": enc.type, "requested_type": enc.requested_type,
                "meet_point": enc.meet_point.copy(), "meet_time_s": enc.meet_time_s,
            }
        if self._risk is not None:
            info["collision_risk_roles"] = self._risk.active_roles()   # {배 번호: 고정된 판정}
        return info

    # -------------------------------------------------------------- snapshot

    def state_snapshot(self) -> dict[str, Any]:
        """한 프레임을 그리는 데 필요한 전체 상태.

        기록·GUI 전용이며 학습 경로에서는 호출되지 않는다. `_get_info()`에 넣지 않은 이유는
        그쪽이 매 스텝 불리기 때문이다 — 배열 복사를 거기 넣으면 학습 30회 x 600k 스텝에
        고스란히 비용이 붙는다. 그래서 필요할 때만 부르는 별도 통로로 뺐다.

        `_get_info()`가 이미 주는 것(agent_pos·goal_pos·climate_regime·sim_time_s·
        step_count)과 겹치지 않게, 여기서는 거기 없는 것만 담는다.
        """
        traffic_pos = self._traffic.positions()
        traffic_heading = self._traffic.headings()
        if len(traffic_pos) > 0:
            traffic = np.column_stack([traffic_pos, traffic_heading]).astype(np.float32)
        else:
            traffic = np.zeros((0, 3), dtype=np.float32)

        return {
            # x, y, heading, 전진속도, 회두각속도
            "own": np.array([self._own.x, self._own.y, self._own.heading_rad,
                             self._own.u_mps, self._own.r_rad_s], dtype=np.float32),
            "traffic": traffic,                                  # (N, 3) x, y, heading
            "goal": self._goal.astype(np.float32).copy(),
            "hazards": self._hazards.astype(np.float32).copy(),
            "climate": self._climate.name if self._climate else None,
            "sim_time_s": float(self._sim_time),
            "step_count": int(self._step_count),
        }

    def field_snapshot(self, grid_n: int = 16) -> dict[str, np.ndarray]:
        """해류·바람·파고를 grid_n x grid_n 격자로 조회.

        필드는 `ocean_field.update_interval_s`(기본 60초)마다만 갱신되므로 매 스텝 부를
        필요가 없다. 30분 에피소드라면 31장이면 충분하다.

        반환 배열은 imshow 관례(행=y)에 맞춰 (grid_n, grid_n[, 2]) 형태다.
        """
        if self._ocean is None:
            raise RuntimeError("reset()을 먼저 호출해야 합니다.")

        axis = np.linspace(0.0, self.world_size_m, grid_n)
        gx, gy = np.meshgrid(axis, axis)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

        hs, _ = self._ocean.query_wave(pts)
        return {
            "current": self._ocean.query_current(pts).reshape(grid_n, grid_n, 2).astype(np.float32),
            "wind": self._ocean.query_wind(pts).reshape(grid_n, grid_n, 2).astype(np.float32),
            "wave": np.asarray(hs).reshape(grid_n, grid_n).astype(np.float32),
        }

    # ---------------------------------------------------------------- render

    def render(self):
        if self.render_mode is None:
            return None
        from src.envs.ocean.renderer import OceanRenderer

        if self._renderer is None:
            self._renderer = OceanRenderer(self.world_size_m)
        return self._renderer.render(
            self._own, self._goal, self._hazards, self._traffic, self._ocean, mode=self.render_mode
        )

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
