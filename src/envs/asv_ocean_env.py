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

from src.envs.ocean.encounter import (
    nominal_track,
    nominal_travel_distance,
    place_encounters,
    weather_track,
)
from src.envs.ocean.fields import CLIMATE_REGISTRY, OceanState, sample_climate_regime
from src.envs.ocean.rewards import (
    closest_point_of_approach,
    cpa_risk_penalty,
    fuel_cost,
    potential_shaping,
    seakeeping_penalty,
)
from src.envs.ocean.ship_dynamics import ShipParams, ShipState, step_ship, wrap_angle
from src.envs.ocean.traffic import TrafficManager

_CLIMATE_NAMES = list(CLIMATE_REGISTRY.keys())

# 관측 블록 차원 상수 — __init__(observation_space 계산)과 _get_obs()가 항상 일치하도록
# 여기 한 곳에서만 정의한다.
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
    "nomoto_ref_speed_mps": None,  # 값을 주면 회전 성능이 속력에 따라 달라진다 (ship_dynamics.py)
    "turn_drag_coef": 0.0,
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
    # 자선 항로를 가로지르도록 배치할 타선 수. None이면 전부 무작위 배치(기존 과제)이고,
    # 정수 n이면 항상 n척, [lo, hi]면 에피소드마다 균등하게 뽑는다. 나머지는 무작위 배치.
    "encounter_ships": None,
    # 아래 세 옵션의 기본값은 학술대회 논문 때의 동작이다. 새 실험(configs/enc_*)은 모두 바꿔 쓴다.
    "encounter_weather": False,   # True면 조우 위치를 그 에피소드의 실제 날씨로 예측한다
    "reaction_turn": "port",      # "starboard"면 반응형 타선이 COLREGs대로 우현으로 피한다
    "boundary": "clip",           # "respawn"이면 해역을 나간 타선 대신 새 배가 들어온다
}
_DEFAULT_HAZARDS: dict[str, Any] = {"n_static": 3, "min_hazard_radius_m": 20.0}
_DEFAULT_OBSERVATION: dict[str, Any] = {
    "max_tracked_ships": 5,
    "max_tracked_hazards": 3,
    "forecast_points_m": [200.0, 500.0],
    "include_climate_onehot": True,
    # True면 타선의 상대속도·DCPA·TCPA를 보상과 같은 대지속도(해류 포함)로 계산한다.
    # False(논문 때의 동작)면 자선 속도에서 해류가 빠져 보상과 다른 위험을 보게 된다.
    "cpa_includes_current": False,
    # True면 회두각속도를 이 배의 최대값(nomoto_K * 최대 타각)으로 나눠 -1~1을 모두 쓴다.
    # False(논문 때의 동작)면 2*pi로 나눠, 전타로 돌아도 0.015에 그친다.
    "yaw_rate_by_max": False,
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
    # 스텝당 시간 벌점(양수로 지정). 0이면 기존 보상과 동일하다.
    "time_penalty": 0.0,
}


def _merged(overrides: dict[str, Any] | None, defaults: dict[str, Any]) -> dict[str, Any]:
    merged = dict(defaults)
    if overrides:
        merged.update(overrides)
    return merged


class _EpisodeStats:
    """에피소드 단위 행동 통계.

    행동 반복 래퍼 바깥에서는 중간 스텝의 info가 보이지 않으므로 환경 안에서 센다.
    그래야 결정 주기가 다른 정책끼리 정지율을 같은 기준(환경 스텝)으로 비교할 수 있다.
    """

    STOP_THROTTLE = 0.01
    SLOW_SPEED_MPS = 0.5

    def __init__(self) -> None:
        self.n = self.stop = self.slow = 0
        self.speed_sum = self.path_m = 0.0
        self.min_ship_m = float("inf")

    def update(self, throttle: float, speed: float, ship_dist: float, moved: np.ndarray) -> None:
        self.n += 1
        self.stop += throttle <= self.STOP_THROTTLE
        self.slow += speed < self.SLOW_SPEED_MPS
        self.speed_sum += speed
        self.path_m += float(np.hypot(*moved))
        self.min_ship_m = min(self.min_ship_m, ship_dist)

    def summary(self, n_encounters: int) -> dict[str, float]:
        return {
            "stop_ratio": self.stop / self.n,       # 스로틀 0을 명령한 비율
            "slow_ratio": self.slow / self.n,       # 실제 대수속도가 0.5 m/s 미만인 비율
            "mean_speed_mps": self.speed_sum / self.n,
            "path_length_m": self.path_m,
            "min_ship_distance_m": self.min_ship_m,
            "n_encounters": n_encounters,
        }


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
            nomoto_ref_speed_mps=ship_cfg["nomoto_ref_speed_mps"],
            turn_drag_coef=ship_cfg["turn_drag_coef"],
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
        )
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        self._rng: np.random.Generator = np.random.default_rng()
        self._traffic = TrafficManager(
            n_ships=self.traffic_cfg["n_dynamic_ships"],
            world_size_m=self.world_size_m,
            rng=self._rng,
            reactive_fraction=self.traffic_cfg["reactive_fraction"],
            reaction_radius_m=self.traffic_cfg["reaction_radius_m"],
            reaction_turn=self.traffic_cfg["reaction_turn"],
            boundary=self.traffic_cfg["boundary"],
        )

        self._ocean: OceanState | None = None
        self._climate = None
        self._own = ShipState(x=0.0, y=0.0, heading_rad=0.0)
        self._goal = np.zeros(2)
        self._hazards = np.zeros((0, 2))
        self._sim_time = 0.0
        self._step_count = 0
        self._prev_dist_to_goal = 0.0
        self._renderer = None
        self._nominal_distance: np.ndarray | None = None
        self._n_encounters = 0
        self._stats = _EpisodeStats()

    # ------------------------------------------------------------------ reset

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._traffic.rng = self._rng
        self._sim_time = 0.0
        self._step_count = 0
        self._stats = _EpisodeStats()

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
        self._place_encounters(start, goal)

        own_pos = np.array([self._own.x, self._own.y])
        self._prev_dist_to_goal = float(np.hypot(*(self._goal - own_pos)))

        return self._get_obs(), self._get_info()

    def _place_encounters(self, start: np.ndarray, goal: np.ndarray) -> None:
        """설정된 수만큼 타선을 자선 항로와 만나는 위치로 옮긴다 (encounter.py 참고)."""
        self._n_encounters = 0
        spec = self.traffic_cfg["encounter_ships"]
        if spec is None:  # 난수를 소비하지 않아 기존 과제의 에피소드가 그대로 유지된다
            return
        n = int(spec) if np.isscalar(spec) else int(self._rng.integers(spec[0], spec[1] + 1))
        rng = self._rng
        if self.traffic_cfg["encounter_weather"]:
            # 배치용 난수를 먼저 떼어 낸다. 예측 뒤에 공용 난수를 더 쓰면 실제 날씨가 예측과 달라진다.
            rng = np.random.default_rng(int(self._rng.integers(2**63)))
            track = weather_track(
                start, goal, self._own.heading_rad, self.ship_params, self._ocean,
                self.max_episode_time_s, self.dt_s, self.physics_substeps,
            )
        else:
            if self._nominal_distance is None:
                self._nominal_distance = nominal_travel_distance(
                    self.ship_params, self.max_episode_time_s, self.dt_s
                )
            track = nominal_track(start, goal, self._nominal_distance)
        self._n_encounters = place_encounters(self._traffic, n, track, self.dt_s, rng)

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

        self._own, _physics_info = step_ship(
            self._own, rudder_cmd, throttle_cmd, self.ship_params,
            current_uv, wind_uv, wave_hs, wave_dir, self.dt_s,
            substeps=self.physics_substeps,
        )
        self._traffic.step(self.dt_s, self._own)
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
        finite_dists = [d for d in (min_ship_dist, min_hazard_dist) if np.isfinite(d)]
        info["min_obstacle_distance"] = min(finite_dists) if finite_dists else float("inf")
        self._stats.update(throttle_cmd, self._own.u_mps, min_ship_dist, own_pos - pos)
        if terminated or truncated:
            info["episode_stats"] = self._stats.summary(self._n_encounters)

        return self._get_obs(), reward, terminated, truncated, info

    def _compute_reward(
        self, dist_to_goal, traffic_pos, wave_hs, rudder_cmd, throttle_cmd,
        current_uv, reached_goal, collision, grounded,
    ) -> tuple[float, dict[str, float]]:
        rc = self.reward_cfg
        own_pos = np.array([self._own.x, self._own.y])
        own_vel = np.array([
            self._own.u_mps * np.cos(self._own.heading_rad) + current_uv[0],
            self._own.u_mps * np.sin(self._own.heading_rad) + current_uv[1],
        ])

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

        time_cost = -float(rc["time_penalty"])
        total = shaping + cpa_total + sea_penalty + fuel + terminal + time_cost
        breakdown = {
            "shaping": shaping, "cpa": cpa_total, "seakeeping": sea_penalty,
            "fuel": fuel, "terminal": terminal,
        }
        if time_cost:  # 0이면 키를 넣지 않는다 — 기존 기록 형식(5항목)을 유지하기 위해
            breakdown["time"] = time_cost
        return float(total), breakdown

    # -------------------------------------------------------------- 관측 구성

    def _get_obs(self) -> np.ndarray:
        own_pos = np.array([self._own.x, self._own.y])
        scale = self.world_size_m
        max_speed = max(self.ship_params.max_speed_mps, 1e-6)

        to_goal = self._goal - own_pos
        dist_goal = float(np.hypot(*to_goal))
        bearing_goal = wrap_angle(float(np.arctan2(to_goal[1], to_goal[0])) - self._own.heading_rad)
        yaw_ref = 2 * np.pi
        if self.observation_cfg["yaw_rate_by_max"]:
            yaw_ref = max(self.ship_params.nomoto_K * self.ship_params.max_rudder_rad, 1e-6)
        own_block = np.array([
            np.clip(dist_goal / scale, 0.0, 1.0),
            np.sin(bearing_goal), np.cos(bearing_goal),
            np.clip(self._own.u_mps / max_speed, 0.0, 1.0),
            np.clip(self._own.r_rad_s / yaw_ref, -1.0, 1.0),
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

        obs = np.concatenate(
            [own_block, local_ocean_block, forecast_block, climate_block, hazard_block, ship_block]
        ).astype(np.float32)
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
        if self.observation_cfg["cpa_includes_current"]:
            own_vel = own_vel + self._ocean.query_current(own_pos)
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
        return {
            "agent_pos": np.array([self._own.x, self._own.y]),
            "goal_pos": self._goal.copy(),
            "climate_regime": self._climate.name if self._climate else None,
            "sim_time_s": self._sim_time,
            "step_count": self._step_count,
        }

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
