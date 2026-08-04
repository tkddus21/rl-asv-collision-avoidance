"""기후(에피소드 레짐) + 해양(순간 필드) 2계층 절차적 생성기.

기후(Climate)는 에피소드 시작 시 1회 샘플링되는 통계적 레짐(평온/보통/폭풍)이며,
해양(Ocean)은 그 레짐이 정한 하이퍼파라미터로 생성되어 에피소드 중 서서히 변하는
순간 필드(해류/바람 벡터장, 파고 스칼라장)다.

새 외부 의존성 없이 numpy만으로 구현한다: 랜덤 위상 + 가우시안 스펙트럼 → 역FFT로
공간적으로 매끄러운 필드를 만들고(Gaussian random field), 각 푸리에 모드를
Ornstein-Uhlenbeck 과정으로 갱신해 "날씨가 서서히 바뀌는" 시간적 상관을 준다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ClimateRegime:
    """에피소드 단위로 고정되는 통계적 기후 레짐. 해양 필드 생성기의 하이퍼파라미터를 정한다."""

    name: str
    current_speed_mean: float
    current_speed_std: float
    wind_speed_mean: float
    wind_speed_std: float
    wave_height_mean: float
    wave_height_std: float
    current_dir_concentration: float  # von Mises kappa (클수록 방향이 일정함)
    wind_dir_concentration: float


# 실측 통계가 아닌 임의 설계값이다 — 절차적 합성 데이터 요구사항상 문제는 아니지만
# 명시해 둔다 (docs/code-analysis.md 참고).
CLIMATE_REGISTRY: dict[str, ClimateRegime] = {
    "calm": ClimateRegime(
        name="calm",
        current_speed_mean=0.3, current_speed_std=0.15,
        wind_speed_mean=3.0, wind_speed_std=1.5,
        wave_height_mean=0.5, wave_height_std=0.3,
        current_dir_concentration=4.0, wind_dir_concentration=4.0,
    ),
    "moderate": ClimateRegime(
        name="moderate",
        current_speed_mean=0.7, current_speed_std=0.3,
        wind_speed_mean=8.0, wind_speed_std=3.0,
        wave_height_mean=1.5, wave_height_std=0.7,
        current_dir_concentration=2.0, wind_dir_concentration=2.0,
    ),
    "storm": ClimateRegime(
        name="storm",
        current_speed_mean=1.2, current_speed_std=0.5,
        wind_speed_mean=18.0, wind_speed_std=5.0,
        wave_height_mean=4.5, wave_height_std=1.5,
        current_dir_concentration=1.0, wind_dir_concentration=1.0,
    ),
}


def sample_climate_regime(
    rng: np.random.Generator, weights: dict[str, float] | None = None
) -> ClimateRegime:
    """레짐을 무작위로 샘플링한다. weights가 없으면 균등 분포."""
    names = list(CLIMATE_REGISTRY.keys())
    probs = None
    if weights:
        probs = np.array([weights.get(n, 0.0) for n in names], dtype=float)
        total = probs.sum()
        probs = probs / total if total > 0 else None
    choice = rng.choice(names, p=probs)
    return CLIMATE_REGISTRY[str(choice)]


def _bilinear_sample(field: np.ndarray, xy: np.ndarray, extent_m: float) -> np.ndarray:
    """(N,2) 월드좌표를 field(res,res)에서 bilinear 보간. 경계 밖은 clip."""
    resolution = field.shape[0]
    dx = extent_m / resolution
    max_idx = resolution - 1.0 - 1e-6

    gx = np.clip(xy[:, 0] / dx, 0.0, max_idx)
    gy = np.clip(xy[:, 1] / dx, 0.0, max_idx)

    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, resolution - 1)
    y1 = np.clip(y0 + 1, 0, resolution - 1)

    fx = gx - x0
    fy = gy - y0

    v00 = field[x0, y0]
    v10 = field[x1, y0]
    v01 = field[x0, y1]
    v11 = field[x1, y1]

    top = v00 * (1 - fx) + v10 * fx
    bottom = v01 * (1 - fx) + v11 * fx
    return top * (1 - fy) + bottom * fy


class _SpectralGrid:
    """랜덤 위상 + 가우시안 스펙트럼 → 역FFT로 매끄러운 2D 필드 생성.

    각 푸리에 모드를 OU 과정으로 갱신한다: 긴 파장(작은 k)은 느리게, 짧은 파장(큰 k)은
    빠르게 변한다 — 대규모 기상계는 오래 지속되고 잔물결은 빨리 바뀌는 것과 같은 직관.
    """

    def __init__(
        self,
        resolution: int,
        extent_m: float,
        correlation_length_m: float,
        time_correlation_s: float,
        rng: np.random.Generator,
    ) -> None:
        self.resolution = resolution
        self.extent_m = extent_m

        freqs = np.fft.fftfreq(resolution, d=extent_m / resolution)
        kx = 2.0 * np.pi * freqs
        kx_grid, ky_grid = np.meshgrid(kx, kx, indexing="ij")
        k = np.sqrt(kx_grid**2 + ky_grid**2)

        # 가우시안 스펙트럴 필터: correlation_length_m 근방의 공간 상관을 준다.
        self._amplitude = np.exp(-0.5 * (k * correlation_length_m) ** 2)
        self._amplitude[0, 0] = 0.0  # DC(평균) 성분 제거 — 평균은 레짐 파라미터가 담당

        tau = time_correlation_s / (1.0 + k * correlation_length_m)
        self._tau = np.maximum(tau, 1e-6)

        self._rng = rng
        self._coeffs = self._amplitude * self._complex_normal()
        self._cached_values: np.ndarray | None = None
        self._dirty = True

    def _complex_normal(self) -> np.ndarray:
        shape = (self.resolution, self.resolution)
        real = self._rng.standard_normal(shape)
        imag = self._rng.standard_normal(shape)
        return (real + 1j * imag) / np.sqrt(2.0)

    def step(self, dt_s: float) -> None:
        alpha = np.exp(-dt_s / self._tau)
        noise_scale = np.sqrt(np.maximum(1.0 - alpha**2, 0.0))
        noise = self._amplitude * noise_scale * self._complex_normal()
        self._coeffs = self._coeffs * alpha + noise
        self._dirty = True

    def values(self) -> np.ndarray:
        """(res,res) 평균0/표준편차1 정규화 스냅샷. step() 호출 전까지 캐시."""
        if self._dirty or self._cached_values is None:
            field = np.fft.ifft2(self._coeffs).real
            std = field.std()
            if std < 1e-12:
                field = np.zeros_like(field)
            else:
                field = (field - field.mean()) / std
            self._cached_values = field
            self._dirty = False
        return self._cached_values


class ScalarFieldGenerator:
    """파고(Hs) 등 스칼라장. _SpectralGrid 출력을 mean/std로 스케일."""

    def __init__(
        self,
        resolution: int,
        extent_m: float,
        mean: float,
        std: float,
        correlation_length_m: float,
        time_correlation_s: float,
        rng: np.random.Generator,
        min_value: float | None = None,
    ) -> None:
        self._grid = _SpectralGrid(resolution, extent_m, correlation_length_m, time_correlation_s, rng)
        self.extent_m = extent_m
        self.mean = mean
        self.std = std
        self.min_value = min_value

    def step(self, dt_s: float) -> None:
        self._grid.step(dt_s)

    def query(self, xy: np.ndarray) -> np.ndarray:
        samples = _bilinear_sample(self._grid.values(), xy, self.extent_m)
        values = self.mean + self.std * samples
        if self.min_value is not None:
            values = np.maximum(values, self.min_value)
        return values


class VectorFieldGenerator:
    """해류/바람(u,v) 벡터장. 평균 벡터(레짐의 평균 속력/방향) + 스펙트럴 편차."""

    def __init__(
        self,
        resolution: int,
        extent_m: float,
        mean_speed: float,
        mean_dir_rad: float,
        speed_std: float,
        dir_concentration: float,
        correlation_length_m: float,
        time_correlation_s: float,
        rng: np.random.Generator,
    ) -> None:
        self.extent_m = extent_m
        self.mean_speed = mean_speed
        self.mean_dir_rad = mean_dir_rad
        self.speed_std = speed_std
        self.dir_std_rad = 1.0 / np.sqrt(max(dir_concentration, 1e-3))
        self._speed_grid = _SpectralGrid(resolution, extent_m, correlation_length_m, time_correlation_s, rng)
        self._dir_grid = _SpectralGrid(resolution, extent_m, correlation_length_m, time_correlation_s, rng)

    def step(self, dt_s: float) -> None:
        self._speed_grid.step(dt_s)
        self._dir_grid.step(dt_s)

    def query(self, xy: np.ndarray) -> np.ndarray:
        speed_pert = _bilinear_sample(self._speed_grid.values(), xy, self.extent_m) * self.speed_std
        dir_pert = _bilinear_sample(self._dir_grid.values(), xy, self.extent_m) * self.dir_std_rad
        speed = np.clip(self.mean_speed + speed_pert, 0.0, None)
        angle = self.mean_dir_rad + dir_pert
        u = speed * np.cos(angle)
        v = speed * np.sin(angle)
        return np.stack([u, v], axis=-1)


class OceanState:
    """climate가 정한 하이퍼파라미터로 current/wind/wave 3필드를 소유.
    ASVOceanEnv는 이 클래스만 알면 된다 — 기후/해양 2계층 구조의 실제 구현체."""

    def __init__(
        self,
        climate: ClimateRegime,
        resolution: int,
        extent_m: float,
        field_update_interval_s: float,
        rng: np.random.Generator,
        current_correlation_length_m: float = 800.0,
        wind_correlation_length_m: float = 1500.0,
        wave_correlation_length_m: float = 1000.0,
        time_correlation_s: float = 600.0,
    ) -> None:
        self.climate = climate
        self.extent_m = extent_m
        self.field_update_interval_s = max(field_update_interval_s, 1e-6)
        self._time_accum = 0.0

        current_dir = float(rng.uniform(0.0, 2.0 * np.pi))
        wind_dir = float(rng.uniform(0.0, 2.0 * np.pi))

        self._current = VectorFieldGenerator(
            resolution, extent_m, climate.current_speed_mean, current_dir,
            climate.current_speed_std, climate.current_dir_concentration,
            current_correlation_length_m, time_correlation_s, rng,
        )
        self._wind = VectorFieldGenerator(
            resolution, extent_m, climate.wind_speed_mean, wind_dir,
            climate.wind_speed_std, climate.wind_dir_concentration,
            wind_correlation_length_m, time_correlation_s, rng,
        )
        self._wave_height = ScalarFieldGenerator(
            resolution, extent_m, climate.wave_height_mean, climate.wave_height_std,
            wave_correlation_length_m, time_correlation_s, rng, min_value=0.0,
        )
        # 파향은 바람이 파랑을 만든다는 물리적 인과를 반영해 풍향을 기준으로 약한 편차만 둔다.
        self._wave_dir_pert = _SpectralGrid(
            resolution, extent_m, wave_correlation_length_m, time_correlation_s, rng
        )
        self._wave_base_dir = wind_dir

    def advance(self, dt_s: float) -> None:
        """dt를 누적하다가 field_update_interval_s를 넘을 때만 실제 스냅샷을 갱신한다.
        그 사이엔 query_*()가 마지막 스냅샷을 bilinear 보간해 반환한다."""
        self._time_accum += dt_s
        if self._time_accum >= self.field_update_interval_s:
            elapsed = self._time_accum
            self._current.step(elapsed)
            self._wind.step(elapsed)
            self._wave_height.step(elapsed)
            self._wave_dir_pert.step(elapsed)
            self._time_accum = 0.0

    def _prep(self, xy: Any) -> tuple[np.ndarray, bool]:
        xy_arr = np.asarray(xy, dtype=float)
        single = xy_arr.ndim == 1
        return (xy_arr.reshape(1, 2) if single else xy_arr), single

    def query_current(self, xy: Any) -> np.ndarray:
        xy2, single = self._prep(xy)
        out = self._current.query(xy2)
        return out[0] if single else out

    def query_wind(self, xy: Any) -> np.ndarray:
        xy2, single = self._prep(xy)
        out = self._wind.query(xy2)
        return out[0] if single else out

    def query_wave(self, xy: Any):
        """(Hs, wave_dir_rad) 반환. 단일 좌표 입력이면 (float, float), 배치면 (배열, 배열)."""
        xy2, single = self._prep(xy)
        hs = self._wave_height.query(xy2)
        pert = _bilinear_sample(self._wave_dir_pert.values(), xy2, self.extent_m) * 0.3
        wave_dir = self._wave_base_dir + pert
        if single:
            return float(hs[0]), float(wave_dir[0])
        return hs, wave_dir
