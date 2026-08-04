"""ocean/fields.py 단위테스트 — Gym 불필요, numpy만으로 검증."""
import numpy as np

from src.envs.ocean.fields import (
    CLIMATE_REGISTRY,
    OceanState,
    ScalarFieldGenerator,
    VectorFieldGenerator,
    sample_climate_regime,
)


def test_climate_registry_has_three_regimes():
    assert set(CLIMATE_REGISTRY) == {"calm", "moderate", "storm"}


def test_climate_registry_storm_harsher_than_calm():
    calm = CLIMATE_REGISTRY["calm"]
    storm = CLIMATE_REGISTRY["storm"]
    assert storm.wave_height_mean > calm.wave_height_mean
    assert storm.wind_speed_mean > calm.wind_speed_mean
    assert storm.current_speed_mean > calm.current_speed_mean


def test_sample_climate_regime_deterministic_given_seed():
    r1 = sample_climate_regime(np.random.default_rng(0))
    r2 = sample_climate_regime(np.random.default_rng(0))
    assert r1.name == r2.name


def test_scalar_field_determinism_given_seed():
    gen1 = ScalarFieldGenerator(16, 1000.0, mean=1.0, std=0.5,
                                 correlation_length_m=200.0, time_correlation_s=60.0,
                                 rng=np.random.default_rng(42))
    gen2 = ScalarFieldGenerator(16, 1000.0, mean=1.0, std=0.5,
                                 correlation_length_m=200.0, time_correlation_s=60.0,
                                 rng=np.random.default_rng(42))
    xy = np.array([[100.0, 200.0], [500.0, 500.0]])
    np.testing.assert_allclose(gen1.query(xy), gen2.query(xy))


def test_scalar_field_smooth_temporal_change():
    gen = ScalarFieldGenerator(16, 1000.0, mean=1.0, std=0.5,
                                correlation_length_m=200.0, time_correlation_s=600.0,
                                rng=np.random.default_rng(1))
    xy = np.array([[500.0, 500.0]])
    before = gen.query(xy)[0]
    gen.step(5.0)  # 시간상수(600s)에 비해 짧은 경과 -> 급변하지 않아야 함
    after = gen.query(xy)[0]
    assert abs(after - before) < 1.0


def test_scalar_field_out_of_bounds_query_is_clipped_and_finite():
    gen = ScalarFieldGenerator(16, 1000.0, mean=1.0, std=0.5,
                                correlation_length_m=200.0, time_correlation_s=60.0,
                                rng=np.random.default_rng(0), min_value=0.0)
    xy = np.array([[-500.0, -500.0], [5000.0, 5000.0]])
    values = gen.query(xy)
    assert np.all(np.isfinite(values))
    assert np.all(values >= 0.0)


def test_scalar_field_min_value_clamp():
    gen = ScalarFieldGenerator(16, 1000.0, mean=0.1, std=5.0,
                                correlation_length_m=200.0, time_correlation_s=60.0,
                                rng=np.random.default_rng(3), min_value=0.0)
    xy = np.random.default_rng(3).uniform(0, 1000, size=(50, 2))
    values = gen.query(xy)
    assert np.all(values >= 0.0)


def test_vector_field_shape_and_nonnegative_speed():
    gen = VectorFieldGenerator(16, 1000.0, mean_speed=1.0, mean_dir_rad=0.0,
                                speed_std=0.3, dir_concentration=2.0,
                                correlation_length_m=200.0, time_correlation_s=60.0,
                                rng=np.random.default_rng(5))
    xy = np.array([[100.0, 100.0], [900.0, 900.0], [500.0, 100.0]])
    out = gen.query(xy)
    assert out.shape == (3, 2)
    speeds = np.hypot(out[:, 0], out[:, 1])
    assert np.all(speeds >= 0.0)
    assert np.all(np.isfinite(out))


def test_ocean_state_single_point_query_returns_scalars():
    climate = CLIMATE_REGISTRY["moderate"]
    ocean = OceanState(climate, resolution=16, extent_m=1000.0,
                        field_update_interval_s=30.0, rng=np.random.default_rng(7))
    single = np.array([500.0, 500.0])

    current = ocean.query_current(single)
    wind = ocean.query_wind(single)
    hs, wave_dir = ocean.query_wave(single)

    assert current.shape == (2,)
    assert wind.shape == (2,)
    assert isinstance(hs, float)
    assert isinstance(wave_dir, float)
    assert hs >= 0.0


def test_ocean_state_batch_query_matches_single_point():
    climate = CLIMATE_REGISTRY["calm"]
    ocean = OceanState(climate, resolution=16, extent_m=1000.0,
                        field_update_interval_s=30.0, rng=np.random.default_rng(8))
    pt = np.array([300.0, 700.0])
    single_current = ocean.query_current(pt)
    batch_current = ocean.query_current(pt.reshape(1, 2))
    np.testing.assert_allclose(single_current, batch_current[0])


def test_ocean_state_advance_before_interval_keeps_snapshot():
    climate = CLIMATE_REGISTRY["calm"]
    ocean = OceanState(climate, resolution=16, extent_m=1000.0,
                        field_update_interval_s=60.0, rng=np.random.default_rng(9))
    pt = np.array([500.0, 500.0])
    before = ocean.query_current(pt)
    ocean.advance(5.0)  # interval(60s)보다 짧음 -> 스냅샷 불변
    after = ocean.query_current(pt)
    np.testing.assert_allclose(before, after)


def test_ocean_state_advance_after_interval_updates_and_stays_finite():
    climate = CLIMATE_REGISTRY["storm"]
    ocean = OceanState(climate, resolution=16, extent_m=1000.0,
                        field_update_interval_s=10.0, rng=np.random.default_rng(11))
    pt = np.array([500.0, 500.0])
    for _ in range(20):
        ocean.advance(5.0)
    current = ocean.query_current(pt)
    wind = ocean.query_wind(pt)
    hs, wave_dir = ocean.query_wave(pt)
    assert np.all(np.isfinite(current))
    assert np.all(np.isfinite(wind))
    assert np.isfinite(hs) and np.isfinite(wave_dir)
    assert hs >= 0.0
