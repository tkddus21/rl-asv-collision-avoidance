"""논문지 확장 실험(조우 환경·시간 벌점·기준선·집계) 검증."""
import json
import pathlib

import numpy as np
import pytest

from src import run_journal, summarize_journal
from src.baselines import AvoidancePolicy, StraightPolicy
from src.envs.asv_ocean_env import ASVOceanEnv
from src.eval_matrix import (
    CONDITIONS, EVAL_SEED_BASE, _hide_regime, condition_env_config, run_episodes, trained_regimes,
)
from src.utils import load_config, make_env

CONFIGS = pathlib.Path(__file__).resolve().parent.parent / "configs"
GOLDEN_RETURN = 1.7832218999232858
GOLDEN_OBS_SUM = 14.371366500854492
CALM = {"mode": "fixed", "fixed_regime": "calm"}


def _config(name):
    return load_config(CONFIGS / f"{name}.yaml")


def _encounter_env(n):
    return ASVOceanEnv(climate=CALM, traffic={"encounter_ships": n})


# ---------------------------------------------------------------- 조우 생성

def test_default_env_matches_the_conference_paper_task():
    """새 옵션을 쓰지 않으면 논문 과제의 난수열과 보상이 그대로여야 한다 (sub c89cd3e에서 채취)."""
    env = ASVOceanEnv(climate=CALM)
    obs, _ = env.reset(seed=0)
    total = 0.0
    for _ in range(50):
        obs, r, *_ = env.step(np.array([0.1, 1.0], dtype=np.float32))
        total += r
    assert total == pytest.approx(GOLDEN_RETURN, abs=1e-9)
    assert float(obs.sum()) == pytest.approx(GOLDEN_OBS_SUM, abs=1e-4)


def test_encounter_ships_pass_near_the_own_route_at_the_right_time():
    env = _encounter_env(4)
    closest = []
    for seed in range(20):
        env.reset(seed=seed)
        start = np.array([env._own.x, env._own.y])
        unit = (env._goal - start) / np.hypot(*(env._goal - start))
        t = np.arange(len(env._nominal_distance))
        own = start + unit * env._nominal_distance[:, None]
        own = own[env._nominal_distance <= np.hypot(*(env._goal - start))]
        for p, v in zip(env._traffic.positions()[:env._n_encounters], env._traffic.velocities()):
            assert np.hypot(*(p - start)) >= 200.0
            track = p + v * t[:len(own), None]
            closest.append(np.hypot(*(track - own).T).min())
    assert len(closest) >= 70                 # 80척 중 대부분은 배치에 성공한다
    assert np.quantile(closest, 0.95) < 30.0  # 충돌 판정 거리 안으로 들어온다


def test_encounter_count_is_sampled_from_the_range_and_reproducible():
    env = _encounter_env([1, 3])
    counts = set()
    for seed in range(30):
        a, _ = env.reset(seed=seed)
        counts.add(env._n_encounters)
        b, _ = env.reset(seed=seed)
        np.testing.assert_array_equal(a, b)
    assert {1, 2, 3} <= counts <= {0, 1, 2, 3}


def test_more_encounters_than_ships_is_an_error():
    with pytest.raises(ValueError, match="많습니다"):
        _encounter_env(5).reset(seed=0)


# ---------------------------------------------------------------- 시간 벌점

def test_time_penalty_shifts_every_step_by_the_same_amount():
    base = ASVOceanEnv(climate=CALM)
    timed = ASVOceanEnv(climate=CALM, reward={"time_penalty": 0.03})
    base.reset(seed=3), timed.reset(seed=3)
    for _ in range(10):
        action = np.array([0.0, 0.0], dtype=np.float32)
        r0, info0 = base.step(action)[1::3]
        r1, info1 = timed.step(action)[1::3]
        assert r1 == pytest.approx(r0 - 0.03)
    assert "time" not in info0["reward_breakdown"]
    assert info1["reward_breakdown"]["time"] == -0.03


# ---------------------------------------------------------------- 통계와 기준선

def test_episode_stats_count_env_steps_under_action_repeat():
    cfg = _config("enc_dqn_rep5")["env"] | {"max_episode_time_s": 20}
    env = make_env(cfg)
    env.reset(seed=1)
    done = False
    while not done:
        *_, terminated, truncated, info = env.step(0)  # 0번 행동 = 스로틀 0
        done = terminated or truncated
    assert info["step_count"] == 20
    assert info["episode_stats"]["stop_ratio"] == 1.0


def test_avoidance_needed_in_encounters():
    """조우 조건은 회피 없이는 실패하고, 회피하면 풀 수 있어야 한다."""
    def success(policy_cls):
        env = _encounter_env(2)
        policy = policy_cls(env)
        rows = run_episodes(lambda _o: policy.act(), env, 20)
        assert rows[0]["episode_seed"] == EVAL_SEED_BASE
        return np.mean([r["outcome"] == "success" for r in rows])

    assert success(AvoidancePolicy) - success(StraightPolicy) > 0.4


# ---------------------------------------------------------------- 설정

def test_main_configs_share_env_and_differ_from_paper_only_by_the_documented_changes():
    paper = _config("dqn_ocean_calm_600k")["env"]
    paper["climate"] = {"mode": "random", "weights": {"calm": 0.5, "moderate": 0.5}}
    paper["traffic"] |= {"encounter_ships": [1, 3], "encounter_weather": True,
                         "reaction_turn": "starboard", "boundary": "respawn"}
    paper["ship"] |= {"nomoto_T": 12.0, "nomoto_K": 0.233,
                      "nomoto_ref_speed_mps": 5.83, "turn_drag_coef": 0.11}
    paper["observation"] |= {"cpa_includes_current": True, "yaw_rate_by_max": True}
    paper["reward"]["cpa_penalty_scale"] = 1.0
    paper.pop("discretize")
    for name in run_journal.MAIN:
        env = _config(name)["env"]
        env.pop("discretize", None)
        assert env == paper, name


@pytest.mark.parametrize("algo", ["dqn", "sarsa"])
def test_remedies_change_only_their_own_factor(algo):
    base = _config(f"enc_{algo}")

    timed = _config(f"enc_{algo}_time")
    assert timed["env"]["reward"].pop("time_penalty") > 0
    nostop = _config(f"enc_{algo}_nostop")
    assert 0.0 not in nostop["env"]["discretize"]["throttle_levels"]
    nostop["env"]["discretize"] = base["env"]["discretize"]
    for cfg in (timed, nostop):
        assert (cfg["env"], cfg["policy"], cfg["total_timesteps"]) == (
            base["env"], base["policy"], base["total_timesteps"])

    rep5, rep5g = _config(f"enc_{algo}_rep5"), _config(f"enc_{algo}_rep5g")
    assert rep5["env"].pop("action_repeat") == 5
    assert rep5["env"] == base["env"]
    assert rep5["total_timesteps"] * 5 == base["total_timesteps"]
    assert rep5g["policy"].pop("gamma") == pytest.approx(rep5["policy"].pop("gamma") ** 5, abs=1e-3)
    assert rep5g["policy"] == rep5["policy"]


def test_every_stage_config_exists_with_its_own_model_path():
    names = [c for configs, _, _ in run_journal.STAGES.values() for c in configs]
    paths = {_config(n)["output"]["model_path"] for n in names}
    assert len(paths) == len(names) == 20
    pilot_seeds = set(run_journal.STAGES["pilot"][1])
    assert not pilot_seeds & set(run_journal.STAGES["main"][1])


def test_training_mixes_calm_and_moderate_and_eval_shows_the_trained_weather():
    cfg = _config("enc_a2c_c")["env"]
    env = make_env(cfg)
    names = [env.reset(seed=s)[1]["climate_regime"] for s in range(60)]
    assert set(names) == {"calm", "moderate"} and 15 <= names.count("calm") <= 45
    assert trained_regimes(cfg) == ["calm", "moderate"]
    for condition in ("calm", "moderate"):
        fixed = make_env(condition_env_config(cfg, condition))
        obs, info = fixed.reset(seed=0)
        assert info["climate_regime"] == condition
        assert _hide_regime(obs, fixed, ["calm", "moderate"]) is obs


def test_weather_never_seen_in_training_is_hidden():
    cfg = _config("dqn_ocean_calm_600k")["env"]
    assert trained_regimes(cfg) == ["calm"]
    seen, unseen = (make_env(condition_env_config(cfg, c)) for c in ("calm", "moderate"))
    calm_obs, obs = seen.reset(seed=0)[0], unseen.reset(seed=0)[0]
    hidden = _hide_regime(obs, unseen, ["calm"])
    changed = np.flatnonzero(hidden != obs)
    assert len(changed) == 2 and np.array_equal(hidden[changed], calm_obs[changed])


def test_conditions_keep_wrappers_and_do_not_mutate_the_config():
    cfg = _config("enc_dqn_rep5")["env"]
    before = json.dumps(cfg)
    for name in CONDITIONS:
        out = condition_env_config(cfg, name)
        assert out["action_repeat"] == 5 and "discretize" in out
        make_env(out).reset(seed=0)
    assert json.dumps(cfg) == before


# ---------------------------------------------------------------- 집계

def test_sign_flip_and_holm():
    assert summarize_journal.sign_flip_p(np.ones(5)) == pytest.approx(2 / 32)
    assert summarize_journal.sign_flip_p(np.array([1.0, -1.0, 1.0, -1.0])) == 1.0
    assert summarize_journal.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_compare_pairs_by_seed():
    def rows(d):
        return {s: {"success": v} for s, v in d.items()}

    table = {"base": rows({0: 0.5, 1: 0.6, 2: 0.7}), "new": rows({1: 0.8, 2: 0.9, 3: 0.1})}
    (r,) = summarize_journal.compare(table, "base", ["new"])
    assert r["n"] == 2 and r["diff"] == pytest.approx(0.2)
