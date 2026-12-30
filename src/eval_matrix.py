"""한 정책을 여러 평가 조건에서 굴려 에피소드별 결과를 JSON으로 남긴다.

    python -m src.eval_matrix --config configs/enc_dqn.yaml --seed 0
    python -m src.eval_matrix --baseline avoid

evaluate.py와 달리 (1) 학습과 다른 조건에서 평가할 수 있고, (2) 에피소드별 기록을 남겨 나중에
짝지은 통계를 낼 수 있으며, (3) 실행마다 파일을 따로 써서 병렬 실행 때 잠금이 필요 없다.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from gymnasium import spaces

from src.algos import resolve_algo
from src.baselines import BASELINES
from src.envs.ocean.fields import CLIMATE_REGISTRY
from src.utils import load_config, make_env, resolve_run

# 학습 환경은 reset(seed=학습시드)로 시작한다. 평가 시드가 학습 시드와 겹치면 첫 학습
# 에피소드와 같은 문제를 평가하게 되므로 멀리 떨어진 구간을 쓴다.
EVAL_SEED_BASE = 10_000

# 조건 이름 -> env 블록에 덮어쓸 값. 래퍼(이산화·행동 반복)와 보상은 정책의 설정을 따른다.
_ENC = {"encounter_ships": [1, 3], "encounter_weather": True,
        "reaction_turn": "starboard", "boundary": "respawn"}
# 학술대회 논문의 타선. 관측(cpa_includes_current)은 정책이 학습한 설정을 그대로 쓴다.
_PAPER = {"encounter_ships": None, "encounter_weather": False,
          "reaction_turn": "port", "boundary": "clip"}
CONDITIONS: dict[str, dict[str, Any]] = {
    "encounter": {"traffic": {"n_dynamic_ships": 4, **_ENC}},             # 학습과 같은 분포(평온·보통 반반)
    "calm": {
        "traffic": {"n_dynamic_ships": 4, **_ENC},
        "climate": {"mode": "fixed", "fixed_regime": "calm"},
    },
    "encounter4": {"traffic": {"n_dynamic_ships": 4, **_ENC, "encounter_ships": 4}},
    "ships8": {"traffic": {"n_dynamic_ships": 8, **_ENC}},
    "ships16": {"traffic": {"n_dynamic_ships": 16, **_ENC}},
    "moderate": {
        "traffic": {"n_dynamic_ships": 4, **_ENC},
        "climate": {"mode": "fixed", "fixed_regime": "moderate"},
    },
    "original": {  # 학술대회 논문의 타선과 날씨
        "traffic": {"n_dynamic_ships": 4, **_PAPER},
        "climate": {"mode": "fixed", "fixed_regime": "calm"},
    },
}
BASELINE_CONFIG = "configs/enc_a2c_c.yaml"  # 기준선은 연속 행동 설정의 환경에서 굴린다


def condition_env_config(env_config: dict[str, Any], condition: str) -> dict[str, Any]:
    cfg = copy.deepcopy(env_config)
    for block, values in CONDITIONS[condition].items():
        cfg[block] = {**cfg.get(block, {}), **values}
    return cfg


def trained_regimes(env_config: dict[str, Any]) -> list[str]:
    """이 설정으로 학습할 때 나오는 날씨 (CLIMATE_REGISTRY 순서)."""
    climate = env_config.get("climate", {})
    if climate.get("mode") == "fixed":
        return [climate["fixed_regime"]]
    weights = climate.get("weights") or dict.fromkeys(CLIMATE_REGISTRY, 1.0)
    return [name for name in CLIMATE_REGISTRY if weights.get(name, 0.0) > 0.0]


def _hide_regime(obs, env, trained: list[str]):
    """학습 때 나오지 않은 날씨라면 기후 one-hot을 학습한 날씨의 값으로 바꾼다.

    학습에 없던 날씨 입력은 가중치가 한 번도 갱신되지 않았다. 그대로 두면 기상 변화의 영향에
    초기화 난수의 영향이 섞인다. 학습한 날씨는 정책이 배운 대로 그대로 보여 준다.
    """
    u = env.unwrapped
    if not u._n_climate or u._climate.name in trained:
        return obs
    from src.envs.asv_ocean_env import _LOCAL_OCEAN_DIM, _OWN_BLOCK_DIM

    i = _OWN_BLOCK_DIM + _LOCAL_OCEAN_DIM + 2 * len(u.observation_cfg["forecast_points_m"])
    obs = obs.copy()
    obs[i:i + u._n_climate] = 0.0
    obs[i + list(CLIMATE_REGISTRY).index(trained[-1])] = 1.0
    return obs


def outcome_of(info: dict[str, Any]) -> str:
    if info["reached_goal"]:
        return "success"
    if info["grounded"]:
        return "grounding"
    return "ship_collision" if info["collision"] else "timeout"


def run_episodes(act, env, n_episodes: int) -> list[dict[str, Any]]:
    rows = []
    for k in range(n_episodes):
        seed = EVAL_SEED_BASE + k
        obs, _ = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(act(obs))
            total += float(reward)
            done = terminated or truncated
        rows.append({"episode_seed": seed, "climate": info["climate_regime"], "outcome": outcome_of(info), "return": total,
                     "steps": info["step_count"], **info["episode_stats"]})
    return rows


def evaluate_condition(model, baseline: str | None, env_config: dict, condition: str,
                       n_episodes: int) -> list[dict[str, Any]]:
    env = make_env(condition_env_config(env_config, condition))
    if baseline is not None:
        policy = BASELINES[baseline](env)
        return run_episodes(lambda _obs: policy.act(), env, n_episodes)

    discrete = isinstance(env.action_space, spaces.Discrete)
    trained = trained_regimes(env_config)

    def act(obs):
        action, _ = model.predict(_hide_regime(obs, env, trained), deterministic=True)
        return int(action) if discrete else action

    return run_episodes(act, env, n_episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description="여러 조건에서 정책을 평가")
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--config", help="평가할 학습 설정 (모델 경로를 여기서 찾는다)")
    who.add_argument("--baseline", choices=sorted(BASELINES))
    parser.add_argument("--seed", type=int, default=0, help="학습 시드")
    parser.add_argument("--model-path", help="설정의 경로 대신 쓸 모델 (.zip)")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--out-dir", default="results/journal/eval")
    args = parser.parse_args()

    config = load_config(args.config or BASELINE_CONFIG)
    if args.baseline:
        name, model = args.baseline, None
    else:
        _, _, model_path, _ = resolve_run(config, args.config, args.seed)
        name = Path(args.config).stem
        model = resolve_algo(config["algo"]).load(args.model_path or str(model_path), device="cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for condition in args.conditions:
        out = out_dir / f"{name}__s{args.seed}__{condition}.json"
        if out.exists() and json.loads(out.read_text())["n_episodes"] >= args.n_episodes:
            print(f"건너뜀 (이미 있음): {out}")
            continue
        rows = evaluate_condition(model, args.baseline, config["env"], condition, args.n_episodes)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"name": name, "seed": args.seed, "condition": condition,
                                   "n_episodes": args.n_episodes, "episodes": rows}))
        tmp.replace(out)  # 중간에 끊겨도 반쪽 파일이 남지 않는다
        rate = sum(r["outcome"] == "success" for r in rows) / len(rows)
        print(f"[{name} s{args.seed}] {condition}: 성공률 {rate:.3f}")


if __name__ == "__main__":
    main()
