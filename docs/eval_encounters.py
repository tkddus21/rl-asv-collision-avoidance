"""조우 상황별 평가: 학습된 정책 vs 직진 기준선 (같은 에피소드 시드).

저장소 루트에서:
    python docs/eval_encounters.py --config configs/dqn_ocean_calm_encounter_600k.yaml --seed 0
    python docs/eval_encounters.py ... --at-step 300000 --n-episodes 100

상황마다 --n-episodes판(시드 0..n-1)을 정책과 직진(방향타 0, 전속)으로 각각 굴린다.
조우 배는 설정 그대로(본 설정이면 피하지 않음). 만나기 전에 다른 배·위험물 때문에 끝난 판은
'유효 판'에서 뺀다(make_encounter_figures.py와 같은 기준).

지표
  성공   목적지 도착
  충돌   타선박 충돌(좌초는 따로)
  최근접 조우 배와의 최근접 거리 중앙값
  우현   최근접 시각에 항로의 우현(+)쪽에 있던 판 비율 = 우현으로 피한 비율
  시간초과 목적지·충돌 없이 시간 초과로 끝난 판 비율
  스로틀0 스로틀 0을 고른 스텝 비율(논문의 정지 비율). 전체와 충돌 위험 구간(위험 판정이 있는 스텝)
  복귀   최근접 150초 뒤 항로에서 100 m 이내인 판 비율
"""
from __future__ import annotations

import argparse
import copy
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.algos import resolve_algo
from src.envs.ocean import encounter as enc
from src.envs.ocean.rewards import closest_point_of_approach
from src.utils import checkpoint_path, load_config, make_env, resolve_run

LABEL = {enc.HEAD_ON: "마주침", enc.CROSSING_STARBOARD: "오른쪽 횡단",
         enc.CROSSING_PORT: "왼쪽 횡단", enc.OVERTAKING: "추월"}


def run_kind(job):
    config_path, model_path, kind, n_episodes, policy, start = job
    config = load_config(config_path)
    cfg = copy.deepcopy(config["env"])
    cfg["traffic"]["encounter"]["types"] = [kind]
    if policy == "straight":
        cfg.pop("discretize", None)       # 연속 행동으로 직접 직진
        cfg.pop("action_repeat", None)
    env = make_env(cfg)
    base = env.unwrapped
    last = {"thr": 1.0}
    orig_step = base.step

    def spy(a):          # 래퍼를 거쳐 실제로 들어간 스로틀 명령을 기록한다
        last["thr"] = float(np.clip(a[1], 0.0, 1.0))
        return orig_step(a)
    base.step = spy
    model = None
    if policy == "model":
        model = resolve_algo(config["algo"].lower()).load(model_path, device="cpu")
    rows = []
    for seed in range(start, start + n_episodes):
        obs, info = env.reset(seed=seed)
        if info.get("encounter") is None:
            rows.append(dict(valid=False, reason="no_ship"))
            continue
        ship = base._traffic.ships[-1]
        best, best_k, xte_at_best, done, k = np.inf, 0, 0.0, False, 0
        thr0, thr0_risk, n_risk, xtes, speeds, prev = 0, 0, 0, [], [], np.array([base._own.x, base._own.y])
        while not done:
            action = np.array([0.0, 1.0], np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            if model is not None and not np.ndim(action):
                action = int(action)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            stopped = last["thr"] <= 1e-6
            thr0 += stopped
            if info.get("collision_risk_roles"):
                n_risk += 1
                thr0_risk += stopped
            pos = np.array([base._own.x, base._own.y])
            d = float(np.hypot(ship.x - pos[0], ship.y - pos[1]))
            xte = base._cross_track_error()
            xtes.append(xte)
            speeds.append(np.hypot(*(pos - prev)) / base.dt_s)
            prev = pos
            if d < best:
                best, best_k, xte_at_best = d, k, xte
                vel = base._own_ground_velocity(base._ocean.query_current(info["agent_pos"]))
                _, tcpa = closest_point_of_approach(info["agent_pos"], vel, np.array([ship.x, ship.y]),
                                                    base._traffic.velocities()[-1])
            k += 1
        hit_ship = bool(info.get("collision")) and not info.get("grounded")
        if not hit_ship and tcpa > 0 and not info.get("reached_goal"):
            rows.append(dict(valid=False, reason="interrupted"))   # 만나기 전에 다른 이유로 끝남
            continue
        after = int(round(150.0 / base.dt_s)) + best_k
        rows.append(dict(
            valid=True, success=bool(info.get("reached_goal")), collision=hit_ship,
            grounded=bool(info.get("grounded")),
            timeout=not (info.get("reached_goal") or info.get("collision")),
            min_dist=best, starboard=xte_at_best > 0,
            returned=(abs(xtes[after]) < 100.0) if after < len(xtes) else None,
            mean_speed=float(np.mean(speeds)), thr0=thr0, steps=k, thr0_risk=thr0_risk, n_risk=n_risk))
    return kind, policy, rows


def summarize(rows):
    v = [r for r in rows if r["valid"]]
    n = len(v)
    ret = [r["returned"] for r in v if r["returned"] is not None]
    return dict(n=n, skipped=len(rows) - n,
                success=np.mean([r["success"] for r in v]), collision=np.mean([r["collision"] for r in v]),
                grounded=np.mean([r["grounded"] for r in v]),
                thr0=sum(r["thr0"] for r in v) / max(1, sum(r["steps"] for r in v)),
                thr0_risk=sum(r["thr0_risk"] for r in v) / max(1, sum(r["n_risk"] for r in v)), dist=np.median([r["min_dist"] for r in v]),
                starboard=np.mean([r["starboard"] for r in v]), stop=np.mean([r["timeout"] for r in v]),
                back=(np.mean(ret) if ret else float("nan")), speed=np.mean([r["mean_speed"] for r in v]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--at-step", type=int, default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--n-episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=0,
                   help="평가 판 시드 시작값. 보상 조정용 평가는 최종 평가(0~49)와 안 겹치게 1000 등을 준다")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    config = load_config(a.config)
    _, run_name, model_path, _ = resolve_run(config, a.config, a.seed)
    if a.at_step:
        model_path = checkpoint_path(model_path, a.at_step)
    model_path = a.model_path or str(model_path)
    jobs = [(a.config, model_path, k, a.n_episodes, pol, a.seed_start) for pol in ("model", "straight") for k in enc.ENCOUNTER_TYPES]
    with ProcessPoolExecutor(a.workers) as pool:
        results = {(k, pol): summarize(r) for k, pol, r in pool.map(run_kind, jobs)}
    print(f"모델: {model_path}   (상황당 {a.n_episodes}판)\n")
    print("| 상황 | 정책 | 유효 판 | 성공 | 충돌 | 좌초 | 최근접 중앙값 | 우현 회피 | 시간초과 | 스로틀0 전체 | 스로틀0 위험구간 | 150초 뒤 항로 복귀 | 평균 속도 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in enc.ENCOUNTER_TYPES:
        for pol, name in (("model", "학습 모델"), ("straight", "직진")):
            s = results[(k, pol)]
            print(f"| {LABEL[k]} | {name} | {s['n']} | {s['success']:.0%} | {s['collision']:.0%} | {s['grounded']:.0%} | "
                  f"{s['dist']:.0f} m | {s['starboard']:.0%} | {s['stop']:.0%} | {s['thr0']:.1%} | {s['thr0_risk']:.1%} | {s['back']:.0%} | {s['speed']:.1f} m/s |")


if __name__ == "__main__":
    main()
