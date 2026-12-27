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
  우현/좌현 변침  충돌 위험 구간 중 시작 침로 대비 15° 이상 돈 방향(더 크게 돈 쪽). 둘 다 아니면 변침 없음,
         그중 위험 구간 평균 스로틀이 0.5 미만이면 '감속'. 위험 판정이 한 번도 없으면 '위험 없음'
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
from src.envs.ocean.ship_dynamics import wrap_angle

FIRST_TURN_DEG = 10.0   # 위험 판정 뒤 첫 '뚜렷한' 변침 기준
NEAR_M = 800.0    # 조우 배가 이 거리 안이면 조우 구간으로 본다
TURN_DEG = 15.0   # 조우 구간(위험 판정 중이거나 조우 배가 800 m 안)의 항로 방위 대비 이만큼 이상 돌아야 '변침'으로 센다
from src.utils import checkpoint_path, load_config, make_env, resolve_run

LABEL = {enc.HEAD_ON: "마주침", enc.CROSSING_STARBOARD: "오른쪽 횡단",
         enc.CROSSING_PORT: "왼쪽 횡단", enc.OVERTAKING: "추월"}


def _turn_class(had_risk, hi, lo):
    """위험 구간의 변침. heading 증가가 좌현이다(handoff.md). 크기가 더 큰 쪽으로 분류한다."""
    if not had_risk:
        return "norisk"
    lim = np.deg2rad(TURN_DEG)
    if max(hi, -lo) < lim:
        return "none"
    return "port" if hi >= -lo else "starboard"


def run_kind(job):
    config_path, model_path, kind, n_episodes, policy, start, env_config_path = job
    config = load_config(config_path)
    cfg = copy.deepcopy(load_config(env_config_path or config_path)["env"])   # 평가 환경(기본: 모델 자신의 설정)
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
        route_bearing = float(np.arctan2(*(base._goal - base._start)[::-1]))
        best, best_k, xte_at_best, done, k = np.inf, 0, 0.0, False, 0
        side_port, astern, risk_h0, first_turn, risk_port, risk_steps = None, None, None, None, 0, 0
        lock_on, lock_exc = 0, 0
        wins, n_win, dev_hi, dev_lo, thr_risk_sum, thr0, thr0_risk, n_risk, xtes, speeds, prev = {k: [0, 0.0, 0.0, 0.0] for k in ('enc', 'oth')}, 0, 0.0, 0.0, 0.0, 0, 0, 0, [], [], np.array([base._own.x, base._own.y])
        while not done:
            action = np.array([0.0, 1.0], np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            if model is not None and not np.ndim(action):
                action = int(action)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            stopped = last["thr"] <= 1e-6
            thr0 += stopped
            lock_on += info.get('lock_state', 0) > 0
            lock_exc += info.get('lock_state', 0) == 2
            if info.get("collision_risk_roles"):
                n_risk += 1
                thr0_risk += stopped
            pos = np.array([base._own.x, base._own.y])
            d = float(np.hypot(ship.x - pos[0], ship.y - pos[1]))
            xte = base._cross_track_error()
            xtes.append(xte)
            speeds.append(np.hypot(*(pos - prev)) / base.dt_s)
            prev = pos
            others = base._traffic.positions()[:-1]
            d_oth = float(np.min(np.hypot(*(others - pos).T))) if len(others) else np.inf
            dh_all = float(wrap_angle(base._own.heading_rad - route_bearing))
            # 조우 배만: 조우 배가 800 m 안이고 다른 배는 500 m 밖. 다른 배만: 반대
            for key, inside in (("enc", d < NEAR_M and d_oth >= 500.0), ("oth", d_oth < NEAR_M and d >= NEAR_M)):
                if inside:
                    w = wins[key]
                    w[0] += 1
                    w[1] = max(w[1], dh_all)
                    w[2] = min(w[2], dh_all)
                    w[3] += last["thr"] <= 1e-6
            if info.get("collision_risk_roles") or d < NEAR_M:
                # 조우 구간: 위험 판정이 있거나 조우 배가 NEAR_M 안. 항로 방위 대비 침로 이탈
                n_win += 1
                thr_risk_sum += last["thr"]
                dh = float(wrap_angle(base._own.heading_rad - route_bearing))
                dev_hi, dev_lo = max(dev_hi, dh), min(dev_lo, dh)
            if info.get("collision_risk_roles"):
                risk_steps += 1
                risk_port += base._own.r_rad_s > 0.0
                if risk_h0 is None:
                    risk_h0 = base._own.heading_rad
                if first_turn is None:
                    dev = float(wrap_angle(base._own.heading_rad - risk_h0))
                    if abs(dev) >= np.deg2rad(FIRST_TURN_DEG):
                        first_turn = "port" if dev > 0 else "starboard"
            if d < best:
                # COLREGs가 요구하는 결과: 최근접 때 상대가 내 좌현 쪽인가, 상대의 뒤쪽을 지났는가
                rel = float(wrap_angle(np.arctan2(ship.y - pos[1], ship.x - pos[0]) - base._own.heading_rad))
                side_port = rel > 0.0
                astern = bool(np.dot(pos - np.array([ship.x, ship.y]),
                                     [np.cos(ship.heading_rad), np.sin(ship.heading_rad)]) < 0.0)
                best, best_k, xte_at_best = d, k, xte
                vel = base._own_ground_velocity(base._ocean.query_current(info["agent_pos"]))
                _, tcpa = closest_point_of_approach(info["agent_pos"], vel, np.array([ship.x, ship.y]),
                                                    base._traffic.velocities()[-1])
            k += 1
        hit_ship = bool(info.get("collision")) and not info.get("grounded")
        if not hit_ship and tcpa > 0 and not info.get("reached_goal"):
            rows.append(dict(valid=False, reason="interrupted", risk_steps=risk_steps, risk_port=risk_port,
                             first_turn=first_turn or ("none" if risk_h0 is not None else "norisk")))   # 만나기 전에 다른 이유로 끝남
            continue
        after = int(round(150.0 / base.dt_s)) + best_k
        rows.append(dict(
            valid=True, side_port=side_port, astern=astern, risk_steps=risk_steps, risk_port=risk_port,
            first_turn=first_turn or ("none" if risk_h0 is not None else "norisk"),
            success=bool(info.get("reached_goal")), collision=hit_ship,
            grounded=bool(info.get("grounded")),
            timeout=not (info.get("reached_goal") or info.get("collision")),
            min_dist=best, starboard=xte_at_best > 0,
            returned=(abs(xtes[after]) < 100.0) if after < len(xtes) else None,
            mean_speed=float(np.mean(speeds)), thr0=thr0, steps=k, thr_risk=(thr_risk_sum / n_win if n_win else None),
            turn=_turn_class(n_win > 0, dev_hi, dev_lo),
            turn_enc=_turn_class(wins["enc"][0] > 0, wins["enc"][1], wins["enc"][2]),
            turn_oth=_turn_class(wins["oth"][0] > 0, wins["oth"][1], wins["oth"][2]),
            thr0_enc=(wins["enc"][3], wins["enc"][0]), thr0_risk=thr0_risk, n_risk=n_risk,
            lock_on=lock_on, lock_exc=lock_exc))
    return kind, policy, rows


def compliance(rows):
    """COLREGs 준수 지표. 조우 배가 만들어진 모든 판(유효 + 판정 불가)이 분모다.
    판정 불가 = 만나기 전에 다른 배·위험물 때문에 끝난 판. 충돌한 판은 준수가 아니다."""
    allr = [r for r in rows if r["valid"] or r.get("reason") == "interrupted"]
    n = max(1, len(allr))
    v = [r for r in allr if r["valid"]]
    out = dict(n_all=len(allr), unjudged=(len(allr) - len(v)) / n,
               port_side=sum(r["side_port"] and not r["collision"] for r in v) / n,
               astern=sum(r["astern"] and not r["collision"] for r in v) / n,
               ft_starboard=sum(r["first_turn"] == "starboard" for r in allr) / n,
               ft_port=sum(r["first_turn"] == "port" for r in allr) / n,
               ft_none=sum(r["first_turn"] == "none" for r in allr) / n,
               ft_norisk=sum(r["first_turn"] == "norisk" for r in allr) / n,
               risk_port_share=sum(r["risk_port"] for r in allr) / max(1, sum(r["risk_steps"] for r in allr)))
    return out


def summarize(rows):
    comp = compliance(rows)
    v = [r for r in rows if r["valid"]]
    n = len(v)
    ret = [r["returned"] for r in v if r["returned"] is not None]
    return dict(**{f"c_{k}": x for k, x in comp.items()}, n=n, skipped=len(rows) - n,
                success=np.mean([r["success"] for r in v]), collision=np.mean([r["collision"] for r in v]),
                grounded=np.mean([r["grounded"] for r in v]),
                thr0=sum(r["thr0"] for r in v) / max(1, sum(r["steps"] for r in v)),
                thr0_risk=sum(r["thr0_risk"] for r in v) / max(1, sum(r["n_risk"] for r in v)), dist=np.median([r["min_dist"] for r in v]),
                starboard=np.mean([r["turn"] == "starboard" for r in v]),
                port=np.mean([r["turn"] == "port" for r in v]),
                none=np.mean([r["turn"] == "none" for r in v]),
                **{f"{key}_{c}": np.mean([r[f"turn_{key}"] == c for r in v]) for key in ("enc", "oth")
                   for c in ("starboard", "port", "none", "norisk")},
                lock_on_share=sum(r["lock_on"] for r in v) / max(1, sum(r["steps"] for r in v)),
                lock_exc_share=sum(r["lock_exc"] for r in v) / max(1, sum(r["lock_on"] for r in v)),
                thr0_enc=sum(r["thr0_enc"][0] for r in v) / max(1, sum(r["thr0_enc"][1] for r in v)),
                norisk=np.mean([r["turn"] == "norisk" for r in v]),
                none_slow=np.mean([r["turn"] == "none" and r["thr_risk"] < 0.5 for r in v]), stop=np.mean([r["timeout"] for r in v]),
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
    p.add_argument("--env-config", default=None,
                   help="평가 환경을 이 설정의 env로 쓴다(조우 배가 없는 설정으로 학습한 모델을 조우 환경에서 평가할 때)")
    p.add_argument("--json", default=None, help="요약을 JSON으로도 저장")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    config = load_config(a.config)
    _, run_name, model_path, _ = resolve_run(config, a.config, a.seed)
    if a.at_step:
        model_path = checkpoint_path(model_path, a.at_step)
    model_path = a.model_path or str(model_path)
    jobs = [(a.config, model_path, k, a.n_episodes, pol, a.seed_start, a.env_config) for pol in ("model", "straight") for k in enc.ENCOUNTER_TYPES]
    with ProcessPoolExecutor(a.workers) as pool:
        results = {(k, pol): summarize(r) for k, pol, r in pool.map(run_kind, jobs)}
    print(f"모델: {model_path}   (상황당 {a.n_episodes}판)\n")
    print("| 상황 | 정책 | 유효 판 | 성공 | 충돌 | 좌초 | 최근접 중앙값 | 우현 변침 | 좌현 변침 | 변침 없음(그중 감속) | 위험 없음 | 시간초과 | 스로틀0 전체 | 스로틀0 위험구간 | 150초 뒤 항로 복귀 | 평균 속도 |")
    print("|" + "---|" * 16)
    for k in enc.ENCOUNTER_TYPES:
        for pol, name in (("model", "학습 모델"), ("straight", "직진")):
            s = results[(k, pol)]
            print(f"| {LABEL[k]} | {name} | {s['n']} | {s['success']:.0%} | {s['collision']:.0%} | {s['grounded']:.0%} | "
                  f"{s['dist']:.0f} m | {s['starboard']:.0%} | {s['port']:.0%} | {s['none']:.0%} ({s['none_slow']:.0%}) | {s['norisk']:.0%} | {s['stop']:.0%} | {s['thr0']:.1%} | {s['thr0_risk']:.1%} | {s['back']:.0%} | {s['speed']:.1f} m/s |")
    print_split(results)
    print_compliance(results)
    if a.json:
        import json
        out = {f"{k}|{pol}": {m: float(v) for m, v in sm.items()} for (k, pol), sm in results.items()}
        pathlib.Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def print_compliance(results):
    print("\nCOLREGs 준수 (분모 = 조우 배가 만들어진 모든 판, 판정 불가는 따로)")
    print("| 상황 | 정책 | 판 수 | 판정 불가 | 좌현쪽 통과(마주침 요구) | 상대 뒤쪽 통과(오른쪽 횡단 요구) | 첫 변침 우현 | 첫 변침 좌현 | 변침 없음 | 위험 판정 없음 | 위험 구간 좌현 스텝 비율 |")
    print("|" + "---|" * 11)
    for k in enc.ENCOUNTER_TYPES:
        for pol, name in (("model", "학습 모델"), ("straight", "직진")):
            s = results[(k, pol)]
            print(f"| {LABEL[k]} | {name} | {s['c_n_all']:.0f} | {s['c_unjudged']:.0%} | {s['c_port_side']:.0%} | {s['c_astern']:.0%} | "
                  f"{s['c_ft_starboard']:.0%} | {s['c_ft_port']:.0%} | {s['c_ft_none']:.0%} | {s['c_ft_norisk']:.0%} | {s['c_risk_port_share']:.0%} |")


    if any(results[(k, "model")]["lock_on_share"] > 0 for k in enc.ENCOUNTER_TYPES):
        print("\n좌현 타 제한: 제한 대상 스텝 비율 / 그중 우현 앞 장애물 예외로 풀린 비율 (학습 모델)")
        for k in enc.ENCOUNTER_TYPES:
            s = results[(k, "model")]
            print(f"- {LABEL[k]}: {s['lock_on_share']:.1%} / {s['lock_exc_share']:.1%}")


def print_split(results):
    print("\n조우 배만 / 다른 배만 보았을 때의 변침 (같은 판)")
    print("조우 배만 = 조우 배가 800 m 안, 다른 배는 500 m 밖인 구간. 다른 배만 = 다른 배가 800 m 안, 조우 배는 밖인 구간.")
    print("| 상황 | 정책 | [조우 배만] 우현 | 좌현 | 변침없음 | 구간없음 | 스로틀0 | [다른 배만] 우현 | 좌현 | 변침없음 | 구간없음 |")
    print("|" + "---|" * 11)
    for k in enc.ENCOUNTER_TYPES:
        for pol, name in (("model", "학습 모델"), ("straight", "직진")):
            s = results[(k, pol)]
            print(f"| {LABEL[k]} | {name} | {s['enc_starboard']:.0%} | {s['enc_port']:.0%} | {s['enc_none']:.0%} | {s['enc_norisk']:.0%} | "
                  f"{s['thr0_enc']:.1%} | {s['oth_starboard']:.0%} | {s['oth_port']:.0%} | {s['oth_none']:.0%} | {s['oth_norisk']:.0%} |")


if __name__ == "__main__":
    main()

