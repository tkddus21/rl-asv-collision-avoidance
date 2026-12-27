"""조우 시나리오 확인: 직진 시험 표와 상황별 궤적 그림.

저장소 루트에서 실행:
    .\.venv\Scripts\python.exe docs/make_encounter_figures.py

출력: 콘솔에 표(마크다운), docs/images/figE1~E4_*.png
--figures-only를 주면 표는 건너뛰고 그림만 다시 만든다.
환경은 configs/dqn_ocean_calm_encounter_600k.yaml을 그대로 쓴다(무작위 배 4척 포함).
"""
from __future__ import annotations

import copy
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.envs.asv_ocean_env import ASVOceanEnv
from src.envs.ocean import colregs as cr
from src.envs.ocean import encounter as enc
from src.envs.ocean.rewards import closest_point_of_approach
from src.envs.ocean.ship_dynamics import wrap_angle
from src.utils import load_config

CONFIG = ROOT / "configs" / "dqn_ocean_calm_encounter_600k.yaml"
OUT = pathlib.Path(__file__).parent / "images"
N_EPISODES = 50
N_WORKERS = 4
LABEL = {enc.HEAD_ON: "마주침", enc.CROSSING_STARBOARD: "오른쪽 횡단",
         enc.CROSSING_PORT: "왼쪽 횡단", enc.OVERTAKING: "추월"}
EXPECTED_ROLE = {enc.HEAD_ON: cr.HEAD_ON, enc.CROSSING_STARBOARD: cr.CROSSING_GIVE_WAY,
                 enc.CROSSING_PORT: cr.CROSSING_STAND_ON, enc.OVERTAKING: cr.OVERTAKING}


def make(kind: str, avoid: bool) -> ASVOceanEnv:
    cfg = copy.deepcopy(load_config(CONFIG)["env"])
    cfg.pop("type"), cfg.pop("discretize")
    cfg["traffic"]["encounter"].update(types=[kind], avoid=avoid)
    return ASVOceanEnv(**cfg)


def straight_trial(job: tuple[str, bool]) -> dict:
    """전속 직진만 했을 때 조우 배와 얼마나 가까워지는지 N_EPISODES판 측정."""
    kind, avoid = job
    env = make(kind, avoid)
    dists, time_errors, roles = [], [], []
    collisions = interrupted = no_ship = 0
    for seed in range(N_EPISODES):
        _, info = env.reset(seed=seed)
        if info["encounter"] is None:
            no_ship += 1
            continue
        meet_time, ship, ship_id = info["encounter"]["meet_time_s"], env._traffic.ships[-1], 4
        best, best_t, role, done = np.inf, 0.0, None, False
        while not done:
            _, _, terminated, truncated, info = env.step(np.array([0.0, 1.0], np.float32))
            role = role or info["collision_risk_roles"].get(ship_id)
            d = float(np.hypot(ship.x - env._own.x, ship.y - env._own.y))
            own_vel = env._own_ground_velocity(env._ocean.query_current(info["agent_pos"]))
            _, tcpa = closest_point_of_approach(info["agent_pos"], own_vel, np.array([ship.x, ship.y]),
                                                env._traffic.velocities()[-1])
            if d < best:
                # 충돌로 먼저 끝나면 최근접까지 남은 시간을 더해 도착 시각과 비교한다
                best, best_t = d, info["sim_time_s"] + tcpa
            done = terminated or truncated
        hit = best < env.ship_params.length_m
        if not hit and tcpa > 0.0:
            interrupted += 1      # 만나기 전에 다른 배·위험물 때문에 끝난 판
            continue
        collisions += hit
        dists.append(best)
        time_errors.append(best_t - meet_time)
        roles.append(role == EXPECTED_ROLE[kind])
    return dict(kind=kind, avoid=avoid, n=len(dists), interrupted=interrupted, no_ship=no_ship,
                median=np.median(dists), p90=np.percentile(dists, 90), close=np.mean(np.array(dists) < 100),
                collisions=collisions, time_error=np.median(np.abs(time_errors)), role=np.mean(roles))


def print_table(rows: list[dict]) -> None:
    print("| 조우 배 회피 | 상황 | 유효 판 | 중단된 판 | 최근접 중앙값 | 최근접 90% | 100 m 이내 | 충돌 |"
          " 시각 오차 중앙값 | 판정 일치 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {'켬' if r['avoid'] else '끔'} | {LABEL[r['kind']]} | {r['n']} | {r['interrupted']} | "
              f"{r['median']:.0f} m | {r['p90']:.0f} m | {r['close']:.0%} | {r['collisions']} | "
              f"{r['time_error']:.1f}초 | {r['role']:.0%} |")
        if r["no_ship"]:
            print(f"(조우 배를 놓지 못한 판: {r['no_ship']})")


# ---------------------------------------------------------------- 궤적 그림

def rule_based_action(env: ASVOceanEnv, info: dict) -> np.ndarray:
    """그림용 단순 규칙: 피할 의무가 있거나 추월 중이면 우현 40도, 아니면 항로로 복귀."""
    route = env._goal - env._start
    must_turn = {cr.HEAD_ON, cr.CROSSING_GIVE_WAY, cr.OVERTAKING}
    if must_turn & set(info.get("collision_risk_roles", {}).values()):
        target = np.arctan2(route[1], route[0]) - np.deg2rad(40)
    else:
        to_goal = env._goal - info["agent_pos"]
        # 항로 우현 쪽(+)에 있으면 좌현으로 틀어 되돌아온다
        back = np.clip(env._cross_track_error() / 150.0, -0.6, 0.6)
        near = np.hypot(*to_goal) < 200.0
        target = np.arctan2(to_goal[1], to_goal[0]) if near else np.arctan2(route[1], route[0]) + back
    error = wrap_angle(float(target) - env._own.heading_rad)
    return np.array([np.clip(2.0 * error - 12.0 * env._own.r_rad_s, -1, 1), 1.0], np.float32)


def rollout(kind: str, seed: int):
    env = make(kind, avoid=True)
    _, info = env.reset(seed=seed)
    own, ships, penalty, done = [info["agent_pos"]], [env._traffic.positions()], 0.0, False
    while not done:
        _, _, terminated, truncated, info = env.step(rule_based_action(env, info))
        own.append(info["agent_pos"])
        ships.append(env._traffic.positions())
        penalty += info["reward_breakdown"]["colregs"]
        done = terminated or truncated
    return env, np.array(own), np.array(ships), penalty, info


def draw(kind: str, number: int, name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.viz.app import _setup_korean_font
    _setup_korean_font()

    for seed in range(100):   # 목적지까지 간 첫 번째 시드를 그린다
        env, own, ships, penalty, info = rollout(kind, seed)
        if info["reached_goal"] and info["encounter"] is not None:
            break
    else:
        raise RuntimeError(f"{kind}: 목적지에 도착한 판이 없습니다")

    ink, muted, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    other = ships[:, -1]
    gap = np.hypot(*(own - other).T)
    k = int(gap.argmin())
    end = min(len(own) - 1, k + 90)      # 조우 배는 지나간 뒤 90초까지만 그린다

    fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")
    ax.plot(*np.array([env._start, env._goal]).T, ls=(0, (4, 4)), lw=1, color=muted, label="계획 항로")
    for i in range(ships.shape[1] - 1):
        ax.plot(*ships[:, i].T, lw=1, color="#c4c4c4", label="무작위 배" if i == 0 else None)
    if len(env._hazards):
        ax.scatter(*env._hazards.T, marker="^", s=60, color=muted, label="위험물")
    for path, color, label in ((own, blue, "우리 배"), (other[:end + 1], orange, "조우 배")):
        ax.plot(*path.T, lw=2, color=color, label=label)
        marks = np.arange(0, len(path), 30)
        ax.scatter(*path[marks].T, s=36, color=color, edgecolor="white", lw=1.5, zorder=3)
        for m in marks[::2]:
            ax.annotate(f"{m}초", path[m], xytext=(6, 5), textcoords="offset points", fontsize=8, color=muted)
        j = min(len(path) - 1, 12)
        ax.annotate("", path[j], path[0], arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
    ax.plot(*np.array([own[k], other[k]]).T, lw=1.5, color=ink, zorder=4,
            label=f"최근접 {gap[k]:.0f} m ({k}초)")
    ax.scatter(*env._start, s=70, marker="s", color=ink, zorder=5)
    ax.scatter(*env._goal, s=170, marker="*", color=ink, zorder=5)
    ax.annotate("출발", env._start, xytext=(-8, -16), textcoords="offset points", ha="right", color=ink)
    ax.annotate("목적지", env._goal, xytext=(8, -16), textcoords="offset points", color=ink)

    pts = np.vstack([own, other[:end + 1]])
    lo, hi = pts.min(0) - 90, pts.max(0) + 90
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] - half, centre[1] + half),
           aspect="equal", xlabel="x 동쪽 [m]", ylabel="y 북쪽 [m]")
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{LABEL[kind]} (시드 {seed}) · 규칙 기반 시연, 학습된 정책 아님\n"
                 f"COLREGs 벌점 합계 {penalty:.2f}", loc="left", fontsize=11, color=ink)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False, fontsize=9)
    path = OUT / f"figE{number}_{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}  (시드 {seed}, 최근접 {gap[k]:.0f} m, 벌점 {penalty:.2f})")


if __name__ == "__main__":
    if "--figures-only" not in sys.argv:
        jobs = [(kind, avoid) for avoid in (False, True) for kind in enc.ENCOUNTER_TYPES]
        with ProcessPoolExecutor(N_WORKERS) as pool:
            print_table(list(pool.map(straight_trial, jobs)))
    for n, kind in enumerate(enc.ENCOUNTER_TYPES, start=1):
        draw(kind, n, kind)
