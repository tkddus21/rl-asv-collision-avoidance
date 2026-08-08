"""docs/experiments.md에 쓰이는 그림을 생성한다.

make_figures.py와 분리한 이유: 이 스크립트는 학습이 끝난 모델 30개와
results/metrics.csv, results/logs/*/monitor.monitor.csv를 읽는다. 신규 클론에서는
바로 실행할 수 없고 run_comparison.ps1을 먼저 돌려야 한다.

저장소 루트에서 실행:
    .\.venv\Scripts\python.exe docs/make_result_figures.py
"""
from __future__ import annotations

import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(__file__).parent / "images"
OUT.mkdir(parents=True, exist_ok=True)

for _name in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [_name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

SEEDS = [0, 1, 2, 3, 4]
BUDGET = 600_000
CONFIGS = ["a2c_ocean_calm", "a2c_ocean_calm_discrete",
           "ppo_ocean_calm", "ppo_ocean_calm_discrete",
           "dqn_ocean_calm", "sarsa_ocean_calm"]
LABEL = {"a2c_ocean_calm": "A2C (연속)", "a2c_ocean_calm_discrete": "A2C (이산)",
         "ppo_ocean_calm": "PPO (연속)", "ppo_ocean_calm_discrete": "PPO (이산)",
         "dqn_ocean_calm": "DQN", "sarsa_ocean_calm": "SARSA"}
# 정책경사 계열은 파랑/초록, 가치기반은 주황/빨강 — 계열 차이가 한눈에 보이도록
COLOR = {"a2c_ocean_calm": "#1f77b4", "a2c_ocean_calm_discrete": "#7fb8de",
         "ppo_ocean_calm": "#2ca02c", "ppo_ocean_calm_discrete": "#93d193",
         "dqn_ocean_calm": "#ff7f0e", "sarsa_ocean_calm": "#d62728"}


def _save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


# ────────────────────────────────────────────────────────── 데이터 로딩

def load_metrics() -> dict:
    """(설정, 시드, 체크포인트스텝|None) -> 지표 딕셔너리."""
    out = {}
    with (ROOT / "results/metrics.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name, at = r["run_name"], None
            if "_at" in name:
                head, _, tail = name.rpartition("_at")
                if tail.isdigit():
                    name, at = head, int(tail)
            cfg, _, s = name.rpartition("_s")
            if not s.isdigit():
                continue
            succ = float(r["success_rate"])
            ship = float(r["ship_collision_rate"])
            gnd = float(r["grounding_rate"])
            out[(cfg, int(s), at)] = {
                "succ": succ, "ship": ship, "gnd": gnd,
                "timeout": max(0.0, round(1 - succ - ship - gnd, 4)),
                "steps": float(r["avg_steps"]),
            }
    return out


def load_curve(cfg: str, seed: int, n_bins: int = 40):
    """monitor CSV -> 균등 스텝 구간의 평균 에피소드 보상."""
    p = ROOT / f"results/logs/{cfg}_600k_s{seed}/monitor.monitor.csv"
    with p.open(encoding="utf-8") as f:
        f.readline()
        rows = [(float(r["r"]), float(r["l"])) for r in csv.DictReader(f)]
    edges = np.linspace(0, BUDGET, n_bins + 1)
    cum, out, bucket, bi = 0.0, [], [], 0
    for r, l in rows:
        cum += l
        bucket.append(r)
        while bi < n_bins and cum >= edges[bi + 1]:
            out.append(np.mean(bucket) if bucket else np.nan)
            bucket, bi = [], bi + 1
    if bucket and len(out) < n_bins:      # 마지막 구간이 통째로 비지 않게
        out.append(float(np.mean(bucket)))
    while len(out) < n_bins:              # 그래도 모자라면 직전 값을 이어 붙인다
        out.append(out[-1] if out else np.nan)
    return np.array(out[:n_bins]), (edges[:-1] + edges[1:]) / 2


# ────────────────────────────────────────────────────────── 그림 1

def fig_r1_learning_curves():
    """6설정의 5시드 평균±표준편차 학습곡선."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    groups = [("정책경사 (A2C · PPO)", CONFIGS[:4]), ("가치기반 (DQN · SARSA)", CONFIGS[4:])]

    for ax, (title, cfgs) in zip(axes, groups):
        for cfg in cfgs:
            curves = np.array([load_curve(cfg, s)[0] for s in SEEDS])
            x = load_curve(cfg, SEEDS[0])[1]
            m, sd = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0, ddof=1)
            ax.plot(x / 1000, m, color=COLOR[cfg], lw=1.9, label=LABEL[cfg])
            ax.fill_between(x / 1000, m - sd, m + sd, color=COLOR[cfg], alpha=0.16, lw=0)
        ax.axvline(300, color="k", ls=":", lw=1.2)
        ax.text(300, ax.get_ylim()[0], " 300k\n 체크포인트", fontsize=8, va="bottom", color="k")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("환경 스텝 [천]")
        ax.legend(fontsize=9, loc="lower right")
    axes[0].set_ylabel("에피소드 평균 보상")

    fig.suptitle("그림 R1 — 학습곡선 (5시드 평균 ± 표준편차)\n"
                 "정책경사는 300k에서 이미 평평하고, 가치기반은 끝까지 흔들린다",
                 fontsize=12.5, y=1.04)
    _save(fig, "figR1_learning_curves.png")


# ────────────────────────────────────────────────────────── 그림 2

def fig_r2_budget_effect(M):
    """300k -> 600k 짝지은 변화."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    for i, cfg in enumerate(CONFIGS):
        a = [M[(cfg + "_600k", s, 300_000)]["succ"] for s in SEEDS]
        b = [M[(cfg + "_600k", s, None)]["succ"] for s in SEEDS]
        for ya, yb in zip(a, b):
            ax1.plot([i - 0.17, i + 0.17], [ya, yb], color=COLOR[cfg], alpha=0.35, lw=1.1,
                     marker="o", ms=3.5)
        ax1.plot([i - 0.17, i + 0.17], [np.mean(a), np.mean(b)], color=COLOR[cfg],
                 lw=3.2, marker="o", ms=8, mec="k", mew=0.8, zorder=3)
        # 라벨은 화살표 위/아래로 — 오른쪽에 두면 마지막 설정에서 축 밖으로 잘린다
        delta = np.mean(b) - np.mean(a)
        ax1.annotate(f"{delta:+.2f}", (i, max(np.mean(a), np.mean(b)) + 0.055),
                     fontsize=10, ha="center", color=COLOR[cfg], fontweight="bold")
    ax1.set_xticks(range(len(CONFIGS)))
    ax1.set_xticklabels([LABEL[c].replace(" ", "\n") for c in CONFIGS], fontsize=9)
    ax1.set_ylabel("성공률")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("설정별: 왼쪽 300k -> 오른쪽 600k\n(가는 선 = 시드별, 굵은 선 = 평균)", fontsize=10.5)

    # 오른쪽: 예산 효과의 95% CI
    names, means, errs, cols = [], [], [], []
    for cfg in CONFIGS:
        d = [M[(cfg + "_600k", s, None)]["succ"] - M[(cfg + "_600k", s, 300_000)]["succ"]
             for s in SEEDS]
        names.append(LABEL[cfg])
        means.append(np.mean(d))
        errs.append(2.776 * np.std(d, ddof=1) / np.sqrt(len(d)))
        cols.append(COLOR[cfg])
    y = np.arange(len(names))
    ax2.barh(y, means, xerr=errs, color=cols, alpha=0.85, capsize=4,
             error_kw=dict(lw=1.3, ecolor="#333"))
    ax2.axvline(0, color="k", lw=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("성공률 변화 (600k - 300k)")
    ax2.set_title("예산 효과와 95% 신뢰구간\n구간이 0을 지나면 판정불가", fontsize=10.5)

    fig.suptitle("그림 R2 — 예산을 2배로 늘렸을 때: PPO는 크게 오르고 SARSA는 내려간다",
                 fontsize=12.5, y=1.03)
    _save(fig, "figR2_budget_effect.png")


# ────────────────────────────────────────────────────────── 그림 3

def fig_r3_outcome_mix(M):
    """600k 시점 4가지 결말 구성."""
    order = sorted(CONFIGS, key=lambda c: -np.mean([M[(c + "_600k", s, None)]["succ"] for s in SEEDS]))
    keys = [("succ", "성공", "#2a9d8f"), ("ship", "선박충돌", "#e76f51"),
            ("gnd", "좌초", "#b5651d"), ("timeout", "시간초과", "#8d99ae")]

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    left = np.zeros(len(order))
    y = np.arange(len(order))
    for k, name, color in keys:
        v = np.array([np.mean([M[(c + "_600k", s, None)][k] for s in SEEDS]) for c in order])
        ax.barh(y, v, left=left, color=color, label=name, edgecolor="white", lw=0.8)
        for i, (val, l0) in enumerate(zip(v, left)):
            if val > 0.035:
                ax.text(l0 + val / 2, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
        left += v

    for i, c in enumerate(order):
        sd = np.std([M[(c + "_600k", s, None)]["succ"] for s in SEEDS], ddof=1)
        ax.text(1.015, i, f"±{sd:.2f}", va="center", fontsize=8.5, color="#555")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[c] for c in order], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("에피소드 비율 (50회 x 5시드)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, -0.30))
    ax.text(1.015, -0.72, "성공률\n표준편차", fontsize=8, color="#555", ha="left")

    fig.suptitle("그림 R3 — 600k 시점의 결말 구성\n"
                 "가치기반의 실패는 충돌이 아니라 '시간초과'와 '좌초'다", fontsize=12.5, y=1.06)
    _save(fig, "figR3_outcome_mix.png")


# ────────────────────────────────────────────────────────── 그림 4

def _rollout(model, env, seed, discrete):
    obs, info = env.reset(seed=seed)
    goal, pos, spd = info["goal_pos"].copy(), [], []
    done, prev = False, info["agent_pos"].copy()
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a) if discrete else a)
        done = term or trunc
        p = info["agent_pos"].copy()
        spd.append(float(np.linalg.norm(p - prev)))
        pos.append(p)
        prev = p
    kind = "성공" if info.get("reached_goal") else ("시간초과" if trunc else "충돌/좌초")
    return np.asarray(pos), goal, np.asarray(spd), kind


def fig_r4_stall_trap():
    """같은 에피소드를 SARSA와 A2C에 각각 주고 항적을 비교."""
    from stable_baselines3 import A2C
    from src.algos import ExpectedSarsa
    from src.utils import make_env

    cfg_s = yaml.safe_load((ROOT / "configs/sarsa_ocean_calm_600k.yaml").read_text(encoding="utf-8"))
    cfg_a = yaml.safe_load((ROOT / "configs/a2c_ocean_calm_600k.yaml").read_text(encoding="utf-8"))
    sarsa = ExpectedSarsa.load(str(ROOT / "results/models/sarsa_ocean_calm_600k_s1.zip"), device="cpu")
    a2c = A2C.load(str(ROOT / "results/models/a2c_ocean_calm_600k_s1.zip"), device="cpu")

    # 같은 에피소드(동일 시드)에서 SARSA는 실패하고 A2C는 성공하는 사례를 찾는다
    chosen = None
    for ep_seed in range(40):
        env_s, env_a = make_env(cfg_s["env"]), make_env(cfg_a["env"])
        ps, goal, vs, ks = _rollout(sarsa, env_s, ep_seed, True)
        pa, _, va, ka = _rollout(a2c, env_a, ep_seed, False)
        env_s.close(); env_a.close()
        if ks == "시간초과" and ka == "성공":
            chosen = (ep_seed, ps, pa, goal, vs, va)
            break
    if chosen is None:
        print("  [건너뜀] 대비되는 에피소드를 찾지 못했습니다")
        return
    ep_seed, ps, pa, goal, vs, va = chosen
    print(f"  에피소드 시드 {ep_seed}: SARSA 시간초과 / A2C 성공")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8),
                                   gridspec_kw={"width_ratios": [1, 1.15]})

    world = cfg_s["env"]["world_size_m"]
    ax1.plot(pa[:, 0], pa[:, 1], color="#1f77b4", lw=2.2, label=f"A2C — 성공 ({len(pa)}스텝)")
    ax1.plot(ps[:, 0], ps[:, 1], color="#d62728", lw=2.2, label=f"SARSA — 시간초과 ({len(ps)}스텝)")
    ax1.plot(*ps[0], "o", ms=11, color="white", mec="k", mew=1.5, zorder=5)
    ax1.annotate("출발", ps[0], textcoords="offset points", xytext=(0, -18),
                 ha="center", fontsize=9.5, fontweight="bold")
    ax1.plot(*goal, "*", ms=22, color="gold", mec="k", zorder=5)
    ax1.annotate("목표", goal, textcoords="offset points", xytext=(0, -22),
                 ha="center", fontsize=9.5, fontweight="bold")
    ax1.plot(*ps[-1], "X", ms=11, color="#d62728", mec="k", zorder=5)
    ax1.annotate("SARSA 멈춘 곳", ps[-1], textcoords="offset points", xytext=(0, -20),
                 ha="center", fontsize=9, color="#d62728")
    ax1.set_xlim(0, world); ax1.set_ylim(0, world)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m]"); ax1.set_ylabel("y [m]")
    ax1.legend(fontsize=9, loc="best")
    ax1.set_title("같은 에피소드, 같은 출발점과 목표", fontsize=11)

    ax2.plot(np.arange(len(va)), va, color="#1f77b4", lw=1.0, alpha=0.85, label="A2C")
    ax2.plot(np.arange(len(vs)), vs, color="#d62728", lw=1.0, alpha=0.85, label="SARSA")
    ax2.axhline(7.0, color="k", ls="--", lw=1.1)
    ax2.text(len(vs) * 0.03, 7.15, "최대 속도 7.0 m/s", fontsize=8.5)
    ax2.axhline(float(np.mean(vs)), color="#d62728", ls=":", lw=1.4)
    ax2.text(len(vs) * 0.55, float(np.mean(vs)) + 0.22,
             f"SARSA 평균 {np.mean(vs):.2f} m/s (최대의 {np.mean(vs)/7*100:.0f}%)",
             fontsize=9, color="#d62728", fontweight="bold")
    ax2.set_xlabel("스텝"); ax2.set_ylabel("스텝당 이동거리 [m]")
    ax2.set_ylim(0, 8.6)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.set_title("속도 프로파일 — SARSA는 사실상 정지해 있다", fontsize=11)

    fig.suptitle("그림 R4 — '정지 함정': 가치기반 정책이 목표를 포기하는 방식",
                 fontsize=12.5, y=1.02)
    _save(fig, "figR4_stall_trap.png")


if __name__ == "__main__":
    print("결과 그림 생성 시작 ->", OUT)
    M = load_metrics()
    print("[fig_r1_learning_curves]"); fig_r1_learning_curves()
    print("[fig_r2_budget_effect]"); fig_r2_budget_effect(M)
    print("[fig_r3_outcome_mix]"); fig_r3_outcome_mix(M)
    print("[fig_r4_stall_trap]"); fig_r4_stall_trap()
    print("완료.")
