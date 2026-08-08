"""docs/simulator.md에 쓰이는 그림을 모두 생성한다.

저장소 루트에서 실행:
    .\.venv\Scripts\python.exe docs/make_figures.py

출력: docs/images/*.png (전부 이 스크립트로 재생성 가능 — 문서와 코드가 어긋나지 않게)
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))  # 저장소 루트

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from src.envs.asv_ocean_env import ASVOceanEnv
from src.envs.ocean.fields import CLIMATE_REGISTRY, OceanState, _SpectralGrid
from src.envs.ocean.rewards import potential_shaping
from src.envs.ocean.ship_dynamics import ShipParams, ShipState, step_ship, wrap_angle

OUT = pathlib.Path(__file__).parent / "images"
OUT.mkdir(parents=True, exist_ok=True)
ZERO = np.array([0.0, 0.0])

# ── 한글 폰트 (Windows 기본 맑은 고딕) ────────────────────────────────
for _name in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        # 맑은 고딕에는 유니코드 마이너스(U+2212) 글리프가 없어 DejaVu Sans를 폴백으로 둔다
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [_name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False  # ASCII 하이픈 사용
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

C_WAVE = "Blues"
C_CUR = "#1b9e9e"
C_WIND = "#8a8a8a"


def _save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(pathlib.Path.cwd())}")


def _make_ocean(regime_key: str, seed: int, resolution: int = 48, world: float = 2000.0):
    """문서용 필드 스냅샷 생성 (ASVOceanEnv 없이 OceanState만 단독 사용)."""
    return OceanState(
        climate=CLIMATE_REGISTRY[regime_key],
        resolution=resolution,
        extent_m=world,
        field_update_interval_s=60.0,
        rng=np.random.default_rng(seed),
    )


def _field_backdrop(ax, ocean, world, n=18, wind=False):
    """파고 색칠 + 해류(선택적으로 바람) 화살표를 축에 그린다."""
    g = np.linspace(0, world, n)
    gx, gy = np.meshgrid(g, g)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    hs, _ = ocean.query_wave(pts)
    cur = ocean.query_current(pts)
    cf = ax.contourf(gx, gy, hs.reshape(n, n), levels=14, cmap=C_WAVE, alpha=0.85)
    ax.quiver(gx, gy, cur[:, 0].reshape(n, n), cur[:, 1].reshape(n, n),
              color=C_CUR, scale=18, width=0.004, alpha=0.9)
    if wind:
        wd = ocean.query_wind(pts)
        ax.quiver(gx, gy, wd[:, 0].reshape(n, n), wd[:, 1].reshape(n, n),
                  color=C_WIND, scale=180, width=0.003, alpha=0.7)
    ax.set_xlim(0, world)
    ax.set_ylim(0, world)
    ax.set_aspect("equal")
    return cf


# ══════════════════════════════════════════════════════════════════
# Fig 1. 기후 레짐 3종 비교
# ══════════════════════════════════════════════════════════════════
def fig01_regimes():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    titles = {"calm": "평온 (calm)", "moderate": "보통 (moderate)", "storm": "폭풍 (storm)"}
    for ax, key in zip(axes, ["calm", "moderate", "storm"]):
        reg = CLIMATE_REGISTRY[key]
        ocean = _make_ocean(key, seed=7)
        cf = _field_backdrop(ax, ocean, 2000.0, n=20, wind=True)
        fig.colorbar(cf, ax=ax, fraction=0.046, label="유의파고 Hs [m]")
        ax.set_title(f"{titles[key]}\n파고 {reg.wave_height_mean} m · 풍속 {reg.wind_speed_mean} m/s "
                     f"· 해류 {reg.current_speed_mean} m/s", fontsize=10)
        ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    fig.suptitle("그림 1 — 기후 레짐 3종 (동일 시드, 색=파고 / 청록=해류 / 회색=바람)",
                 fontsize=13, y=1.02)
    _save(fig, "fig01_regimes.png")


# ══════════════════════════════════════════════════════════════════
# Fig 2. 필드 생성 4단계 (스펙트럴 합성)
# ══════════════════════════════════════════════════════════════════
def fig02_spectral_synthesis():
    rng = np.random.default_rng(3)
    res, extent, L = 64, 2000.0, 500.0

    raw = (rng.standard_normal((res, res)) + 1j * rng.standard_normal((res, res))) / np.sqrt(2)
    white = np.fft.ifft2(raw).real

    grid = _SpectralGrid(res, extent, L, 600.0, np.random.default_rng(3))
    amp = np.fft.fftshift(grid._amplitude)
    smooth = grid.values()
    final = 1.5 + 0.7 * smooth  # moderate 레짐 파고로 스케일

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    panels = [
        (white, "① 백색잡음\n(위상만 무작위 → 지저분함)", "coolwarm", None),
        (amp, "② 가우시안 스펙트럼 필터\n(긴 파장만 통과)", "magma", None),
        (smooth, "③ 역FFT 결과\n(매끄러운 무작위 지도, 평균0)", "coolwarm", None),
        (np.clip(final, 0, None), "④ 레짐 평균·표준편차로 스케일\n(= 실제 파고장 [m])", C_WAVE, None),
    ]
    for ax, (data, title, cmap, _) in zip(axes, panels):
        im = ax.imshow(data, cmap=cmap, origin="lower")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("그림 2 — 파고장 제작 과정: 노이즈를 '자연스러운 바다'로 바꾸는 4단계",
                 fontsize=13, y=1.04)
    _save(fig, "fig02_spectral_synthesis.png")


# ══════════════════════════════════════════════════════════════════
# Fig 3. 상관길이가 무늬 크기를 결정
# ══════════════════════════════════════════════════════════════════
def fig03_correlation_length():
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    for ax, L in zip(axes, [200.0, 500.0, 1000.0, 2000.0]):
        g = _SpectralGrid(64, 2000.0, L, 600.0, np.random.default_rng(11))
        im = ax.imshow(g.values(), cmap=C_WAVE, origin="lower")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"상관길이 L = {L:.0f} m", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("그림 3 — 상관길이 = 무늬 덩어리 크기 (클수록 넓게 퍼진 기상계)",
                 fontsize=13, y=1.04)
    _save(fig, "fig03_correlation_length.png")


# ══════════════════════════════════════════════════════════════════
# Fig 4. 시간 진화 (OU 과정)
# ══════════════════════════════════════════════════════════════════
def fig04_time_evolution():
    ocean = _make_ocean("moderate", seed=5)
    times = [0, 600, 1200, 1800]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    prev = 0
    for ax, t in zip(axes, times):
        while prev < t:
            ocean.advance(60.0)
            prev += 60
        cf = _field_backdrop(ax, ocean, 2000.0, n=18)
        fig.colorbar(cf, ax=ax, fraction=0.046)
        ax.set_title(f"t = {t} s ({t//60}분)", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("그림 4 — 같은 바다의 시간 변화: 순간이동이 아니라 서서히 흘러간다 (OU 과정)",
                 fontsize=13, y=1.03)
    _save(fig, "fig04_time_evolution.png")


# ══════════════════════════════════════════════════════════════════
# Fig 5. 선박 응답 — 스로틀 스텝응답 & 선회권
# ══════════════════════════════════════════════════════════════════
def fig05_ship_response():
    p = ShipParams()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))

    for thr in [0.25, 0.5, 0.75, 1.0]:
        s = ShipState(0, 0, 0.0, 0.0, 0.0)
        ts, us = [], []
        for i in range(180):
            s, _ = step_ship(s, 0.0, thr, p, ZERO, ZERO, 0.0, 0.0, 1.0, substeps=4)
            ts.append(i + 1); us.append(s.u_mps)
        ax1.plot(ts, us, lw=2, label=f"스로틀 {thr:.2f}")
    ax1.axhline(p.max_speed_mps, ls="--", c="crimson", lw=1.2, label=f"설계 최대 {p.max_speed_mps} m/s")
    ax1.set_xlabel("시간 [s]"); ax1.set_ylabel("속도 u [m/s]")
    ax1.set_title("(a) 스로틀 계단입력 응답\n엔진을 밟아도 관성 때문에 서서히 붙는다", fontsize=11)
    ax1.legend(fontsize=9)

    for rud, c in zip([0.25, 0.5, 0.75, 1.0], ["#4c72b0", "#55a868", "#c44e52", "#8172b2"]):
        s = ShipState(0, 0, 0.0, 0.0, 0.0)
        xs, ys = [0.0], [0.0]
        for _ in range(600):
            s, _ = step_ship(s, rud, 1.0, p, ZERO, ZERO, 0.0, 0.0, 1.0, substeps=4)
            xs.append(s.x); ys.append(s.y)
        ax2.plot(xs, ys, lw=2, color=c, label=f"러더 {rud*35:.0f}°")
    ax2.plot(0, 0, "ko", ms=8, label="출발")
    ax2.set_aspect("equal")
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("y [m]")
    ax2.set_title("(b) 선회권 (600초 전속 항주)\n키를 꺾을수록 회전 반경이 작아진다", fontsize=11)
    ax2.legend(fontsize=9)

    fig.suptitle("그림 5 — 노모토 모델 검증: 배는 자동차처럼 즉각 반응하지 않는다",
                 fontsize=13, y=1.0)
    _save(fig, "fig05_ship_response.png")


# ══════════════════════════════════════════════════════════════════
# Fig 6. 항력 캘리브레이션 버그 (R-1 / R-2)
# ══════════════════════════════════════════════════════════════════
def fig06_drag_bug():
    buggy = ShipParams(water_drag_coef=1.0, wind_drag_coef=0.02, wave_drag_coef=0.05)
    fixed = ShipParams()
    headwind = np.array([-18.0, 0.0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.9), layout="constrained")
    handles = None
    cases = [
        ("무교란", ZERO, 0.0),
        ("폭풍 (맞바람 18 m/s, 파고 4.5 m)", headwind, 4.5),
    ]
    for ax, params, label, color in [
        (ax1, buggy, "수정 전 (water_drag=1.0)", "crimson"),
        (ax2, fixed, "수정 후 (water_drag=0.002)", "seagreen"),
    ]:
        for name, wind, hs in cases:
            s = ShipState(0, 0, 0.0, 0.0, 0.0)
            us = []
            for _ in range(300):
                s, _ = step_ship(s, 0.0, 1.0, params, ZERO, wind, hs, 0.0, 1.0, substeps=4)
                us.append(s.u_mps)
            ls = "-" if name == "무교란" else "--"
            ax.plot(range(1, 301), us, lw=2.4, ls=ls, label=name)
        ax.axhline(7.0, ls=":", c="gray", lw=1.4, label="설계 최대 7.0 m/s")
        ax.axhspan(0, 0.7, color="crimson", alpha=0.07)
        ax.set_ylim(-0.2, 7.6)
        ax.set_xlabel("전속 항주 시간 [s]"); ax.set_ylabel("속도 [m/s]")
        ax.set_title(label, fontsize=12, color=color, weight="bold")
        handles = ax.get_legend_handles_labels()
    # 주석은 데이터가 없는 빈 영역에 배치하고, 범례는 그림 하단에 공유한다
    ax1.text(150, 4.2, "평형 0.65 m/s = 설계의 9%\n300초에 193 m 이동\n→ 목표 도달 불가 (과제 붕괴)",
             ha="center", fontsize=11.5, color="crimson", weight="bold",
             bbox=dict(fc="white", ec="crimson", alpha=0.9, boxstyle="round,pad=0.5"))
    ax2.text(150, 4.1, "무교란 5.83 m/s (설계의 83%)\n폭풍 2.39 m/s\n→ 느려지되 기동 가능",
             ha="center", fontsize=11.5, color="seagreen", weight="bold",
             bbox=dict(fc="white", ec="seagreen", alpha=0.9, boxstyle="round,pad=0.5"))
    fig.legend(*handles, loc="outside lower center", ncol=3, fontsize=10)
    fig.suptitle("그림 6 — 검토에서 잡아낸 치명 버그: 항력 500배 과대 계상 (R-1 / R-2)",
                 fontsize=13)
    _save(fig, "fig06_drag_bug.png")


# ══════════════════════════════════════════════════════════════════
# Fig 7. 셰이핑 감마 문제 (R-3)
# ══════════════════════════════════════════════════════════════════
def fig07_shaping_bug():
    alpha, steps = 0.01, 1800
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    dists = np.linspace(0, 1400, 200)
    for gamma, c in [(0.99, "crimson"), (1.0, "seagreen")]:
        idle = [potential_shaping(d, d, alpha, gamma) * steps for d in dists]
        ax1.plot(dists, idle, lw=2.4, color=c, label=f"shaping_gamma = {gamma}")
    ax1.axhline(100, ls="--", c="k", lw=1.4, label="목표 도달 보너스 +100")
    ax1.set_xlabel("목표까지 거리 [m]"); ax1.set_ylabel("에피소드 누적 보상")
    ax1.set_title("(a) 제자리에 가만히 있을 때 받는 총 보상\n"
                  "γ=0.99면 멀수록 이득 — 목표 도달보다 유리해진다", fontsize=11)
    ax1.legend(fontsize=9)

    rng = np.random.default_rng(0)
    d = 1200.0
    path = [d]
    for _ in range(300):
        d = max(0.0, d - rng.normal(3.0, 6.0))
        path.append(d)
    for gamma, c in [(0.99, "crimson"), (1.0, "seagreen")]:
        cum = np.cumsum([potential_shaping(path[i], path[i + 1], alpha, gamma)
                         for i in range(len(path) - 1)])
        ax2.plot(cum, lw=2.2, color=c, label=f"γ = {gamma}")
    ax2.axhline(alpha * (path[0] - path[-1]), ls="--", c="seagreen", lw=1.2,
                label="α×(시작-최종거리) (텔레스코핑)")
    ax2.set_xlabel("스텝"); ax2.set_ylabel("누적 셰이핑 보상")
    ax2.set_title("(b) 실제로 목표에 접근하는 경로\nγ=1.0이면 누적이 정확히 '순 진행거리'가 된다",
                  fontsize=11)
    ax2.legend(fontsize=9)

    fig.suptitle("그림 7 — 보상 설계 함정: 감마 하나가 '무위도식이 이득'을 만든다 (R-3)",
                 fontsize=13, y=1.0)
    _save(fig, "fig07_shaping_bug.png")


# ══════════════════════════════════════════════════════════════════
# Fig 8. 관측 벡터 62차원 구조
# ══════════════════════════════════════════════════════════════════
def fig08_observation_layout():
    blocks = [
        ("자기선박\n(목표거리·방위·속도·헤딩)", 7, "#4c72b0"),
        ("로컬 해양\n(해류·바람·파고)", 9, "#1b9e9e"),
        ("전방 예보\n(200m·500m)", 4, "#55a868"),
        ("기후\nonehot", 3, "#b39c4d"),
        ("정적 위험물\n(3개×3)", 9, "#8172b2"),
        ("타선박 (5척 × 8: 거리·방위·상대속도·dcpa·tcpa·접근율)", 40, "#c44e52"),
    ]
    fig, ax = plt.subplots(figsize=(15, 3.4))
    x = 0
    for name, w, color in blocks:
        ax.add_patch(Rectangle((x, 0), w, 1, facecolor=color, edgecolor="white", lw=2, alpha=0.88))
        ax.text(x + w / 2, 0.5, name, ha="center", va="center", color="white",
                fontsize=9.5, weight="bold")
        ax.text(x + w / 2, -0.16, f"{w}차원", ha="center", fontsize=9, color=color, weight="bold")
        x += w
    ax.set_xlim(0, x); ax.set_ylim(-0.35, 1.15)
    ax.axis("off")
    ax.set_title(f"그림 8 — 에이전트가 매 순간 받는 관측 {x}차원의 구성\n"
                 "(모든 값은 -1~1로 정규화되어 신경망에 들어간다)", fontsize=13)
    _save(fig, "fig08_observation_layout.png")


# ══════════════════════════════════════════════════════════════════
# Fig 9. P-조타기 항적 (3 레짐)
# ══════════════════════════════════════════════════════════════════
def _run_p_controller(regime: str, seed: int):
    env = ASVOceanEnv(climate={"mode": "fixed", "fixed_regime": regime})
    obs, info = env.reset(seed=seed)
    xs, ys, hs_track, breakdown = [env._own.x], [env._own.y], [], []
    done = False
    while not done:
        to_goal = env._goal - np.array([env._own.x, env._own.y])
        bearing = wrap_angle(float(np.arctan2(to_goal[1], to_goal[0])) - env._own.heading_rad)
        rudder = float(np.clip(bearing / np.deg2rad(35), -1, 1))
        obs, r, term, trunc, info = env.step(np.array([rudder, 1.0], dtype=np.float32))
        xs.append(env._own.x); ys.append(env._own.y)
        h, _ = env._ocean.query_wave(np.array([[env._own.x, env._own.y]]))
        hs_track.append(float(h[0]))
        breakdown.append(dict(info["reward_breakdown"]))
        done = term or trunc
    return env, xs, ys, hs_track, breakdown, info


def _p_controller_success_rate(regime: str, n: int = 10, seed0: int = 100) -> int:
    """레짐별 P-조타기 목표 도달 횟수 (단일 항적이 대표성 있는지 판단용)."""
    hits = 0
    for i in range(n):
        env, *_, info = _run_p_controller(regime, seed0 + i)
        hits += bool(info["reached_goal"])
        env.close()
    return hits


def fig09_tracks():
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.0), layout="constrained")
    for ax, regime in zip(axes, ["calm", "moderate", "storm"]):
        env, xs, ys, _, _, info = _run_p_controller(regime, 42)
        _field_backdrop(ax, env._ocean, env.world_size_m, n=18)
        ax.plot(xs, ys, lw=2.6, color="crimson", label="항적", zorder=5)
        ax.plot(xs[0], ys[0], "o", ms=11, color="red", mec="k", label="출발", zorder=6)
        ax.plot(*env._goal, "*", ms=20, color="gold", mec="k", label="목표", zorder=6)
        if len(env._hazards):
            ax.plot(env._hazards[:, 0], env._hazards[:, 1], "^", ms=10,
                    color="k", label="위험물", zorder=6)
        env.close()
        hits = _p_controller_success_rate(regime)
        ok = info["reached_goal"]
        ax.set_title(
            f"{regime}\n이 항적(seed 42): {'도달 성공' if ok else '미도달'} ({info['step_count']}초)"
            f"\n10회 집계 도달률: {hits}/10",
            fontsize=11, color=("seagreen" if ok else "crimson"))
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(fontsize=9, loc="upper left")
    fig.suptitle("그림 9 — 비학습 기준선(P-조타기) 항적: '과제가 애초에 풀리는가'를 먼저 검증한다",
                 fontsize=13)
    _save(fig, "fig09_tracks.png")


# ══════════════════════════════════════════════════════════════════
# Fig 10. 보상 분해 시계열
# ══════════════════════════════════════════════════════════════════
def fig10_reward_breakdown():
    env, xs, ys, hs_track, breakdown, info = _run_p_controller("storm", 42)
    env.close()
    keys = ["shaping", "cpa", "seakeeping", "fuel"]
    colors = {"shaping": "#55a868", "cpa": "#c44e52",
              "seakeeping": "#4c72b0", "fuel": "#b39c4d"}
    labels = {"shaping": "진행 셰이핑 (+)", "cpa": "충돌위험 (-)",
              "seakeeping": "높은 파도 (-)", "fuel": "연료 (-)"}

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(13, 12), sharex=True,
                                             layout="constrained")
    for k in keys:
        ax1.plot([b.get(k, 0.0) for b in breakdown], lw=1.5,
                 color=colors[k], label=labels[k])
    ax1.axhline(0, c="k", lw=0.8)
    ax1.set_ylabel("스텝 보상")
    ax1.set_title("(a) 매 스텝 보상 항별 기여 — 폭풍에서는 '높은 파도' 항이 압도적으로 지배한다",
                  fontsize=11)
    ax1.legend(fontsize=9, ncol=4)

    # seakeeping이 워낙 커서 나머지가 0선에 붙어 보이므로 따로 확대한다
    small = ["shaping", "cpa", "fuel"]
    for k in small:
        ax2.plot([b.get(k, 0.0) for b in breakdown], lw=1.6,
                 color=colors[k], label=labels[k])
    ax2.axhline(0, c="k", lw=0.8)
    ax2.set_ylabel("스텝 보상")
    ax2.set_title("(b) (a)에서 가려진 나머지 항 확대 — 스케일이 100배 가까이 차이난다", fontsize=11)
    ax2.legend(fontsize=9, ncol=3)

    for k in keys:
        ax3.plot(np.cumsum([b.get(k, 0.0) for b in breakdown]), lw=2,
                 color=colors[k], label=labels[k])
    ax3.axhline(0, c="k", lw=0.8)
    ax3.set_ylabel("누적 보상")
    ax3.set_title("(c) 누적 — 어느 항이 최종 점수를 지배하는지 한눈에", fontsize=11)
    ax3.legend(fontsize=9, ncol=4)

    ax4.plot(hs_track, lw=1.8, color="#4c72b0", label="항적 위 파고 Hs")
    ax4.axhline(3.0, ls="--", c="crimson", lw=1.4, label="안전운항한계 3 m")
    ax4.fill_between(range(len(hs_track)), 3.0, hs_track,
                     where=np.array(hs_track) > 3.0, color="crimson", alpha=0.2)
    ax4.set_ylabel("파고 [m]"); ax4.set_xlabel("시간 [s]")
    ax4.set_title("(d) 배가 실제로 지나간 파고 — 한계 초과량이 (a)의 파란 페널티와 정확히 대응", fontsize=11)
    ax4.legend(fontsize=9)

    fig.suptitle("그림 10 — 보상 설계 진단: 폭풍 레짐 1 에피소드의 점수 흐름", fontsize=13)
    _save(fig, "fig10_reward_breakdown.png")


# ══════════════════════════════════════════════════════════════════
# Fig 11. 격자(구세대) vs 연속(현세대)
# ══════════════════════════════════════════════════════════════════
def fig11_grid_vs_ocean():
    from src.envs.asv_grid_env import ASVGridEnv

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.4))

    genv = ASVGridEnv(grid_size=12, n_static_obstacles=4, n_dynamic_obstacles=3)
    genv.reset(seed=3)
    n = genv.grid_size
    ax1.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax1.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax1.grid(which="minor", color="lightgray", lw=1)
    ax1.grid(which="major", visible=False)
    for x, y in genv._static_obstacles:
        ax1.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color="gray"))
    for x, y in genv._dynamic_obstacles:
        ax1.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color="mediumpurple"))
    ax1.add_patch(Rectangle((genv._goal_pos[0] - 0.5, genv._goal_pos[1] - 0.5), 1, 1, color="gold"))
    ax1.add_patch(Rectangle((genv._agent_pos[0] - 0.5, genv._agent_pos[1] - 0.5), 1, 1, color="red"))
    ax1.set_xlim(-0.5, n - 0.5); ax1.set_ylim(-0.5, n - 0.5)
    ax1.set_aspect("equal")
    ax1.set_title("ASVGridEnv (구세대)\n칸 단위 이동 · 행동 5개 · 바다 없음", fontsize=11)

    oenv = ASVOceanEnv(climate={"mode": "fixed", "fixed_regime": "moderate"})
    oenv.reset(seed=3)
    for _ in range(240):
        oenv.step(np.array([0.15, 1.0], dtype=np.float32))
    cf = _field_backdrop(ax2, oenv._ocean, oenv.world_size_m, n=18)
    fig.colorbar(cf, ax=ax2, fraction=0.046, label="파고 [m]")
    ax2.plot(oenv._own.x, oenv._own.y, "o", ms=12, color="red", mec="k")
    ax2.plot(*oenv._goal, "*", ms=20, color="gold", mec="k")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("ASVOceanEnv (현세대)\n실수 좌표 · 러더/스로틀 연속 · 해류·바람·파고", fontsize=11)
    oenv.close()

    fig.suptitle("그림 11 — 세대 비교: 무엇이 달라졌는가", fontsize=13, y=0.99)
    _save(fig, "fig11_grid_vs_ocean.png")


if __name__ == "__main__":
    print("그림 생성 시작 ->", OUT)
    for fn in [fig01_regimes, fig02_spectral_synthesis, fig03_correlation_length,
               fig04_time_evolution, fig05_ship_response, fig06_drag_bug,
               fig07_shaping_bug, fig08_observation_layout, fig09_tracks,
               fig10_reward_breakdown, fig11_grid_vs_ocean]:
        print(f"[{fn.__name__}]")
        fn()
    print("완료.")
