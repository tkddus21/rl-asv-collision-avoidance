"""EpisodeRecord를 matplotlib으로 그린다.

Tkinter에 의존하지 않으므로 Agg 백엔드로 단독 실행·테스트가 가능하다.

**성능이 설계의 중심이다.** 기존 렌더러(src/envs/ocean/renderer.py)는 매 프레임
`ax.clear()` 후 contourf·quiver를 다시 그리는데, 타임라인을 드래그하며 수백 프레임을
넘길 때 그 방식으로는 버벅인다. 여기서는 아티스트를 한 번 만들고 데이터만 갈아끼운다.
"""
from __future__ import annotations

import numpy as np

from src.viz.record import EpisodeRecord

C_OWN = "#d62728"
C_TRAFFIC = "#7b3fa0"
C_HAZARD = "#3a2c1a"
C_GOAL = "gold"
C_CURRENT = "#1b9e9e"
C_WIND = "#8a8a8a"


class MapArtist:
    """지도 한 장을 소유하고 `update(t)`로 프레임을 바꾼다."""

    def __init__(self, ax, record: EpisodeRecord, *, show_wind: bool = True) -> None:
        self.ax = ax
        self.record = record
        self.show_wind = show_wind
        world = record.world_size_m

        ax.set_xlim(0, world)
        ax.set_ylim(0, world)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        # 파고 — contourf가 아니라 imshow. set_data로 갱신되므로 재생성 비용이 없다
        wave = record.field_wave
        self.im = ax.imshow(wave[0], origin="lower", extent=(0, world, 0, world),
                            cmap="Blues", alpha=0.55, vmin=float(wave.min()),
                            vmax=float(max(wave.max(), wave.min() + 1e-6)),
                            interpolation="bilinear", zorder=0)

        g = record.field_current.shape[1]
        axis = np.linspace(0, world, g)
        gx, gy = np.meshgrid(axis, axis)
        cur = record.field_current[0]
        self.q_current = ax.quiver(gx, gy, cur[..., 0], cur[..., 1], color=C_CURRENT,
                                   alpha=0.75, scale=30, width=0.003, zorder=1)
        if show_wind:
            wnd = record.field_wind[0]
            self.q_wind = ax.quiver(gx, gy, wnd[..., 0], wnd[..., 1], color=C_WIND,
                                    alpha=0.35, scale=150, width=0.002, zorder=1)
        else:
            self.q_wind = None

        # 에피소드 내내 고정인 것들
        hz = record.hazards
        if len(hz):
            ax.scatter(hz[:, 0], hz[:, 1], marker="^", s=90, color=C_HAZARD,
                       zorder=4, label="위험물")
        goal = record.goal
        ax.scatter([goal[0]], [goal[1]], marker="*", s=320, color=C_GOAL,
                   edgecolors="k", linewidths=0.8, zorder=5, label="목표")

        # 매 프레임 바뀌는 것들
        (self.trail,) = ax.plot([], [], "-", color=C_OWN, lw=1.8, alpha=0.85,
                                zorder=3, label="항적")
        self.own = ax.scatter([], [], marker="o", s=90, color=C_OWN,
                              edgecolors="k", linewidths=0.8, zorder=6, label="자선")
        self.own_dir = ax.quiver([0], [0], [0], [0], color=C_OWN, scale=12,
                                 width=0.008, zorder=6)
        self.traffic = ax.scatter([], [], marker="o", s=55, color=C_TRAFFIC,
                                  edgecolors="k", linewidths=0.5, zorder=5, label="타선박")
        n_traffic = record.traffic.shape[1]
        self.traffic_dir = ax.quiver(np.zeros(n_traffic), np.zeros(n_traffic),
                                     np.zeros(n_traffic), np.zeros(n_traffic),
                                     color=C_TRAFFIC, scale=16, width=0.005, zorder=5)
        self.title = ax.set_title("")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

        self._last_field_index = -1
        self.update(0)

    def update(self, t: int) -> None:
        rec = self.record
        f = rec.frame(t)

        # 필드는 60초마다만 바뀐다 — 인덱스가 그대로면 건드리지 않는다
        fi = rec.field_index(f["t"])
        if fi != self._last_field_index:
            self.im.set_data(rec.field_wave[fi])
            cur = rec.field_current[fi]
            self.q_current.set_UVC(cur[..., 0], cur[..., 1])
            if self.q_wind is not None:
                wnd = rec.field_wind[fi]
                self.q_wind.set_UVC(wnd[..., 0], wnd[..., 1])
            self._last_field_index = fi

        trail = f["trail"]
        self.trail.set_data(trail[:, 0], trail[:, 1])

        xy = f["own_xy"]
        self.own.set_offsets(np.asarray([xy]))
        self.own_dir.set_offsets(np.asarray([xy]))
        self.own_dir.set_UVC(np.cos(f["heading"]), np.sin(f["heading"]))

        tr = f["traffic"]
        if len(tr):
            self.traffic.set_offsets(tr[:, :2])
            self.traffic_dir.set_offsets(tr[:, :2])
            self.traffic_dir.set_UVC(np.cos(tr[:, 2]), np.sin(tr[:, 2]))

        m = rec.meta
        self.title.set_text(
            f"{m.get('run_name', '?')} · ep{m.get('episode_index', 0):03d} "
            f"({m['outcome']})   {f['t'] + 1}/{len(rec)}스텝"
        )


def status_lines(record: EpisodeRecord, t: int) -> list[tuple[str, str]]:
    """상태 패널에 뿌릴 (이름, 값) 목록. GUI와 그리기를 분리해 두기 위한 함수."""
    f = record.frame(t)
    dt = float(record.meta.get("dt_s", 1.0))
    return [
        ("속도", f"{f['speed']:.2f} m/s"),
        ("회두각속도", f"{np.rad2deg(f['yaw_rate']):+.2f} °/s"),
        ("러더 명령", f"{f['action'][0]:+.2f}"),
        ("스로틀 명령", f"{f['action'][1]:.2f}"),
        ("목표까지", f"{f['goal_distance']:.0f} m"),
        ("안전 여유", f"{f['min_obstacle_distance']:.0f} m"),
        ("경과 시간", f"{f['t'] * dt:.0f} s"),
        ("스텝 보상", f"{f['reward']:+.3f}"),
    ]
