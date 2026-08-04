"""matplotlib 기반 ASVOceanEnv 렌더러.

해류/바람은 quiver, 파고는 contourf, 선박은 헤딩을 나타내는 화살표, 목표/타선박/
위험물은 마커로 그린다. `render_mode="rgb_array"`는 (H,W,3) uint8을 반환해 SB3의
영상 녹화 도구 등과 호환 가능하게 한다.
"""
from __future__ import annotations

import numpy as np


class OceanRenderer:
    def __init__(self, world_size_m: float, fig_size: tuple[float, float] = (6.0, 6.0),
                 field_grid: int = 15) -> None:
        self.world_size_m = world_size_m
        self.fig_size = fig_size
        self.field_grid = field_grid
        self._fig = None
        self._ax = None

    def _ensure_figure(self):
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=self.fig_size)
        return self._fig, self._ax

    def render(self, own_ship, goal_xy, hazards_xy, traffic, ocean, mode: str = "rgb_array"):
        import matplotlib.pyplot as plt

        fig, ax = self._ensure_figure()
        ax.clear()
        ax.set_xlim(0, self.world_size_m)
        ax.set_ylim(0, self.world_size_m)
        ax.set_aspect("equal")

        grid = np.linspace(0, self.world_size_m, self.field_grid)
        gx, gy = np.meshgrid(grid, grid)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)

        hs, _ = ocean.query_wave(pts)
        hs_grid = np.asarray(hs).reshape(gx.shape)
        ax.contourf(gx, gy, hs_grid, levels=10, cmap="Blues", alpha=0.5)

        current = ocean.query_current(pts)
        ax.quiver(gx, gy, current[:, 0].reshape(gx.shape), current[:, 1].reshape(gx.shape),
                   color="tab:cyan", alpha=0.7, scale=30, width=0.003)

        wind = ocean.query_wind(pts)
        ax.quiver(gx, gy, wind[:, 0].reshape(gx.shape), wind[:, 1].reshape(gx.shape),
                   color="tab:gray", alpha=0.4, scale=150, width=0.002)

        if len(hazards_xy) > 0:
            ax.scatter(hazards_xy[:, 0], hazards_xy[:, 1], marker="^", color="black", s=60, label="hazard")

        traffic_pos = traffic.positions()
        traffic_headings = traffic.headings()
        if len(traffic_pos) > 0:
            ax.scatter(traffic_pos[:, 0], traffic_pos[:, 1], marker="o", color="tab:purple", s=40, label="traffic")
            for pos, heading in zip(traffic_pos, traffic_headings):
                ax.arrow(pos[0], pos[1], 30 * np.cos(heading), 30 * np.sin(heading),
                          head_width=15, color="tab:purple")

        ax.scatter([goal_xy[0]], [goal_xy[1]], marker="*", color="gold", s=200, label="goal")
        ax.scatter([own_ship.x], [own_ship.y], marker="o", color="red", s=80, label="ASV")
        ax.arrow(own_ship.x, own_ship.y, 60 * np.cos(own_ship.heading_rad), 60 * np.sin(own_ship.heading_rad),
                  head_width=20, color="red")

        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"ASVOceanEnv (climate={ocean.climate.name})")

        if mode == "rgb_array":
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            return buf[:, :, :3].copy()

        try:
            plt.pause(0.001)
        except Exception:
            pass
        return None

    def save_png(self, path: str, own_ship, goal_xy, hazards_xy, traffic, ocean) -> None:
        self.render(own_ship, goal_xy, hazards_xy, traffic, ocean, mode="rgb_array")
        self._fig.savefig(path, dpi=150)

    def close(self) -> None:
        if self._fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
            self._fig = None
            self._ax = None
