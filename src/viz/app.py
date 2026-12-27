"""Tkinter 재생 뷰어.

기록된 에피소드를 열어 되감기·프레임 이동·상태 확인을 한다. 정책을 굴리는 일은 하지
않는다 — 그건 recorder.py의 몫이고, 이 분리가 되감기와 정책 비교를 가능하게 한다.

재생은 스레드가 아니라 Tk의 `after()` 타이머로 돈다. matplotlib 아티스트를 여러
스레드에서 만지면 깨지기 때문이다.
"""
from __future__ import annotations

import re
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Sequence

import matplotlib
from matplotlib.figure import Figure

from src.viz.artist import MapArtist, status_lines
from src.viz.record import (BREAKDOWN_KEYS, OUTCOME_SUCCESS,
                            load_episode, load_index)

SPEEDS = (0.5, 1.0, 2.0, 4.0, 8.0)
BASE_INTERVAL_MS = 50          # 1배속에서 초당 20프레임


def _setup_korean_font() -> None:
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    for name in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = "sans-serif"
            # 맑은 고딕에 유니코드 마이너스 글리프가 없어 DejaVu Sans를 폴백으로 둔다
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


class ReplayApp:
    """기록 폴더 하나를 재생하는 창.

    records를 리스트로 받는 이유: 나중에 두 정책을 좌우로 나란히 놓을 때 같은 창을
    그대로 쓰기 위해서다(docs/experiments.md#3-다음-단계). 지금은 첫 번째만 그린다.
    """

    def __init__(self, root: tk.Tk, record_dirs: str | Path | Sequence[str | Path]) -> None:
        self.root = root
        if isinstance(record_dirs, (str, Path)):
            record_dirs = [record_dirs]
        self.dirs = [Path(d) for d in record_dirs]
        if not self.dirs:
            raise ValueError("기록 폴더가 하나도 없습니다.")
        self.run_i = 0
        self._current_ep = 0
        self.index = load_index(self.dirs[0])
        if not self.index:
            raise ValueError(f"{self.dirs[0]}에 기록된 에피소드가 없습니다.")

        # launch()가 아니라 여기서 부른다 — ReplayApp을 직접 만드는 경우(테스트, 훗날의
        # 두 정책 비교 창)에도 축·범례의 한글이 깨지지 않아야 한다.
        _setup_korean_font()

        self.record = None
        self.artist = None
        self.frame_i = 0
        self.playing = False
        self._job = None
        self._closing = False

        root.title("ASVOceanEnv 재생 뷰어")
        root.geometry("1180x790")
        self._build()

    # ------------------------------------------------------------- 레이아웃

    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)

        # 알고리즘과 시드를 따로 고른다. 하나로 합치면 6설정 x 15시드 = 90줄짜리
        # 드롭다운이 되어 쓸 수 없다.
        ttk.Label(top, text="알고리즘").pack(side=tk.LEFT)
        self.run_var = tk.StringVar()
        self.run_box = ttk.Combobox(top, textvariable=self.run_var, width=22,
                                    state="readonly", values=self._algo_labels())
        self.run_box.pack(side=tk.LEFT, padx=(6, 12))
        self.run_box.current(0)
        self.run_box.bind("<<ComboboxSelected>>", self._on_run_pick)
        if len(self._algo_labels()) == 1:
            self.run_box.state(["disabled"])

        ttk.Label(top, text="시드").pack(side=tk.LEFT)
        self.seed_var = tk.StringVar()
        self.seed_box = ttk.Combobox(top, textvariable=self.seed_var, width=9,
                                     state="readonly")
        self.seed_box.pack(side=tk.LEFT, padx=(6, 18))
        self.seed_box.bind("<<ComboboxSelected>>", self._on_seed_pick)
        self._sync_seed_box()

        ttk.Label(top, text="에피소드").pack(side=tk.LEFT)
        self.ep_var = tk.StringVar()
        self.ep_box = ttk.Combobox(top, textvariable=self.ep_var, width=34,
                                   state="readonly")
        self.ep_box.pack(side=tk.LEFT, padx=(6, 14))
        self.ep_box.bind("<<ComboboxSelected>>", self._on_pick)

        self.fail_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="실패한 것만", variable=self.fail_only,
                        command=self._refill).pack(side=tk.LEFT)

        self.summary = ttk.Label(top, text="")
        self.summary.pack(side=tk.RIGHT)

        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # 지도
        self.fig = Figure(figsize=(7.2, 6.4), dpi=100)
        self.fig.subplots_adjust(left=0.09, right=0.99, top=0.94, bottom=0.08)
        self.ax = self.fig.add_subplot(111)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 우측 패널
        side = ttk.Frame(body, padding=(10, 8), width=250)
        side.pack(side=tk.RIGHT, fill=tk.Y)
        side.pack_propagate(False)

        ttk.Label(side, text="상태", font=("", 11, "bold")).pack(anchor="w")
        self.status_rows: list[tuple[ttk.Label, ttk.Label]] = []
        grid = ttk.Frame(side)
        grid.pack(fill=tk.X, pady=(4, 12))
        for r in range(8):
            k = ttk.Label(grid, text="", width=11)
            v = ttk.Label(grid, text="", width=12, anchor="e")
            k.grid(row=r, column=0, sticky="w")
            v.grid(row=r, column=1, sticky="e")
            self.status_rows.append((k, v))

        ttk.Separator(side).pack(fill=tk.X, pady=4)
        ttk.Label(side, text="보상 분해", font=("", 11, "bold")).pack(anchor="w")
        self.bd_rows: list[tuple[ttk.Label, ttk.Label]] = []
        bgrid = ttk.Frame(side)
        bgrid.pack(fill=tk.X, pady=(4, 12))
        for r, key in enumerate(BREAKDOWN_KEYS):
            k = ttk.Label(bgrid, text=key, width=11)
            v = ttk.Label(bgrid, text="", width=12, anchor="e")
            k.grid(row=r, column=0, sticky="w")
            v.grid(row=r, column=1, sticky="e")
            self.bd_rows.append((k, v))

        ttk.Separator(side).pack(fill=tk.X, pady=4)
        self.meta_label = ttk.Label(side, text="", justify=tk.LEFT, wraplength=225)
        self.meta_label.pack(anchor="w", pady=(4, 0))

        # 하단 재생 컨트롤
        bottom = ttk.Frame(self.root, padding=(10, 8))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        ttk.Button(bottom, text="처음", width=6, command=self._to_start).pack(side=tk.LEFT)
        self.play_btn = ttk.Button(bottom, text="재생", width=6, command=self._toggle)
        self.play_btn.pack(side=tk.LEFT, padx=4)
        ttk.Button(bottom, text="끝", width=6, command=self._to_end).pack(side=tk.LEFT)

        ttk.Label(bottom, text="속도").pack(side=tk.LEFT, padx=(14, 4))
        self.speed_var = tk.StringVar(value="1.0x")
        ttk.Combobox(bottom, textvariable=self.speed_var, width=6, state="readonly",
                     values=[f"{s}x" for s in SPEEDS]).pack(side=tk.LEFT)

        self.pos_label = ttk.Label(bottom, text="0 / 0", width=13, anchor="e")
        self.pos_label.pack(side=tk.RIGHT)
        self.scale = ttk.Scale(bottom, from_=0, to=1, orient=tk.HORIZONTAL,
                               command=self._on_scrub)
        self.scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=12)

        self.root.bind("<space>", lambda _e: self._toggle())
        self.root.bind("<Left>", lambda _e: self._nudge(-1))
        self.root.bind("<Right>", lambda _e: self._nudge(+1))

        self._refill()

    # ------------------------------------------------------------- 에피소드

    def _run_parts(self, d: Path) -> tuple[str, int | None]:
        """기록 폴더 이름을 (알고리즘 라벨, 시드)로 나눈다.

        시드를 뺀 앞부분이 알고리즘 드롭다운의 항목이 되고, 시드는 별도 드롭다운으로
        간다. 학습 조건(이산·반복·정지제거·체크포인트)은 알고리즘 쪽에 남겨야 한다 —
        같은 알고리즘의 다른 조건이 한 항목으로 겹치면 고를 수가 없다.
        """
        try:
            entries = load_index(d)
            algo = (entries[0].get("algo") if entries else None) or ""
        except Exception:
            algo = ""
        parts = [(algo or d.name.split("_")[0]).upper()]
        if "discrete" in d.name:
            parts.append("이산")
        if (m := re.search(r"_rep(\d+)", d.name)):
            parts.append(f"반복{m.group(1)}")
        if "nostop" in d.name:
            parts.append("정지제거")
        if (m := re.search(r"_at(\d+)", d.name)):
            parts.append(f"@{int(m.group(1)) // 1000}k")
        seed = int(m.group(1)) if (m := re.search(r"_s(\d+)", d.name)) else None
        return " · ".join(parts), seed

    def _run_labels(self) -> list[str]:
        """폴더별 전체 이름. 예: `SARSA · 시드1`, `PPO 이산 · @300k · 시드0`."""
        labels = []
        for d in self.dirs:
            algo, seed = self._run_parts(d)
            labels.append(algo if seed is None else f"{algo} · 시드{seed}")
        return labels

    def _algo_labels(self) -> list[str]:
        """알고리즘 드롭다운 항목 — 중복을 없애고 폴더 순서를 유지한다."""
        seen, out = set(), []
        for d in self.dirs:
            algo, _ = self._run_parts(d)
            if algo not in seen:
                seen.add(algo)
                out.append(algo)
        return out

    def _seeds_of(self, algo: str) -> list[tuple[int | None, int]]:
        """알고리즘 라벨에 속한 (시드, self.dirs 인덱스) 목록. 시드 오름차순."""
        rows = [(self._run_parts(d)[1], i) for i, d in enumerate(self.dirs)
                if self._run_parts(d)[0] == algo]
        return sorted(rows, key=lambda r: (r[0] is None, r[0]))

    def _sync_seed_box(self) -> None:
        """현재 알고리즘에 있는 시드로 시드 드롭다운을 다시 채운다."""
        algo, seed = self._run_parts(self.dirs[self.run_i])
        rows = self._seeds_of(algo)
        self.seed_box["values"] = ["—" if s is None else f"시드 {s}" for s, _ in rows]
        pos = next((k for k, (s, _) in enumerate(rows) if s == seed), 0)
        self.seed_box.current(pos)
        self.seed_box.state(["!disabled"] if len(rows) > 1 else ["disabled"])

    def _visible(self) -> list[dict]:
        if self.fail_only.get():
            return [e for e in self.index if e["outcome"] != OUTCOME_SUCCESS]
        return list(self.index)

    def _refill(self, prefer_ep: int | None = None, prefer_t: int = 0) -> None:
        rows = self._visible()
        labels = [f"ep{e['ep']:03d} · {e['outcome']} · {e['steps']}스텝" for e in rows]
        self.ep_box["values"] = labels
        n_fail = sum(1 for e in self.index if e["outcome"] != OUTCOME_SUCCESS)
        self.summary.config(
            text=f"{self._run_labels()[self.run_i]}   전체 {len(self.index)}개 · 실패 {n_fail}개")
        if not rows:
            self.ep_var.set("")
            return

        # 알고리즘을 바꿔도 같은 에피소드를 계속 보게 한다 — 그래야 비교가 된다
        pos = next((i for i, e in enumerate(rows) if e["ep"] == prefer_ep), 0)
        self.ep_box.current(pos)
        self._load_episode(rows[pos]["ep"], start_t=prefer_t)

    def _on_pick(self, _event=None) -> None:
        rows = self._visible()
        i = self.ep_box.current()
        if 0 <= i < len(rows):
            self._load_episode(rows[i]["ep"])

    def _switch_run(self, i: int) -> None:
        """보고 있는 기록 폴더를 바꾼다. 에피소드와 재생 시점은 유지한다.

        에피소드 시드가 같게 기록되어 있으므로(recorder.record_runs), 같은 에피소드
        번호는 같은 출발점·목표·장애물을 뜻한다. 시점까지 유지해야 '같은 시각에 누가
        어디까지 갔는가'를 볼 수 있다.
        """
        if i == self.run_i or not (0 <= i < len(self.dirs)):
            return
        keep_ep, keep_t = self._current_ep, self.frame_i
        self._stop()
        self.run_i = i
        self.index = load_index(self.dirs[i])
        self._refill(prefer_ep=keep_ep, prefer_t=keep_t)

    def _on_run_pick(self, _event=None) -> None:
        """알고리즘 전환. 보던 시드를 그대로 쓸 수 있으면 유지한다."""
        algos = self._algo_labels()
        k = self.run_box.current()
        if not (0 <= k < len(algos)):
            return
        _, cur_seed = self._run_parts(self.dirs[self.run_i])
        rows = self._seeds_of(algos[k])
        target = next((i for s, i in rows if s == cur_seed), rows[0][1])
        self._switch_run(target)
        self._sync_seed_box()

    def _on_seed_pick(self, _event=None) -> None:
        """같은 알고리즘 안에서 학습 시드만 바꾼다."""
        algo, _ = self._run_parts(self.dirs[self.run_i])
        rows = self._seeds_of(algo)
        k = self.seed_box.current()
        if 0 <= k < len(rows):
            self._switch_run(rows[k][1])

    def _load_episode(self, ep: int, *, start_t: int = 0) -> None:
        self._stop()
        entry = next(e for e in self.index if e["ep"] == ep)
        self.record = load_episode(self.dirs[self.run_i] / entry["file"])
        self._current_ep = ep
        self.ax.clear()
        self.artist = MapArtist(self.ax, self.record)
        self.frame_i = 0
        self.scale.configure(to=max(len(self.record) - 1, 1))
        m = self.record.meta
        self.meta_label.config(
            text=(f"알고리즘 {m.get('algo', '?')}\n시드 {m.get('episode_seed', '?')}\n"
                  f"기후 {m.get('climate', '?')}\n결과 {m.get('outcome', '?')}\n"
                  f"누적보상 {m.get('total_reward', 0):+.1f}")
        )
        # 알고리즘마다 에피소드 길이가 달라 유지하려던 시점이 범위를 벗어날 수 있다
        self._show(min(start_t, len(self.record) - 1))

    # --------------------------------------------------------------- 재생

    def _show(self, t: int) -> None:
        if self._closing:
            return
        t = max(0, min(int(t), len(self.record) - 1))
        self.frame_i = t
        self.artist.update(t)
        for (kl, vl), (name, val) in zip(self.status_rows, status_lines(self.record, t)):
            kl.config(text=name)
            vl.config(text=val)
        bd = self.record.frame(t)["breakdown"]
        for (_kl, vl), key in zip(self.bd_rows, BREAKDOWN_KEYS):
            vl.config(text=f"{bd[key]:+.3f}")
        self.pos_label.config(text=f"{t + 1} / {len(self.record)}")
        if abs(self.scale.get() - t) > 0.5:
            self.scale.set(t)
        self.canvas.draw_idle()

    def _on_scrub(self, value) -> None:
        t = int(float(value))
        if t != self.frame_i:
            self._stop()
            self._show(t)

    def _nudge(self, delta: int) -> None:
        self._stop()
        self._show(self.frame_i + delta)

    def _to_start(self) -> None:
        self._stop()
        self._show(0)

    def _to_end(self) -> None:
        self._stop()
        self._show(len(self.record) - 1)

    def _toggle(self) -> None:
        if self.playing:
            self._stop()
        else:
            if self.frame_i >= len(self.record) - 1:
                self._show(0)
            self.playing = True
            self.play_btn.config(text="정지")
            self._tick()

    def _stop(self) -> None:
        self.playing = False
        self.play_btn.config(text="재생")
        if self._job is not None:
            self.root.after_cancel(self._job)
            self._job = None

    def close(self) -> None:
        """창을 닫기 전에 예약된 콜백을 먼저 정리한다.

        matplotlib의 draw_idle()은 Tk에 콜백을 예약해 두는데, 창이 파괴된 뒤에 그것이
        실행되면 `invalid command name ...idle_draw`가 뜬다. 재생 타이머와 예약된
        그리기를 모두 취소한 뒤 파괴한다.
        """
        self._closing = True
        self._stop()
        idle_id = getattr(self.canvas, "_idle_draw_id", None)
        if idle_id is not None:
            try:
                self.root.after_cancel(idle_id)
            except Exception:
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            # 위젯이 아직 realize되지 않은 채 닫히면 Tcl 명령 삭제가 실패한다.
            # 창을 내리는 마지막 동작이라 여기서 더 할 일이 없다.
            pass

    def _tick(self) -> None:
        if not self.playing:
            return
        if self.frame_i >= len(self.record) - 1:
            self._stop()
            return
        speed = float(self.speed_var.get().rstrip("x"))
        # 빠른 배속에서는 프레임을 건너뛴다 — 타이머 간격을 줄이면 Tk가 따라오지 못한다
        stride = max(1, int(speed))
        self._show(self.frame_i + stride)
        self._job = self.root.after(int(BASE_INTERVAL_MS / min(speed, 1.0)), self._tick)


def launch(record_dirs: str | Path | Sequence[str | Path]) -> None:
    """뷰어 창을 띄운다. 폴더를 여러 개 주면 알고리즘 드롭다운이 활성화된다."""
    matplotlib.use("TkAgg")
    root = tk.Tk()
    app = ReplayApp(root, record_dirs)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()
