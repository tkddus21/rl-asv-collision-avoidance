"""에피소드 기록·재생 검증.

GUI 자체(Tkinter)는 헤드리스로 띄울 수 없지만, 그 아래 세 층은 전부 검증 가능하다.
    1. 환경이 내주는 스냅샷    — 형태와 부작용 없음
    2. 기록 파일              — 저장/로딩 왕복, 결말 판정, 필드 개수
    3. 그리기(MapArtist)      — Agg 백엔드로 단독 동작, 아티스트 누수 없음
"""
import matplotlib
matplotlib.use("Agg")

from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from src.viz.artist import MapArtist, status_lines
from src.viz.record import (BREAKDOWN_KEYS, OUTCOMES, EpisodeRecord,
                            classify_outcome, load_episode, load_index,
                            save_episode, write_index)
from src.viz.recorder import record_episode
from src.utils import make_env

ENV = {
    "type": "ocean", "world_size_m": 500.0, "max_episode_time_s": 40,
    "physics_substeps": 1, "ocean_field": {"resolution": 8, "update_interval_s": 10.0},
    "climate": {"mode": "fixed", "fixed_regime": "calm"},
    "traffic": {"n_dynamic_ships": 2}, "hazards": {"n_static": 1},
}


class _StubModel:
    """항상 전속 우현. 정책 학습과 무관하게 기록 경로만 시험한다."""

    def __init__(self, discrete=False):
        self.discrete = discrete

    def predict(self, _obs, deterministic=True):
        return (np.int64(13) if self.discrete else np.array([0.3, 1.0], np.float32)), None


# ------------------------------------------------------------- 환경 스냅샷

def test_state_snapshot_shapes():
    env = make_env(ENV)
    env.reset(seed=0)
    snap = env.unwrapped.state_snapshot()

    assert snap["own"].shape == (5,)
    assert snap["traffic"].shape == (2, 3)          # n_dynamic_ships=2, (x, y, heading)
    assert snap["goal"].shape == (2,)
    assert snap["hazards"].shape == (1, 2)
    assert snap["climate"] == "calm"
    env.close()


def test_state_snapshot_has_no_side_effect():
    """기록이 시뮬레이션을 바꾸면 안 된다 — 부르든 안 부르든 궤적이 같아야 한다.

    행동은 고정 시퀀스를 쓴다. action_space.sample()은 reset(seed=)로 시드가 고정되지
    않아(공간이 자체 RNG를 갖는다) 두 실행이 서로 다른 행동을 내게 된다.
    """
    plan = [np.array([np.sin(i * 0.4), 0.5 + 0.5 * np.cos(i * 0.3)], dtype=np.float32)
            for i in range(15)]

    def roll(call_snapshot):
        env = make_env(ENV)
        env.reset(seed=3)
        out = []
        for a in plan:
            if call_snapshot:
                env.unwrapped.state_snapshot()
                env.unwrapped.field_snapshot(8)
            obs, r, term, trunc, _ = env.step(a)
            out.append((obs.copy(), r))
            if term or trunc:
                break
        env.close()
        return out

    a, b = roll(False), roll(True)
    assert len(a) == len(b)
    for (o1, r1), (o2, r2) in zip(a, b):
        assert np.array_equal(o1, o2)
        assert r1 == r2


def test_field_snapshot_shapes():
    env = make_env(ENV)
    env.reset(seed=0)
    fs = env.unwrapped.field_snapshot(grid_n=12)
    assert fs["current"].shape == (12, 12, 2)
    assert fs["wind"].shape == (12, 12, 2)
    assert fs["wave"].shape == (12, 12)
    assert np.isfinite(fs["wave"]).all()
    env.close()


def test_field_snapshot_before_reset_raises():
    from src.envs.asv_ocean_env import ASVOceanEnv

    env = ASVOceanEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.field_snapshot()


# ----------------------------------------------------------------- 결말 판정

@pytest.mark.parametrize("info,trunc,expected", [
    ({"reached_goal": True, "collision": False, "grounded": False}, False, "성공"),
    ({"reached_goal": False, "collision": True, "grounded": True}, False, "좌초"),
    ({"reached_goal": False, "collision": True, "grounded": False}, False, "선박충돌"),
    ({"reached_goal": False, "collision": False, "grounded": False}, True, "시간초과"),
])
def test_classify_outcome(info, trunc, expected):
    assert classify_outcome(info, trunc) == expected
    assert expected in OUTCOMES


def test_grounding_takes_priority_over_collision():
    """ocean 환경은 info['collision']에 좌초를 합산한다 — 좌초를 먼저 봐야 한다."""
    info = {"reached_goal": False, "collision": True, "grounded": True}
    assert classify_outcome(info, False) == "좌초"


# ------------------------------------------------------------------- 기록

@pytest.fixture(scope="module")
def recorded():
    env = make_env(ENV)
    rec = record_episode(_StubModel(), env, episode_seed=5, grid_n=8,
                         extra_meta={"run_name": "test", "episode_index": 0})
    env.close()
    return rec


def test_record_lengths_are_consistent(recorded):
    t = len(recorded)
    assert t > 0
    for arr in (recorded.own, recorded.action, recorded.reward,
                recorded.breakdown, recorded.traffic, recorded.min_obstacle_distance):
        assert arr.shape[0] == t, "스텝 축 길이가 어긋나면 프레임과 지표가 밀린다"
    assert recorded.own.shape[1] == 5
    assert recorded.breakdown.shape[1] == len(BREAKDOWN_KEYS)
    # 프레임 수 = 환경 스텝 수 + 1 (프레임 0 = 출발 순간).
    # meta["steps"]는 evaluate.py의 avg_steps와 같은 뜻이라 환경 스텝으로 둔다.
    assert recorded.meta["steps"] == t - 1


def test_field_snapshot_count_matches_update_interval(recorded):
    """필드는 update_interval_s마다만 저장된다 — 매 스텝 저장하면 용량이 60배가 된다."""
    every = int(ENV["ocean_field"]["update_interval_s"] / 1.0)
    assert len(recorded.field_step) == (len(recorded) - 1) // every + 1
    assert np.all(np.diff(recorded.field_step) == every)


def test_field_index_picks_latest_snapshot_at_or_before_t(recorded):
    every = int(ENV["ocean_field"]["update_interval_s"] / 1.0)
    assert recorded.field_index(0) == 0
    assert recorded.field_index(every - 1) == 0
    assert recorded.field_index(every) == 1
    # 마지막 스텝을 넘겨도 범위를 벗어나지 않는다
    assert recorded.field_index(len(recorded) * 10) == len(recorded.field_step) - 1


def test_frame_zero_is_the_reset_state():
    """프레임 0은 '출발 순간'이어야 한다 — 행동을 취하기 전, 속도 0.

    이게 없으면 기록의 첫 점이 이미 한 번 움직인 뒤라 같은 시드라도 정책마다
    시작점이 달라 보이고, 정지 상태에서의 가속을 관찰할 수 없다.
    """
    env = make_env(ENV)
    env.reset(seed=3)
    truth = env.unwrapped.state_snapshot()["own"].copy()
    env.close()

    env = make_env(ENV)
    rec = record_episode(_StubModel(), env, episode_seed=3, grid_n=8)
    env.close()

    np.testing.assert_allclose(rec.own[0], truth, rtol=1e-6, atol=1e-6)
    assert rec.own[0, 3] == pytest.approx(0.0), "출발 속도는 0이어야 한다"
    assert rec.action[0].tolist() == [0.0, 0.0], "프레임 0에는 행동이 없다"
    assert rec.reward[0] == 0.0
    assert np.isfinite(rec.min_obstacle_distance[0]), "출발 시 안전여유가 계산되지 않았다"


def test_frame_zero_is_identical_across_policies():
    """같은 시드면 어떤 정책이든 같은 지점에서 출발해야 한다."""
    class Slow:
        def predict(self, _o, deterministic=True):
            return np.array([0.0, 0.3], np.float32), None

    starts = []
    for m in (_StubModel(), Slow()):
        env = make_env(ENV)
        starts.append(record_episode(m, env, episode_seed=5, grid_n=8).own[0])
        env.close()
    np.testing.assert_allclose(starts[0], starts[1], rtol=0, atol=0)


def test_discrete_action_is_decoded_through_wrapper_chain():
    """행동 반복이 이산화 위에 얹혀도 (러더, 스로틀)로 풀려야 한다.

    바깥 래퍼만 보면 이산화를 못 찾아 행동 인덱스가 그대로 기록되고,
    상태 패널이 IndexError로 죽는다.
    """
    class Idx:
        def predict(self, _o, deterministic=True):
            return np.int64(13), None

    env = make_env({**ENV, "discretize": {}, "action_repeat": 3})
    rec = record_episode(Idx(), env, episode_seed=0, grid_n=8)
    env.close()

    assert rec.action.shape[1] == 2, f"행동이 2차원이 아니다: {rec.action.shape}"
    # 인덱스는 러더 우선: rudder_idx = 13//3 = 4 -> 0.2, throttle_idx = 13%3 = 1 -> 0.5
    # 프레임 0은 행동 없음이므로 프레임 1부터 확인한다.
    assert rec.action[1].tolist() == pytest.approx([0.2, 0.5]), rec.action[1]


def test_action_repeat_is_recorded_at_env_step_resolution():
    """행동 반복 조건도 매 환경 스텝을 기록해야 다른 조건과 항적 해상도가 같다.

    래퍼를 통해 그대로 기록하면 한 프레임이 5스텝이 되어 GUI에서 나란히 볼 때
    선이 성기게 그려지고 '경과 시간'도 어긋난다.
    """
    plain = make_env(ENV)
    rep = make_env({**ENV, "action_repeat": 5})
    a = record_episode(_StubModel(), plain, episode_seed=3, grid_n=8)
    b = record_episode(_StubModel(), rep, episode_seed=3, grid_n=8)
    plain.close(); rep.close()

    assert len(a) == len(b), "환경 스텝 수가 같아야 한다"
    # 고정 행동을 쓰므로 궤적도 같아야 한다 (반복은 같은 행동의 연속일 뿐)
    np.testing.assert_allclose(a.own, b.own, rtol=1e-5, atol=1e-4)
    assert len(b.field_step) == len(a.field_step), "필드 스냅샷 주기가 어긋났다"


def test_min_obstacle_distance_is_finite(recorded):
    """장애물이 없을 때 inf가 그대로 남으면 그리기에서 축이 깨진다."""
    assert np.isfinite(recorded.min_obstacle_distance).all()


def test_save_load_roundtrip(recorded, tmp_path):
    path = save_episode(tmp_path / "ep000.npz", recorded)
    back = load_episode(path)

    for name in ("own", "action", "reward", "breakdown", "traffic",
                 "min_obstacle_distance", "field_step", "field_current",
                 "field_wind", "field_wave"):
        assert np.array_equal(getattr(recorded, name), getattr(back, name)), name
    assert back.meta == recorded.meta
    assert back.outcome in OUTCOMES


def test_meta_survives_json_roundtrip_with_korean(recorded, tmp_path):
    """결말 라벨이 한글이라 인코딩이 깨지면 필터가 조용히 실패한다."""
    path = save_episode(tmp_path / "ep000.npz", recorded)
    assert load_episode(path).meta["outcome"] == recorded.meta["outcome"]


def test_frame_returns_drawable_values(recorded):
    f = recorded.frame(min(3, len(recorded) - 1))
    assert f["own_xy"].shape == (2,)
    assert f["trail"].shape[1] == 2
    assert set(f["breakdown"]) == set(BREAKDOWN_KEYS)
    assert f["wave"].shape == (8, 8)
    assert np.isfinite(f["goal_distance"])


def test_frame_clamps_out_of_range_index(recorded):
    assert recorded.frame(-5)["t"] == 0
    assert recorded.frame(len(recorded) + 99)["t"] == len(recorded) - 1


def test_trail_grows_with_t(recorded):
    if len(recorded) < 3:
        pytest.skip("에피소드가 너무 짧다")
    assert len(recorded.frame(0)["trail"]) == 1
    assert len(recorded.frame(2)["trail"]) == 3


# --------------------------------------------------------------- index.json

def test_index_roundtrip_and_failure_filter(tmp_path):
    entries = [
        {"ep": 0, "file": "ep000.npz", "outcome": "성공", "steps": 100},
        {"ep": 1, "file": "ep001.npz", "outcome": "시간초과", "steps": 1800},
        {"ep": 2, "file": "ep002.npz", "outcome": "좌초", "steps": 400},
    ]
    write_index(tmp_path, entries)
    back = load_index(tmp_path)
    assert back == entries
    assert [e["ep"] for e in back if e["outcome"] != "성공"] == [1, 2]


def test_load_index_missing_gives_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="watch_gui.py"):
        load_index(tmp_path)


# ------------------------------------------------------------------- 그리기

def test_map_artist_updates_without_error(recorded):
    fig = Figure(figsize=(4, 4))
    ax = fig.add_subplot(111)
    artist = MapArtist(ax, recorded)
    for t in range(0, len(recorded), max(1, len(recorded) // 7)):
        artist.update(t)
    assert artist.trail.get_xdata().shape[0] > 0


def test_map_artist_does_not_leak_artists(recorded):
    """update()가 아티스트를 새로 만들면 스크럽할수록 느려진다."""
    fig = Figure(figsize=(4, 4))
    ax = fig.add_subplot(111)
    artist = MapArtist(ax, recorded)
    before = len(ax.collections) + len(ax.lines) + len(ax.images)
    for t in range(min(len(recorded), 30)):
        artist.update(t)
    after = len(ax.collections) + len(ax.lines) + len(ax.images)
    assert after == before, f"아티스트가 늘어났다: {before} -> {after}"


def test_status_lines_cover_the_panel(recorded):
    rows = status_lines(recorded, 0)
    assert len(rows) == 8              # app.py의 상태 패널이 8줄로 고정되어 있다
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in rows)


def test_app_module_imports():
    """Tk가 없는 환경에서도 임포트 자체는 되어야 한다 (창은 launch()에서만 뜬다)."""
    pytest.importorskip("tkinter")
    import src.viz.app as app

    assert hasattr(app, "launch") and hasattr(app, "ReplayApp")


def _tk_root():
    """디스플레이가 없으면 건너뛴다 (헤드리스 CI 대비)."""
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except Exception as exc:                       # pragma: no cover - 환경 의존
        pytest.skip(f"Tk 창을 만들 수 없습니다: {exc}")
    root.withdraw()
    return root


@pytest.fixture
def record_dir(recorded, tmp_path):
    from src.viz.record import write_index

    save_episode(tmp_path / "ep000.npz", recorded)
    write_index(tmp_path, [{"ep": 0, "file": "ep000.npz", "seed": 5,
                            "outcome": recorded.meta["outcome"],
                            "steps": recorded.meta["steps"], "total_reward": 0.0}])
    return tmp_path


def _two_run_dirs(recorded, tmp_path):
    """같은 에피소드 번호를 가진 기록 폴더 2개 (알고리즘 전환 시험용)."""
    from src.viz.record import write_index

    dirs = []
    for name, algo, steps in (("run_a", "a2c", 120), ("run_b", "sarsa", 40)):
        d = tmp_path / name
        d.mkdir()
        # 길이가 다른 기록을 만들어 '시점 유지'가 범위를 벗어나는 경우까지 시험한다
        rec = EpisodeRecord(
            own=recorded.own[:steps], action=recorded.action[:steps],
            reward=recorded.reward[:steps], breakdown=recorded.breakdown[:steps],
            traffic=recorded.traffic[:steps],
            min_obstacle_distance=recorded.min_obstacle_distance[:steps],
            field_step=recorded.field_step[:1], field_current=recorded.field_current[:1],
            field_wind=recorded.field_wind[:1], field_wave=recorded.field_wave[:1],
            meta={**recorded.meta, "algo": algo, "steps": steps},
        )
        save_episode(d / "ep000.npz", rec)
        save_episode(d / "ep001.npz", rec)
        write_index(d, [{"ep": i, "file": f"ep{i:03d}.npz", "seed": i, "algo": algo,
                         "outcome": "성공" if i == 0 else "시간초과", "steps": steps,
                         "total_reward": 0.0} for i in range(2)])
        dirs.append(d)
    return dirs


def test_record_runs_rerecords_when_existing_seeds_differ(tmp_path, monkeypatch):
    """시드가 다른 기존 기록을 재사용하면 서로 다른 시나리오를 비교하게 된다.

    이 검사가 없으면 '알고리즘만 바꿔 같은 상황을 비교한다'는 전제가 조용히 깨진다.
    """
    from src.viz import recorder
    from src.viz.record import write_index

    calls = []

    def fake_record_episodes(cfg_path, *, out_dir, episode_seeds=None, **_kw):
        calls.append(list(episode_seeds))
        write_index(out_dir, [{"ep": i, "file": f"ep{i:03d}.npz", "seed": s,
                               "outcome": "성공", "steps": 10} for i, s in enumerate(episode_seeds)])
        return Path(out_dir)

    monkeypatch.setattr(recorder, "record_episodes", fake_record_episodes)
    monkeypatch.setattr(recorder, "load_config", lambda _p: {"algo": "ppo"})
    monkeypatch.setattr(recorder, "resolve_run",
                        lambda *_a, **_k: (0, "run", Path("m.zip"), Path("l")))

    cfg = ["dummy.yaml"]
    recorder.record_runs(cfg, root=tmp_path, n_episodes=3, progress=False)
    assert calls == [[0, 1, 2]]

    # 같은 시드 요청 -> 재사용 (기록 호출 없음)
    recorder.record_runs(cfg, root=tmp_path, n_episodes=3, progress=False)
    assert len(calls) == 1, "시드가 같으면 다시 기록할 이유가 없다"

    # 다른 시드 요청 -> 다시 기록
    write_index(tmp_path / "run", [{"ep": 0, "file": "ep000.npz", "seed": 99,
                                    "outcome": "성공", "steps": 10}])
    recorder.record_runs(cfg, root=tmp_path, n_episodes=3, progress=False)
    assert len(calls) == 2, "시드가 다른데 재사용하면 비교가 오염된다"


def _fake_run_dir(root, name, seeds):
    from src.viz.record import write_index

    d = root / name
    d.mkdir()
    write_index(d, [{"ep": i, "file": f"ep{i:03d}.npz", "seed": s,
                     "outcome": "성공", "steps": 10} for i, s in enumerate(seeds)])
    return d


def test_records_parent_dir_expands_to_all_runs(tmp_path):
    """폴더를 하나만 주면 알고리즘 드롭다운이 비활성화된다.

    상위 폴더를 통째로 열었을 때 하위 기록이 모두 잡혀야 여러 알고리즘을 비교할 수 있다.
    """
    import watch_gui

    for n in ("runB", "runA"):
        _fake_run_dir(tmp_path, n, [0, 1])
    dirs = watch_gui.resolve_record_dirs([str(tmp_path)])
    assert [d.name for d in dirs] == ["runA", "runB"], "이름 순으로 정렬되어야 한다"


def test_records_accepts_a_single_run_dir(tmp_path):
    import watch_gui

    d = _fake_run_dir(tmp_path, "runA", [0, 1])
    assert watch_gui.resolve_record_dirs([str(d)]) == [d]


def test_records_deduplicates_overlapping_paths(tmp_path):
    """상위 폴더와 그 하위를 함께 주면 드롭다운에 같은 실행이 두 번 뜬다."""
    import watch_gui

    d = _fake_run_dir(tmp_path, "runA", [0, 1])
    dirs = watch_gui.resolve_record_dirs([str(tmp_path), str(d)])
    assert len(dirs) == 1


def test_records_without_index_gives_actionable_error(tmp_path):
    import watch_gui

    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="--compare"):
        watch_gui.resolve_record_dirs([str(tmp_path / "empty")])


def test_seed_alignment_accepts_prefix_match(tmp_path, capsys):
    """길이가 달라도 앞부분 시드가 같으면 그 구간은 같은 상황이다."""
    import watch_gui

    a = _fake_run_dir(tmp_path, "runA", [0, 1, 2])
    b = _fake_run_dir(tmp_path, "runB", [0, 1, 2, 3, 4])
    watch_gui.report_seed_alignment([a, b])
    out = capsys.readouterr().out
    assert "직접 비교됩니다" in out and "⚠️" not in out


def test_seed_alignment_warns_when_seeds_differ(tmp_path, capsys):
    """시드가 다른 기록을 섞으면 서로 다른 문제를 나란히 놓게 된다 — 조용히 넘어가면 안 된다."""
    import watch_gui

    a = _fake_run_dir(tmp_path, "runA", [0, 1, 2])
    b = _fake_run_dir(tmp_path, "runB", [7, 8, 9])
    watch_gui.report_seed_alignment([a, b])
    out = capsys.readouterr().out
    assert "⚠️" in out and "직접 비교할 수 없습니다" in out


def test_run_labels_are_short_and_distinct(recorded, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.app import ReplayApp

    dirs = _two_run_dirs(recorded, tmp_path)
    root = _tk_root()
    app = ReplayApp(root, dirs)
    root.update()               # 실사용처럼 위젯을 realize한 뒤 닫는다
    labels = app._run_labels()
    assert labels == ["A2C", "SARSA"], labels
    app.close()


def test_run_labels_distinguish_control_conditions(recorded, tmp_path):
    """같은 알고리즘의 조건별 기록이 드롭다운에서 같은 이름으로 겹치면 안 된다."""
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.app import ReplayApp
    from src.viz.record import write_index

    names = ["sarsa_ocean_calm_600k_s1", "sarsa_ocean_calm_600k_rep5_s1",
             "sarsa_ocean_calm_600k_nostop_s1"]
    dirs = []
    for n in names:
        d = tmp_path / n
        d.mkdir()
        save_episode(d / "ep000.npz", recorded)
        write_index(d, [{"ep": 0, "file": "ep000.npz", "seed": 0, "algo": "sarsa",
                         "outcome": "성공", "steps": 10, "total_reward": 0.0}])
        dirs.append(d)

    root = _tk_root()
    app = ReplayApp(root, dirs)
    root.update()
    labels = app._run_labels()
    assert len(set(labels)) == 3, f"라벨이 겹친다: {labels}"
    assert labels == ["SARSA · 시드1", "SARSA · 반복5 · 시드1", "SARSA · 정지제거 · 시드1"], labels
    app.close()


def test_switching_algorithm_keeps_episode_and_frame(recorded, tmp_path):
    """알고리즘을 바꿔도 같은 에피소드·같은 시점을 유지해야 비교가 된다."""
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.app import ReplayApp

    dirs = _two_run_dirs(recorded, tmp_path)
    root = _tk_root()
    app = ReplayApp(root, dirs)
    root.update()

    app.ep_box.current(1)              # ep001로 이동
    app._on_pick()
    app._show(30)
    assert app._current_ep == 1 and app.frame_i == 30

    app.run_box.current(1)             # 알고리즘 전환
    app._on_run_pick()
    assert app.run_i == 1
    assert app._current_ep == 1, "에피소드가 유지되지 않으면 다른 시나리오를 보게 된다"
    assert app.frame_i == 30
    assert app.record.meta["algo"] == "sarsa"
    app.close()


def test_switching_to_shorter_episode_clamps_frame(recorded, tmp_path):
    """길이가 다른 기록으로 넘어갈 때 시점이 범위를 벗어나면 안 된다."""
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.app import ReplayApp

    dirs = _two_run_dirs(recorded, tmp_path)      # 120스텝 -> 40스텝
    root = _tk_root()
    app = ReplayApp(root, dirs)
    root.update()
    app._show(100)
    app.run_box.current(1)
    app._on_run_pick()
    assert app.frame_i == len(app.record) - 1 == 39
    app.close()


def test_single_dir_disables_the_algorithm_selector(record_dir):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.app import ReplayApp

    root = _tk_root()
    app = ReplayApp(root, record_dir)
    root.update()
    assert "disabled" in app.run_box.state()
    app.close()


def test_app_closes_cleanly_while_playing(record_dir):
    """재생 중에 창을 닫아도 조용히 끝나야 한다.

    matplotlib의 draw_idle()이 Tk에 예약한 콜백이 창 파괴 뒤 실행되면
    'invalid command name ...idle_draw'가 뜬다. close()가 그것을 취소하는지 확인한다.
    """
    import matplotlib
    matplotlib.use("Agg")            # 실제 창은 띄우지 않는다
    from src.viz.app import ReplayApp

    root = _tk_root()
    app = ReplayApp(root, record_dir)
    app._toggle()                    # 재생 시작
    root.update()
    app.close()                      # X 버튼과 같은 경로
    assert app._closing is True


# ── 알고리즘 · 시드 두 단계 선택 ─────────────────────────────────────────────
#
# 6설정 x 15시드 = 90개 기록을 한 드롭다운에 넣으면 고를 수가 없다. 알고리즘과 시드를
# 나눠 고르되, 학습 조건(이산·반복·정지제거·체크포인트)은 알고리즘 쪽에 남아야 한다.

def _seeded_dirs(recorded, tmp_path, names):
    from src.viz.record import write_index

    dirs = []
    for n in names:
        d = tmp_path / n
        d.mkdir()
        save_episode(d / "ep000.npz", recorded)
        save_episode(d / "ep001.npz", recorded)
        algo = n.split("_")[0]
        write_index(d, [{"ep": i, "file": f"ep{i:03d}.npz", "seed": i, "algo": algo,
                         "outcome": "성공", "steps": recorded.meta["steps"],
                         "total_reward": 0.0} for i in range(2)])
        dirs.append(d)
    return dirs


def _app(dirs):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.app import ReplayApp

    root = _tk_root()
    app = ReplayApp(root, dirs)
    root.update()
    return app



def test_algorithm_dropdown_deduplicates_seeds(recorded, tmp_path):
    """시드가 15개여도 알고리즘 항목은 설정 수만큼만 있어야 한다."""
    names = [f"dqn_ocean_calm_600k_s{s}" for s in range(15)] + \
            [f"a2c_ocean_calm_600k_s{s}" for s in range(15)]
    app = _app(_seeded_dirs(recorded, tmp_path, names))
    assert app._algo_labels() == ["DQN", "A2C"], app._algo_labels()
    assert list(app.run_box["values"]) == ["DQN", "A2C"]
    assert len(app.seed_box["values"]) == 15, "시드 15개가 모두 보여야 한다"
    assert app.seed_box["values"][0] == "시드 0"
    app.close()


def test_switching_seed_keeps_episode_and_frame(recorded, tmp_path):
    """시드만 바꿔도 같은 에피소드·같은 시점을 봐야 비교가 된다."""
    names = ["dqn_ocean_calm_600k_s0", "dqn_ocean_calm_600k_s7"]
    app = _app(_seeded_dirs(recorded, tmp_path, names))
    app.ep_box.current(1)
    app._on_pick()
    app._show(5)
    assert app._current_ep == 1 and app.frame_i == 5

    app.seed_box.current(1)
    app._on_seed_pick()
    assert app.run_i == 1, "시드 7 기록으로 넘어가야 한다"
    assert app._current_ep == 1 and app.frame_i == 5
    app.close()


def test_switching_algorithm_keeps_the_seed_when_available(recorded, tmp_path):
    """알고리즘을 바꿔도 보던 시드를 유지해야 한다 — 시드가 달라지면 비교가 흐려진다."""
    names = ["dqn_ocean_calm_600k_s0", "dqn_ocean_calm_600k_s3",
             "a2c_ocean_calm_600k_s0", "a2c_ocean_calm_600k_s3"]
    app = _app(_seeded_dirs(recorded, tmp_path, names))
    app.seed_box.current(1)           # DQN 시드3
    app._on_seed_pick()
    assert app.run_i == 1

    app.run_box.current(1)            # A2C로 전환
    app._on_run_pick()
    assert app.dirs[app.run_i].name == "a2c_ocean_calm_600k_s3", app.dirs[app.run_i].name
    assert app.seed_box.get() == "시드 3"
    app.close()


def test_switching_algorithm_falls_back_when_seed_missing(recorded, tmp_path):
    """상대 알고리즘에 그 시드가 없으면 첫 시드로 떨어지되 예외가 없어야 한다."""
    names = ["dqn_ocean_calm_600k_s9", "a2c_ocean_calm_600k_s0"]
    app = _app(_seeded_dirs(recorded, tmp_path, names))
    app.run_box.current(1)
    app._on_run_pick()
    assert app.dirs[app.run_i].name == "a2c_ocean_calm_600k_s0"
    assert app.seed_box.get() == "시드 0"
    app.close()


def test_control_conditions_stay_separate_algorithms(recorded, tmp_path):
    """정지제거·반복 조건이 같은 알고리즘 항목으로 합쳐지면 고를 수 없다."""
    names = ["sarsa_ocean_calm_600k_s1", "sarsa_ocean_calm_600k_rep5_s1",
             "sarsa_ocean_calm_600k_nostop_s1"]
    app = _app(_seeded_dirs(recorded, tmp_path, names))
    assert app._algo_labels() == ["SARSA", "SARSA · 반복5", "SARSA · 정지제거"]
    app.close()


def test_seed_selector_disabled_with_a_single_seed(recorded, tmp_path):
    names = ["dqn_ocean_calm_600k_s0", "a2c_ocean_calm_600k_s0"]
    app = _app(_seeded_dirs(recorded, tmp_path, names))
    assert "disabled" in app.seed_box.state(), "시드가 하나뿐이면 비활성이어야 한다"
    assert "disabled" not in app.run_box.state()
    app.close()
