"""평가 지표 검증 — 특히 안전성 비교에 쓰이는 실패 유형 분리."""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from src.evaluate import _METRICS_FIELDS, append_metrics_csv, evaluate
from src.utils import make_env


class _StubEnv:
    """지정한 종료 유형을 순서대로 재생하는 최소 환경 스텁."""

    def __init__(self, outcomes):
        from gymnasium import spaces

        self.outcomes = outcomes
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self._i = -1

    def reset(self, **_):
        self._i += 1
        return np.zeros(2, dtype=np.float32), {}

    def step(self, _action):
        kind = self.outcomes[self._i]
        info = {
            "reached_goal": kind == "goal",
            "collision": kind in ("ship", "ground"),
            "grounded": kind == "ground",
            "min_obstacle_distance": 50.0,
            "step_count": 1,
        }
        return np.zeros(2, dtype=np.float32), -1.0, True, False, info


class _StubModel:
    def predict(self, _obs, deterministic=True):
        return 0, None


def _run(outcomes):
    return evaluate(_StubModel(), _StubEnv(outcomes), len(outcomes))


def test_avg_steps_counts_environment_steps_not_decisions():
    """행동 반복을 쓰면 env.step() 호출 수(결정)와 환경 스텝이 달라진다.

    지표가 결정 횟수를 세면 조건 간 avg_steps 비교가 5배 어긋나고, GUI 기록
    (환경 스텝 기준)과도 맞지 않는다.
    """
    from src.utils import make_env

    env_cfg = {
        "type": "ocean", "world_size_m": 400.0, "max_episode_time_s": 40,
        "physics_substeps": 1, "ocean_field": {"resolution": 8},
        "climate": {"mode": "fixed", "fixed_regime": "calm"},
        "traffic": {"n_dynamic_ships": 1}, "hazards": {"n_static": 1},
        "discretize": {},
    }

    class Go:
        def predict(self, _obs, deterministic=True):
            return np.int64(20), None      # 전타 우현 · 전속

    plain = evaluate(Go(), make_env(env_cfg), 2)
    rep = evaluate(Go(), make_env({**env_cfg, "action_repeat": 5}), 2)
    # 같은 정책·같은 제한시간이므로 환경 스텝 수는 비슷해야 한다.
    # 결정 횟수를 셌다면 rep 쪽이 약 1/5로 나온다.
    assert rep["avg_steps"] > plain["avg_steps"] / 2, (
        f"결정 횟수를 센 것으로 보인다: 반복 {rep['avg_steps']} vs 기본 {plain['avg_steps']}"
    )


def test_schema_separates_failure_modes():
    for field in ("collision_rate", "ship_collision_rate", "grounding_rate"):
        assert field in _METRICS_FIELDS


def test_ship_collision_and_grounding_are_reported_separately():
    """ocean 환경은 info['collision']에 좌초를 합산하므로 분리 집계가 필요하다.

    합산만 보면 '타선박을 잘 피했는가'와 '해역을 벗어나지 않았는가'를 구분할 수 없어
    안전성 비교(SARSA가 DQN보다 신중한가)의 결론이 흐려진다.
    """
    m = _run(["ship", "ship", "ground", "goal", "goal"])
    assert m["collision_rate"] == pytest.approx(0.6)        # 합산 (기존 스키마 호환)
    assert m["ship_collision_rate"] == pytest.approx(0.4)
    assert m["grounding_rate"] == pytest.approx(0.2)
    assert m["success_rate"] == pytest.approx(0.4)


def test_components_sum_to_total_collision_rate():
    m = _run(["ship", "ground", "ground", "goal"])
    assert m["ship_collision_rate"] + m["grounding_rate"] == pytest.approx(m["collision_rate"])


def test_all_grounding_is_not_counted_as_ship_collision():
    m = _run(["ground", "ground"])
    assert m["grounding_rate"] == pytest.approx(1.0)
    assert m["ship_collision_rate"] == pytest.approx(0.0)


def test_clean_run_reports_zero_failures():
    m = _run(["goal", "goal", "goal"])
    assert m["success_rate"] == pytest.approx(1.0)
    assert m["collision_rate"] == 0.0
    assert m["ship_collision_rate"] == 0.0
    assert m["grounding_rate"] == 0.0


def _row(name: str) -> dict:
    row = {f: 0.0 for f in _METRICS_FIELDS}
    row.update(timestamp="2026-01-01T00:00:00+00:00", run_name=name, algo="ppo", seed=0)
    return row


def test_append_preserves_existing_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    for i in range(3):
        append_metrics_csv(path, _row(f"run_{i}"))
    names = [line.split(",")[1] for line in path.read_text(encoding="utf-8").splitlines()[1:]]
    assert names == ["run_0", "run_1", "run_2"]


def test_concurrent_appends_do_not_lose_rows(tmp_path):
    """run_comparison.ps1 -Parallel N에서 평가 프로세스가 동시에 CSV를 갱신한다.

    append_metrics_csv는 스키마가 다를 때 파일 전체를 읽고-고쳐-쓰므로, 락이 없으면
    동시 기록이 서로를 덮어써 행이 통째로 사라진다. 실제 별도 프로세스를 띄워
    (스레드가 아니라) 프로세스 간 락이 동작하는지 확인한다.
    """
    n_procs = 6
    path = tmp_path / "metrics.csv"
    repo_root = Path(__file__).resolve().parent.parent

    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(repo_root)!r})
        from pathlib import Path
        from src.evaluate import _METRICS_FIELDS, append_metrics_csv

        tag = sys.argv[1]
        row = {{f: 0.0 for f in _METRICS_FIELDS}}
        row.update(timestamp="2026-01-01T00:00:00+00:00", run_name=tag, algo="ppo", seed=0)
        append_metrics_csv(Path({str(path)!r}), row)
    """)
    script_path = tmp_path / "writer.py"
    script_path.write_text(script, encoding="utf-8")

    procs = [subprocess.Popen([sys.executable, str(script_path), f"run_{i}"])
             for i in range(n_procs)]
    for p in procs:
        assert p.wait(timeout=120) == 0, "기록 프로세스가 실패했습니다"

    lines = path.read_text(encoding="utf-8").splitlines()
    header, rows = lines[0], lines[1:]
    assert header.split(",") == _METRICS_FIELDS, "헤더가 손상됐습니다"
    assert len(rows) == n_procs, f"행이 유실됐습니다: {len(rows)}/{n_procs}"
    assert {r.split(",")[1] for r in rows} == {f"run_{i}" for i in range(n_procs)}


def test_lock_file_does_not_pollute_the_csv(tmp_path):
    path = tmp_path / "metrics.csv"
    append_metrics_csv(path, _row("run_0"))
    assert (tmp_path / "metrics.csv.lock").exists(), "락 파일이 CSV와 분리돼야 한다"
    assert path.read_text(encoding="utf-8").splitlines()[0].startswith("timestamp")


def test_monitor_csv_is_written_for_learning_curves(tmp_path):
    """다중 시드 학습 곡선을 집계하려면 에피소드별 기록이 파일로 남아야 한다."""
    from stable_baselines3.common.monitor import Monitor

    from src.utils import make_env

    log_dir = tmp_path / "run"
    log_dir.mkdir()
    env = Monitor(
        make_env({
            "type": "ocean", "world_size_m": 400.0, "max_episode_time_s": 20,
            "physics_substeps": 1, "ocean_field": {"resolution": 8},
            "climate": {"mode": "fixed", "fixed_regime": "calm"}, "discretize": {},
        }),
        filename=str(log_dir / "monitor"),
    )
    env.reset(seed=0)
    for _ in range(60):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    env.close()

    files = list(log_dir.glob("*monitor.csv"))
    assert files, "monitor CSV가 생성되지 않았습니다 (filename 미지정?)"
    lines = files[0].read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("r,l,t"), "에피소드 리턴/길이 헤더가 없습니다"
    assert len(lines) > 2, "기록된 에피소드가 없습니다"


# ── 공통난수(에피소드 시드 고정) ────────────────────────────────────────────
#
# 환경 난수 스트림은 step() 중에도 소비되므로(해양장 갱신·타선박 거동), 에피소드마다
# seed를 주지 않으면 정책이 소비한 난수량에 따라 두 번째 에피소드부터 서로 다른 문제를
# 풀게 된다. 그러면 "같은 학습 시드로 짝지었다"고 해도 평가 문제집이 달라서 짝지은
# 차이에 평가표본 잡음이 통째로 섞인다. 아래 두 테스트가 그 회귀를 막는다.

_CRN_ENV = {
    "type": "ocean", "world_size_m": 400.0, "max_episode_time_s": 20,
    "physics_substeps": 1, "ocean_field": {"resolution": 8},
    "climate": {"mode": "fixed", "fixed_regime": "calm"},
    "traffic": {"n_dynamic_ships": 1}, "hazards": {"n_static": 1},
    "discretize": {},
}


class _Fixed:
    """항상 같은 행동을 내는 정책. 행동이 다르면 에피소드 길이가 달라진다."""

    def __init__(self, action):
        self._a = action

    def predict(self, _obs, deterministic=True):
        return self._a, None


def _episode_setups(action, n=4):
    """평가와 같은 방식으로 굴리면서 각 에피소드의 출발점·목표를 기록한다."""
    env = make_env(_CRN_ENV)
    env.reset(seed=0)
    setups = []
    for ep_seed in range(n):
        _, info = env.reset(seed=ep_seed)
        setups.append((tuple(np.round(info["agent_pos"], 3)),
                       tuple(np.round(info["goal_pos"], 3))))
        done = False
        while not done:
            _, _, term, trunc, _ = env.step(action)
            done = term or trunc
    env.close()
    return setups


def test_fixed_episode_seeds_give_every_policy_the_same_problems():
    """행동이 달라 에피소드 길이가 달라져도 같은 문제집이어야 한다."""
    assert _episode_setups(10) == _episode_setups(4)


def test_evaluate_defaults_to_fixed_episode_seeds():
    """evaluate()가 인자 없이도 공통난수를 쓰는지 — 기본값이 핵심이다."""
    a = evaluate(_Fixed(10), make_env(_CRN_ENV), 3)
    b = evaluate(_Fixed(10), make_env(_CRN_ENV), 3)
    assert a == b, "같은 정책을 두 번 평가했는데 결과가 다르다"

    explicit = evaluate(_Fixed(10), make_env(_CRN_ENV), 3, episode_seeds=[0, 1, 2])
    assert a == explicit, "기본값이 0..n-1 고정 시드가 아니다"

    shifted = evaluate(_Fixed(10), make_env(_CRN_ENV), 3, episode_seeds=[100, 101, 102])
    assert shifted.keys() == a.keys()


def test_evaluate_rejects_mismatched_seed_count():
    with pytest.raises(ValueError, match="episode_seeds"):
        evaluate(_Fixed(10), make_env(_CRN_ENV), 3, episode_seeds=[0, 1])


def test_metrics_schema_records_the_seeding_scheme():
    """빈 값(과거 기록)과 새 기록을 구분할 수 있어야 한다."""
    assert "eval_seeding" in _METRICS_FIELDS
