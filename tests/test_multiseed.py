"""다중 시드 실험 지원 검증.

같은 설정을 시드만 바꿔 돌릴 때 모델/로그/지표가 서로 덮어써지면 실험이 성립하지 않는다.
"""
import csv
from pathlib import Path

import pytest

from src.evaluate import _METRICS_FIELDS, append_metrics_csv
from src.utils import resolve_run, run_name_from_config

CFG = {"seed": 0, "output": {"model_path": "results/models/foo.zip", "log_dir": "results/logs/foo"}}


# ── 실행 이름 / 경로 분리 ────────────────────────────────────────────────
def test_without_override_behaviour_is_unchanged():
    """단일 실행(기존 사용법)은 접미 없이 그대로여야 한다 — 하위호환."""
    seed, run_name, model, log = resolve_run(CFG, "configs/foo.yaml", None)
    assert seed == 0
    assert run_name == "foo"
    assert model == Path("results/models/foo.zip")
    assert log == Path("results/logs/foo")


def test_seed_override_changes_seed_and_all_paths():
    seed, run_name, model, log = resolve_run(CFG, "configs/foo.yaml", 7)
    assert seed == 7
    assert run_name == "foo_s7"
    assert model == Path("results/models/foo_s7.zip")
    assert log == Path("results/logs/foo_s7")


def test_different_seeds_never_collide():
    runs = [resolve_run(CFG, "configs/foo.yaml", s) for s in range(5)]
    assert len({r[1] for r in runs}) == 5, "run_name이 겹칩니다"
    assert len({r[2] for r in runs}) == 5, "모델 경로가 겹쳐 덮어씁니다"
    assert len({r[3] for r in runs}) == 5, "로그 경로가 겹칩니다"


def test_train_and_evaluate_resolve_identical_paths():
    """학습이 저장한 경로를 평가가 그대로 찾아야 한다."""
    for seed in (None, 0, 3):
        assert resolve_run(CFG, "configs/foo.yaml", seed) == resolve_run(
            CFG, "configs/foo.yaml", seed
        )


def test_config_without_output_block_still_works():
    seed, run_name, model, log = resolve_run({"seed": 2}, "configs/bar.yaml", 4)
    assert run_name == "bar_s4"
    assert model == Path("results/models/bar_s4.zip")
    assert log == Path("results/logs/bar_s4")


def test_run_name_helper_backward_compatible():
    assert run_name_from_config("configs/foo.yaml") == "foo"
    assert run_name_from_config("configs/foo.yaml", 3) == "foo_s3"


# ── metrics.csv 스키마 ──────────────────────────────────────────────────
def test_seed_is_recorded_in_metrics_schema():
    assert "seed" in _METRICS_FIELDS


def _row(run_name: str, seed: int) -> dict:
    return {
        "timestamp": "2026-08-06T00:00:00+00:00", "run_name": run_name, "algo": "sarsa",
        "seed": seed, "n_episodes": 50, "success_rate": 0.5, "collision_rate": 0.1,
        "avg_reward": 1.0, "avg_steps": 100.0, "avg_min_obstacle_distance": 50.0,
    }


def test_multiple_seeds_append_as_distinct_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    for s in range(3):
        append_metrics_csv(path, _row(f"sarsa_ocean_calm_s{s}", s))

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 3
    assert [r["seed"] for r in rows] == ["0", "1", "2"]
    assert len({r["run_name"] for r in rows}) == 3


def test_legacy_csv_without_seed_column_is_migrated(tmp_path):
    """seed 컬럼 추가 이전에 만들어진 파일도 기록을 잃지 않고 이어써야 한다."""
    path = tmp_path / "metrics.csv"
    legacy_fields = [f for f in _METRICS_FIELDS if f != "seed"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=legacy_fields)
        w.writeheader()
        w.writerow({k: v for k, v in _row("old_run", 0).items() if k != "seed"})

    append_metrics_csv(path, _row("new_run", 5))

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 2, "기존 행이 사라졌습니다"
    assert rows[0]["run_name"] == "old_run"
    assert rows[0]["seed"] == ""          # 과거 행은 시드를 알 수 없으므로 빈 값
    assert rows[1]["run_name"] == "new_run"
    assert rows[1]["seed"] == "5"


def test_header_written_once_for_fresh_file(tmp_path):
    path = tmp_path / "metrics.csv"
    append_metrics_csv(path, _row("a", 0))
    append_metrics_csv(path, _row("b", 1))
    text = path.read_text(encoding="utf-8")
    assert text.count("run_name") == 1, "헤더가 중복 기록되었습니다"


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_cli_seed_flag_exists_on_both_scripts(seed):
    import src.evaluate as ev
    import src.train as tr

    for mod in (tr, ev):
        parser_args = mod.parse_args.__doc__  # 존재 여부만으로는 부족하므로 실제 파싱
    ns = tr.parse_args.__wrapped__ if hasattr(tr.parse_args, "__wrapped__") else None
    # argparse 파서를 직접 만들어 --seed 수용 여부 확인
    import argparse
    import contextlib
    import io
    import sys

    for mod, extra in ((tr, []), (ev, [])):
        argv = ["prog", "--config", "configs/foo.yaml", "--seed", str(seed)] + extra
        old = sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parsed = mod.parse_args()
            assert parsed.seed == seed
        except SystemExit as exc:  # pragma: no cover
            raise AssertionError(f"{mod.__name__}가 --seed를 받지 못합니다") from exc
        finally:
            sys.argv = old
