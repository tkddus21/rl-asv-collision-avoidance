"""학습된 ASVOceanEnv 정책을 GUI로 재생한다.

정책을 굴리는 것(기록)과 보는 것(재생)이 분리되어 있다. 기록이 없으면 먼저 만들고,
있으면 바로 창을 띄운다. 이 구조 덕분에 실패한 에피소드를 되감아 볼 수 있다.

설정을 여러 개 주면 **같은 에피소드 시드**로 기록해서, 창에서 알고리즘만 바꿔가며
동일한 상황에서의 경로를 비교할 수 있다.

사용법:
    # 한 설정만
    python watch_gui.py --config configs/a2c_ocean_calm_600k.yaml --train-seed 0

    # 여러 알고리즘을 같은 시나리오로 비교
    python watch_gui.py --config configs/a2c_ocean_calm_600k.yaml \
                        configs/ppo_ocean_calm_600k.yaml \
                        configs/sarsa_ocean_calm_600k.yaml --train-seed 1

    # 비교 6종을 한꺼번에
    python watch_gui.py --compare --train-seed 1

    # 이미 기록해 둔 폴더 열기 (여러 개 가능)
    python watch_gui.py --records results/records/a2c_ocean_calm_600k_s1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.viz.record import INDEX_NAME
from src.viz.recorder import record_runs

DEFAULT_ROOT = Path("results/records")

# docs/experiments.md의 비교 집합. --compare가 이것을 쓴다.
COMPARISON_CONFIGS = [
    "configs/a2c_ocean_calm_600k.yaml",
    "configs/a2c_ocean_calm_discrete_600k.yaml",
    "configs/ppo_ocean_calm_600k.yaml",
    "configs/ppo_ocean_calm_discrete_600k.yaml",
    "configs/dqn_ocean_calm_600k.yaml",
    "configs/sarsa_ocean_calm_600k.yaml",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ASVOceanEnv 정책 재생 GUI")
    p.add_argument("--config", type=str, nargs="+", default=None,
                   help="YAML 설정 (여러 개 주면 같은 시드로 기록해 비교할 수 있다)")
    p.add_argument("--compare", action="store_true",
                   help="비교 실험 6종을 모두 기록해서 연다")
    p.add_argument("--records", type=str, nargs="+", default=None,
                   help="이미 기록된 폴더를 바로 연다")
    p.add_argument("--train-seed", type=int, default=None,
                   help="train.py --seed로 학습한 모델을 볼 때 그 값을 준다")
    p.add_argument("--at-step", type=int, default=None,
                   help="최종 모델 대신 해당 스텝의 체크포인트를 재생한다")
    p.add_argument("--episodes", type=int, default=8, help="기록할 에피소드 수")
    p.add_argument("--grid", type=int, default=16, help="해양 필드 표시 격자 크기")
    p.add_argument("--rerecord", action="store_true", help="기록이 있어도 다시 만든다")
    p.add_argument("--no-gui", action="store_true", help="기록만 하고 창은 띄우지 않는다")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configs = COMPARISON_CONFIGS if args.compare else args.config
    if args.records is None and not configs:
        raise SystemExit("--config, --compare, --records 중 하나는 필요합니다.")

    if args.records is not None:
        dirs = [Path(r) for r in args.records]
        for d in dirs:
            if not (d / INDEX_NAME).exists():
                raise SystemExit(f"{d}에 {INDEX_NAME}이 없습니다. --config로 먼저 기록하세요.")
    else:
        missing = [c for c in configs if not Path(c).exists()]
        if missing:
            raise SystemExit(f"설정 파일이 없습니다: {missing}")
        dirs = record_runs(configs, root=DEFAULT_ROOT, n_episodes=args.episodes,
                           train_seed=args.train_seed, at_step=args.at_step,
                           grid_n=args.grid, rerecord=args.rerecord)

    if len(dirs) > 1:
        print(f"\n{len(dirs)}개 실행을 같은 에피소드 시드로 비교합니다:")
        for d in dirs:
            print(f"  · {d.name}")

    if args.no_gui:
        return

    from src.viz.app import launch

    launch(dirs)


if __name__ == "__main__":
    main()
