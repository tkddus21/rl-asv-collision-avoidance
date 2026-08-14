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

from src.viz.record import INDEX_NAME, load_index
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


def resolve_record_dirs(paths: list[str]) -> list[Path]:
    """`--records`로 받은 경로를 실제 기록 폴더 목록으로 푼다.

    상위 폴더(`results/records`)를 주면 그 안의 기록을 모두 모은다. 폴더를 하나만
    넘기면 뷰어의 알고리즘 드롭다운이 비활성화되므로, 여러 알고리즘을 비교하려는
    의도를 자연스럽게 살리기 위한 처리다.
    """
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if (p / INDEX_NAME).exists():
            out.append(p)
            continue
        subs = sorted(d for d in p.iterdir()
                      if d.is_dir() and (d / INDEX_NAME).exists()) if p.is_dir() else []
        if not subs:
            raise SystemExit(
                f"{p}에 {INDEX_NAME}이 없고 하위에 기록 폴더도 없습니다.\n"
                "--config 또는 --compare로 먼저 기록을 만드세요."
            )
        out.extend(subs)
    # 같은 폴더를 두 번 주면 드롭다운에 중복으로 뜬다
    seen, uniq = set(), []
    for d in out:
        key = d.resolve()
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    return uniq


def report_seed_alignment(dirs: list[Path]) -> None:
    """기록들이 같은 에피소드 시드를 쓰는지 확인하고 알린다.

    알고리즘을 바꿔가며 비교하는 것은 **에피소드 시드가 같을 때만** 의미가 있다.
    시드가 다르면 출발점·목표·장애물이 달라 서로 다른 문제를 푸는 것을 나란히 놓게 된다.
    상위 폴더를 통째로 열면 시드 구성이 다른 기록이 섞이기 쉬워 여기서 짚어 준다.
    """
    seeds: dict[Path, tuple | None] = {}
    for d in dirs:
        try:
            seeds[d] = tuple(e.get("seed") for e in load_index(d))
        except Exception:
            seeds[d] = None

    # 길이가 달라도 앞부분이 같으면 그 구간은 같은 상황이다 — record_runs의 재사용 판정과
    # 같은 규칙(접두 비교)을 쓴다. 예: SARSA만 8개, 나머지 6개라도 ep000~005는 동일.
    lengths = [len(s) for s in seeds.values() if s]
    common_n = min(lengths) if lengths else 0
    prefixes = {s[:common_n] for s in seeds.values() if s}

    if len(prefixes) == 1 and common_n:
        extra = [d for d, s in seeds.items() if s and len(s) > common_n]
        print(f"\n{len(dirs)}개 실행 — ep000~ep{common_n - 1:03d}이 같은 시드라 직접 비교됩니다:")
        for d in dirs:
            mark = f"  (에피소드 {len(seeds[d])}개, 뒤 {len(seeds[d]) - common_n}개는 이 실행에만 있음)" \
                if d in extra else ""
            print(f"  · {d.name}{mark}")
        return

    print(f"\n⚠️  {len(dirs)}개 실행의 에피소드 시드가 서로 다릅니다.")
    print("    같은 에피소드 번호라도 출발점·목표·장애물이 달라 직접 비교할 수 없습니다.")
    groups: dict[tuple | None, list[Path]] = {}
    for d, s in seeds.items():
        groups.setdefault(s, []).append(d)
    for s, ds in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"  시드 {list(s) if s else '읽기 실패'}:")
        for d in ds:
            print(f"    · {d.name}")
    print("    같은 시드로 맞추려면: python watch_gui.py --compare --train-seed <시드>")


def main() -> None:
    args = parse_args()
    configs = COMPARISON_CONFIGS if args.compare else args.config
    if args.records is None and not configs:
        raise SystemExit("--config, --compare, --records 중 하나는 필요합니다.")

    if args.records is not None:
        dirs = resolve_record_dirs(args.records)
    else:
        missing = [c for c in configs if not Path(c).exists()]
        if missing:
            raise SystemExit(f"설정 파일이 없습니다: {missing}")
        dirs = record_runs(configs, root=DEFAULT_ROOT, n_episodes=args.episodes,
                           train_seed=args.train_seed, at_step=args.at_step,
                           grid_n=args.grid, rerecord=args.rerecord)

    if len(dirs) > 1:
        report_seed_alignment(dirs)

    if args.no_gui:
        return

    from src.viz.app import launch

    launch(dirs)


if __name__ == "__main__":
    main()
