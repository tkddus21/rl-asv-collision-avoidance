"""논문지 확장 실험을 단계별로 병렬 실행한다. 끊겨도 같은 명령으로 이어서 돈다.

    python -m src.run_journal pilot   --parallel 6   # 시간 벌점 값 고르기 (18회)
    python -m src.run_journal main    --parallel 6   # 6개 설정 x 15시드 (90회)
    python -m src.run_journal remedy  --parallel 6   # 정지 처방 (120회)

각 단계는 학습 직후 평가까지 한다. 모든 실행은 스레드 1개로 고정한다. 스레드 수가 달라지면
같은 시드라도 학습 결과가 달라지기 때문이다. 학습과 평가는 한 컴퓨터에서 끝내야 한다.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAIN = ["enc_a2c_c", "enc_a2c_d", "enc_ppo_c", "enc_ppo_d", "enc_dqn", "enc_sarsa"]
REMEDIES = ["time", "nostop", "rep5", "rep5g"]
PILOT_PENALTIES = ["001", "003", "005"]
STAGES: dict[str, tuple[list[str], range, list[str]]] = {
    # 단계: (설정 목록, 시드, 평가 조건)
    # 벌점 값은 최종 비교와 겹치지 않는 시드로 고른다
    "pilot": ([f"pilot_enc_{a}_time{p}" for a in ("dqn", "sarsa") for p in PILOT_PENALTIES],
              range(100, 103), ["encounter"]),
    "main": (MAIN, range(15), []),
    "remedy": ([f"enc_{a}_{r}" for a in ("dqn", "sarsa") for r in REMEDIES], range(15), []),
}
LOG_DIR = Path("results/run_logs/journal")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def run_one(config: str, seed: int, conditions: list[str], n_episodes: int) -> bool:
    env = {**os.environ, **dict.fromkeys(THREAD_VARS, "1")}
    cfg = f"configs/{config}.yaml"
    done = LOG_DIR / f"{config}_s{seed}.trained"
    steps = []
    if not done.exists():
        steps.append(("train", [sys.executable, "-m", "src.train", "--config", cfg, "--seed", str(seed)]))
    evaluate = [sys.executable, "-m", "src.eval_matrix", "--config", cfg, "--seed", str(seed),
                "--n-episodes", str(n_episodes)]
    steps.append(("eval", evaluate + (["--conditions", *conditions] if conditions else [])))

    started = time.time()
    for kind, cmd in steps:
        log = LOG_DIR / f"{config}_s{seed}.{kind}.log"
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        if code != 0:
            print(f"실패: {config} s{seed} ({kind}) -> {log}", flush=True)
            return False
        if kind == "train":
            done.touch()
    print(f"완료: {config} s{seed} ({(time.time() - started) / 60:.1f}분)", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="논문지 확장 실험 일괄 실행")
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--configs", nargs="+", help="일부 설정만 실행")
    parser.add_argument("--seeds", nargs="+", type=int, help="일부 시드만 실행")
    args = parser.parse_args()

    configs, seeds, conditions = STAGES[args.stage]
    if args.configs and (unknown := set(args.configs) - set(configs)):
        parser.error(f"{args.stage} 단계에 없는 설정입니다: {sorted(unknown)}")
    # 시드를 바깥 루프로 둔다. 중간에 멈춰도 모든 설정이 같은 시드까지 끝나 있게 하려는 것이다.
    jobs = [(c, s) for s in (args.seeds or seeds) for c in (args.configs or configs)]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{args.stage}: {len(jobs)}회, 동시 {args.parallel}개", flush=True)
    with ThreadPoolExecutor(args.parallel) as pool:
        results = list(pool.map(lambda j: run_one(*j, conditions, args.n_episodes), jobs))
    failed = results.count(False)
    print(f"끝: 성공 {len(results) - failed}, 실패 {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
