"""eval_matrix 결과를 집계해 표와 짝지은 비교를 출력한다.

    python -m src.summarize_journal --condition encounter
    python -m src.summarize_journal --condition encounter --compare enc_dqn enc_dqn_rep5

통계 단위는 에피소드가 아니라 학습 시드다. 신뢰구간은 시드 부트스트랩, p값은 짝지은 차이의
부호를 뒤집는 순열 검정(시드 15개면 32,768가지 전수)이고, 여러 비교는 Holm 방법으로 보정한다.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

OUTCOMES = ("success", "ship_collision", "grounding", "timeout")
STATS = ("steps", "stop_ratio", "slow_ratio")


def load(eval_dir: Path, condition: str) -> dict[str, dict[int, dict[str, float]]]:
    """설정 이름 -> 시드 -> 지표 평균."""
    table: dict[str, dict[int, dict[str, float]]] = {}
    for path in sorted(eval_dir.glob(f"*__{condition}.json")):
        d = json.loads(path.read_text())
        eps = d["episodes"]
        row = {o: float(np.mean([e["outcome"] == o for e in eps])) for o in OUTCOMES}
        row |= {s: float(np.mean([e[s] for e in eps])) for s in STATS}
        table.setdefault(d["name"], {})[d["seed"]] = row
    return table


def bootstrap_ci(values: np.ndarray, n: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = rng.choice(values, size=(n, len(values))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def sign_flip_p(diff: np.ndarray) -> float:
    """짝지은 차이의 평균이 0이라는 귀무가설의 양측 p값 (전수 순열)."""
    signs = np.array(list(itertools.product((1, -1), repeat=len(diff))))
    means = np.abs(signs @ diff) / len(diff)
    return float(np.mean(means >= abs(diff.mean()) - 1e-12))


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def compare(table, base: str, others: list[str]) -> list[dict]:
    rows = []
    for name in others:
        seeds = sorted(set(table[base]) & set(table[name]))
        diff = np.array([table[name][s]["success"] - table[base][s]["success"] for s in seeds])
        rows.append({"name": name, "n": len(seeds), "diff": float(diff.mean()),
                     "ci": bootstrap_ci(diff), "p": sign_flip_p(diff)})
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = p
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="논문지 확장 실험 집계")
    parser.add_argument("--condition", default="encounter")
    parser.add_argument("--compare", nargs="+", metavar=("기준", "비교"),
                        help="첫 설정을 기준으로 나머지 설정의 성공률 차이를 검정")
    parser.add_argument("--eval-dir", default="results/journal/eval")
    args = parser.parse_args()

    table = load(Path(args.eval_dir), args.condition)
    if not table:
        raise SystemExit(f"{args.eval_dir}에 '{args.condition}' 결과가 없습니다.")

    print("| 설정 | 시드 수 | 성공률 | 95% CI | 시드 SD | 선박 충돌 | 좌초·이탈 | 시간 초과 | 평균 스텝 | 정지율 | 저속 비율 |")
    print("|" + " --- |" * 11)
    for name, by_seed in sorted(table.items(), key=lambda kv: -np.mean([r["success"] for r in kv[1].values()])):
        rows = list(by_seed.values())
        ok = np.array([r["success"] for r in rows])
        mean = {k: np.mean([r[k] for r in rows]) for k in (*OUTCOMES, *STATS)}
        many = len(rows) > 1
        lo, hi = bootstrap_ci(ok) if many else (np.nan, np.nan)
        sd = ok.std(ddof=1) if many else np.nan
        print(f"| {name} | {len(rows)} | {ok.mean():.3f} | {lo:.3f}~{hi:.3f} | {sd:.3f} | "
              f"{mean['ship_collision']:.3f} | {mean['grounding']:.3f} | {mean['timeout']:.3f} | "
              f"{mean['steps']:.0f} | {mean['stop_ratio']:.2f} | {mean['slow_ratio']:.2f} |")

    if args.compare:
        base, *others = args.compare
        print(f"\n기준: {base}\n")
        print("| 비교 | 시드 수 | 성공률 차이 | 95% CI | p | p (Holm) |\n|" + " --- |" * 6)
        for r in compare(table, base, others):
            print(f"| {r['name']} | {r['n']} | {r['diff']:+.3f} | {r['ci'][0]:+.3f}~{r['ci'][1]:+.3f} | "
                  f"{r['p']:.4f} | {r['p_holm']:.4f} |")


if __name__ == "__main__":
    main()
