"""docs/reward_tuning.md의 통과 기준을 JSON 평가 결과에 적용한다.
사용법: python docs/check_criteria.py <기준 json> <팔 json> [<팔 json> ...]
"""
import json
import sys

import numpy as np

KINDS = ["head_on", "crossing_starboard", "crossing_port", "overtaking"]


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return {k: d[f"{k}|model"] for k in KINDS}


def pooled(d, key):
    return float(np.mean([d[k][key] for k in KINDS]))


def check(base, arm):
    c1 = pooled(arm, "success") >= pooled(base, "success") - 0.02
    c2 = pooled(arm, "collision") <= pooled(base, "collision") + 0.01
    c3 = all(arm[k]["enc_port"] <= 0.15 for k in ("head_on", "crossing_starboard"))
    c4 = float(np.mean([arm[k]["thr0_enc"] for k in KINDS])) <= 0.10
    return [c1, c2, c3, c4]


if __name__ == "__main__":
    base = load(sys.argv[1])
    print(f"기준: 성공 {pooled(base,'success'):.1%} 충돌 {pooled(base,'collision'):.1%}")
    print("| 팔 | 성공 | 충돌 | 좌초 | 마주침 좌현 | 오른쪽횡단 좌현 | 스로틀0(조우) | 1 | 2 | 3 | 4 | 충족 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for path in sys.argv[2:]:
        arm = load(path)
        ok = check(base, arm)
        print(f"| {path.split('/')[-1][:-5]} | {pooled(arm,'success'):.1%} | {pooled(arm,'collision'):.1%} | {pooled(arm,'grounded'):.1%} | "
              f"{arm['head_on']['enc_port']:.0%} | {arm['crossing_starboard']['enc_port']:.0%} | "
              f"{np.mean([arm[k]['thr0_enc'] for k in KINDS]):.1%} | " + " | ".join("O" if x else "X" for x in ok) + f" | {sum(ok)}/4 |")
