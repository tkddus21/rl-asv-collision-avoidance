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
    c5 = arm["head_on"]["c_port_side"] >= 0.85
    c6 = arm["crossing_starboard"]["c_astern"] >= 0.85
    return [c1, c2, c4, c5, c6], c3


if __name__ == "__main__":
    base = load(sys.argv[1])
    print(f"기준: 성공 {pooled(base,'success'):.1%} 충돌 {pooled(base,'collision'):.1%}")
    print("판정 기준 = 1(성공) 2(충돌) 4(정지) 5(마주침 좌현쪽 통과) 6(오른쪽 횡단 뒤쪽 통과). 3(조우 좌현 15%)은 참고.")
    print("| 팔 | 성공 | 충돌 | 좌초 | 마주침 좌현쪽 통과 | 오른쪽횡단 뒤쪽 통과 | 판정불가(마주침/횡단) | 첫변침 우현(마주침/횡단) | 스로틀0(조우) | 1 | 2 | 4 | 5 | 6 | 충족 | (참고)3 |")
    print("|" + "---|" * 16)
    for path in sys.argv[2:]:
        arm = load(path)
        ok, c3 = check(base, arm)
        h, x = arm['head_on'], arm['crossing_starboard']
        print(f"| {path.split('/')[-1][:-5]} | {pooled(arm,'success'):.1%} | {pooled(arm,'collision'):.1%} | {pooled(arm,'grounded'):.1%} | "
              f"{h['c_port_side']:.0%} | {x['c_astern']:.0%} | {h['c_unjudged']:.0%}/{x['c_unjudged']:.0%} | "
              f"{h['c_ft_starboard']:.0%}/{x['c_ft_starboard']:.0%} | "
              f"{np.mean([arm[k]['thr0_enc'] for k in KINDS]):.1%} | " + " | ".join("O" if v else "X" for v in ok) + f" | {sum(ok)}/5 | {'O' if c3 else 'X'} |")
