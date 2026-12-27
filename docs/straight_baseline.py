"""학습 없이 직진만 했을 때 상황별 충돌률. 사용: python straight_baseline.py <config> [시작시드] [판수]"""
import sys
sys.path.insert(0, "docs")
import eval_encounters as ev
from src.envs.ocean import encounter as enc

config = sys.argv[1]
start = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
for kind in enc.ENCOUNTER_TYPES:
    _, _, rows = ev.run_kind((config, None, kind, n, "straight", start, None))
    s = ev.summarize(rows)
    print(kind, {k: s[k] for k in s if k in ("n", "success", "ship_collision", "collision", "grounded", "ship")} or list(s)[:8])
