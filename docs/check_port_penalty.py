"""좌회전 벌점 확인: 같은 판에서 일부러 우현/좌현으로 돌려 벌점 합계를 비교한다.
python docs/check_port_penalty.py [config]
"""
import copy
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.envs.asv_ocean_env import ASVOceanEnv
from src.utils import load_config

cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "configs/dqn_ocean_calm_encounter_600k.yaml")
base = load_config(cfg_path)["env"]
base.pop("type"), base.pop("discretize", None), base.pop("action_repeat", None)


def run(kind, seed, rudder, steps=250):
    cfg = copy.deepcopy(base)
    cfg["traffic"]["encounter"]["types"] = [kind]
    env = ASVOceanEnv(**cfg)
    env.reset(seed=seed)
    tot, risk_steps, turn_steps = {}, 0, 0
    for t in range(steps):
        _, r, term, trunc, info = env.step(np.array([rudder, 1.0], np.float32))
        for k, v in info["reward_breakdown"].items():
            tot[k] = tot.get(k, 0.0) + v
        risk_steps += bool(info["collision_risk_roles"])
        if term or trunc:
            break
    tot["risk_steps"] = risk_steps
    tot["steps"] = t + 1
    return tot


for kind in ("head_on", "crossing_starboard"):
    print(f"\n[{kind}] 25판 평균, 방향타 고정, 전속, 최대 250스텝")
    for name, rud in (("우현(-0.5)", -0.5), ("좌현(+0.5)", 0.5), ("좌현 전타(+1.0)", 1.0)):
        rs = [run(kind, s, rud) for s in range(25)]
        m = {k: np.mean([r.get(k, 0.0) for r in rs]) for k in rs[0]}
        print(f"  {name:14s} 벌점 합계 colregs={m['colregs']:7.2f}  위험 스텝={m['risk_steps']:5.1f}/{m['steps']:.0f}  "
              f"(shaping={m['shaping']:.1f}, cpa={m['cpa']:.1f}, terminal={m['terminal']:.0f}, cross_track={m.get('cross_track',0):.2f})")
