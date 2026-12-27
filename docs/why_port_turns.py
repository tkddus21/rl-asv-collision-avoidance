"""좌현(+) 방향타를 쓴 스텝이 어떤 상황에서 나왔는지 분류한다 (조우 구간 안에서만).
python docs/why_port_turns.py --config <설정> [--seed 0] [--seed-start 1000] [--n-episodes 50]
분류 우선순위: 위험물 300 m 안 > 다른 배 500 m 안 > 조우 배 위험 판정 중 > 항로 우현쪽(복귀 중) > 그 밖
"""
import argparse
import copy
import pathlib
import sys
from collections import Counter

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.algos import resolve_algo
from src.envs.ocean import encounter as enc
from src.utils import load_config, make_env, resolve_run

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--seed-start", type=int, default=1000)
p.add_argument("--n-episodes", type=int, default=50)
a = p.parse_args()
config = load_config(a.config)
_, _, model_path, _ = resolve_run(config, a.config, a.seed)
model = resolve_algo(config["algo"].lower()).load(str(model_path), device="cpu")
for kind in (enc.HEAD_ON, enc.CROSSING_STARBOARD):
    cfg = copy.deepcopy(config["env"])
    cfg["traffic"]["encounter"]["types"] = [kind]
    env = make_env(cfg)
    base = env.unwrapped
    cnt, total_port, total_steps = Counter(), 0, 0
    first_port = []   # 조우 배가 800 m 안에 들어온 뒤 처음 좌현 방향타까지 걸린 스텝 수
    for seed in range(a.seed_start, a.seed_start + a.n_episodes):
        obs, info = env.reset(seed=seed)
        done, k, t_enter, t_port = False, 0, None, None
        while not done:
            action = model.predict(obs, deterministic=True)[0]
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            own = np.array([base._own.x, base._own.y])
            d_enc = float(np.hypot(*(np.array([base._traffic.ships[-1].x, base._traffic.ships[-1].y]) - own)))
            others = base._traffic.positions()[:-1]
            d_oth = float(np.min(np.hypot(*(others - own).T))) if len(others) else np.inf
            d_haz = float(np.min(np.hypot(*(base._hazards - own).T))) if len(base._hazards) else np.inf
            risk = bool(info.get("collision_risk_roles"))
            if d_enc < 800.0 or risk:
                total_steps += 1
                if t_enter is None:
                    t_enter = k
                rudder = float(base._last_rudder) if hasattr(base, "_last_rudder") else float(base._own.r_rad_s)
                if base._own.r_rad_s > 0.0 and rudder > 0.0:
                    total_port += 1
                    if t_port is None:
                        t_port = k
                    if d_haz < 300.0:
                        cause = "위험물 300 m 안"
                    elif d_oth < 500.0:
                        cause = "다른 배 500 m 안"
                    elif risk:
                        cause = "조우 배 위험 판정 중"
                    elif base._cross_track_error() > 30.0:
                        cause = "항로 우현쪽(복귀 중)"
                    else:
                        cause = "그 밖"
                    cnt[cause] += 1
            k += 1
        if t_enter is not None and t_port is not None:
            first_port.append(t_port - t_enter)
    print(f"\n[{kind}] 조우 구간 {total_steps}스텝 중 좌현 회두 {total_port}스텝 ({total_port / max(1, total_steps):.0%})")
    for c, n in cnt.most_common():
        print(f"  {c:20s} {n / max(1, total_port):5.0%}")
    if first_port:
        print(f"  조우 구간에 들어선 뒤 처음 좌현 회두까지 중앙값 {np.median(first_port):.0f}스텝 (좌현을 쓴 판 {len(first_port)}개)")
