"""보상·제어 조정 실험용 설정 생성 (docs/reward_tuning.md 참고).

기준 설정(조우 설정)에 한 번에 하나씩 바꾼 팔(arm)을 만든다. 저장 이름에 팔 이름이 붙는다.
    python docs/make_tuning_configs.py
"""
import copy
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASES = {"dqn": "dqn_ocean_calm_encounter_600k", "a2cd": "a2c_ocean_calm_discrete_encounter_600k",
         "a2cc": "a2c_ocean_calm_encounter_600k", "ppod": "ppo_ocean_calm_discrete_encounter_600k",
         "ppoc": "ppo_ocean_calm_encounter_600k", "sarsa": "sarsa_ocean_calm_encounter_600k"}


def nostop(cfg):          # 정지 제거: 이산 행동에서 스로틀 0을 뺀다 (기존 nostop 조건과 같은 방식)
    levels = cfg["env"]["discretize"]["throttle_levels"]
    cfg["env"]["discretize"]["throttle_levels"] = [x for x in levels if x != 0.0]


def stop_penalty(cfg):    # 스로틀 0인 스텝마다 -0.1
    cfg["env"]["reward"]["stop_penalty"] = {"enabled": True, "scale": 0.1, "threshold": 0.01}


def port_x5(cfg):         # 좌회전 벌점 5배
    cfg["env"]["reward"]["colregs"]["penalty_scale"] = 5.0


def wide_risk(cfg):       # 좌회전을 벌하는 위험 구간을 TCPA 120초 -> 300초로 넓힘
    cfg["env"]["reward"]["colregs"]["risk_horizon_s"] = 300.0


def roles_obs(cfg):       # 관측에 현재 충돌 위험 판정 4개를 붙인다 (가설 c)
    cfg["env"].setdefault("observation", {})["include_risk_roles"] = True


def pass_pen(cfg):        # 규칙과 반대쪽으로 지나친 순간 한 번 -10 (마주침: 우현 대 우현, 횡단: 상대 앞을 가로지름)
    cfg["env"]["reward"]["colregs"]["pass_penalty"] = 10.0


def stop_norisk(cfg):     # 위험 판정이 없을 때만 스로틀 0에 -0.1
    cfg["env"]["reward"]["stop_penalty"] = {"enabled": True, "scale": 0.1, "threshold": 0.01,
                                            "only_without_risk": True}


def risk_stop_half(cfg):  # 위험 중에도 정지에 -0.05 (위험 밖은 -0.1)
    cfg["env"]["reward"]["stop_penalty"]["scale_in_risk"] = 0.05


def pass30(cfg):
    cfg["env"]["reward"]["colregs"]["pass_penalty"] = 30.0


def long12(cfg):          # 학습량 2배 (1.2M). 600k 체크포인트도 남겨 같은 실행의 600k와 비교한다
    cfg["total_timesteps"] = 1200000
    cfg["output"]["checkpoints"] = [600000]


def dueling(cfg):
    cfg["policy"]["policy"] = "DuelingMlpPolicy"


def rep5(cfg):            # 결정 하나를 5스텝 유지. 기존 dqn_..._rep5 설정과 같은 하이퍼파라미터
    cfg["total_timesteps"] = 120000
    cfg["env"]["action_repeat"] = 5
    for k, v in {"buffer_size": 40000, "gradient_steps": 5, "target_update_interval": 200,
                 "learning_starts": 1000}.items():
        cfg["policy"][k] = v
    cfg["output"]["checkpoints"] = [60000]


def rep5_onpolicy(cfg):   # A2C/PPO용: 결정 하나를 5스텝 유지, 환경 스텝 600k = 결정 120k
    cfg["total_timesteps"] = 120000
    cfg["env"]["action_repeat"] = 5
    cfg["output"]["checkpoints"] = [60000]


def side05(cfg):          # 위험 중 지금 침로면 규칙과 반대쪽으로 지나칠 때 스텝마다 -0.2 (촘촘한 신호)
    cfg["env"]["reward"]["colregs"]["side_penalty"] = 0.2


def side1(cfg):           # 촘촘한 방향 벌점 5배 (-1.0)
    cfg["env"]["reward"]["colregs"]["side_penalty"] = 1.0


def explore(cfg):         # 탐험을 더 오래, 최종 탐험률을 더 낮게 (가치 기반 진단)
    cfg["policy"]["exploration_fraction"] = 0.3
    cfg["policy"]["exploration_final_eps"] = 0.02


def plain_enc(cfg):       # 조우 배만 켜고 새 벌점은 모두 끈다 (관측 72개, 기존 보상과 같음)
    cfg["env"]["reward"]["colregs"]["enabled"] = False
    cfg["env"]["reward"]["cross_track"]["enabled"] = False


BEST = [wide_risk, roles_obs, pass_pen, stop_norisk]     # 3차 DQN 최고 (wide+roles+pass+stopnr)
# 공통 후보 C*: 두 알고리즘(DQN, A2C-D)에서 가장 나은 공통 설정. 6개 알고리즘에 같은 보상·관측을 쓴다.
# (dqn은 f_side_stoppen, a2cd는 a_side와 내용이 같다.)
ARMS = {"g_side1": [wide_risk, roles_obs, stop_penalty, side1],
        "g_explore": [wide_risk, roles_obs, stop_penalty, side05, explore],
        "h_wrs": [wide_risk, roles_obs, stop_penalty],
        "cstar": [wide_risk, roles_obs, stop_penalty, side05],
        "f_side": BEST + [side05], "f_side_rep5": BEST + [side05, rep5],
        "f_side_stoppen": [wide_risk, roles_obs, side05, stop_penalty],
        "a_side": [wide_risk, roles_obs, stop_penalty, side05],
        "e_rep5_risk05": BEST + [risk_stop_half, rep5],
        "e_rep5_stoppen": [wide_risk, roles_obs, pass_pen, stop_penalty, rep5],
        "a_rep5": [wide_risk, roles_obs, stop_penalty, rep5_onpolicy],
        "d_risk05": BEST + [risk_stop_half], "d_pass30": [wide_risk, roles_obs, pass30, stop_norisk],
        "d_long": BEST + [long12], "d_duel": BEST + [dueling], "d_rep5": BEST + [rep5], "dstar": BEST,
        "wide_pass": [wide_risk, pass_pen], "wide_pass_stopnr": [wide_risk, pass_pen, stop_norisk],
        "wide_roles_pass": [wide_risk, roles_obs, pass_pen],
        "wide_roles_pass_stopnr": [wide_risk, roles_obs, pass_pen, stop_norisk],
        "wide_stopnr": [wide_risk, stop_norisk], "wide_nostop": [wide_risk, nostop], "wide_stoppen": [wide_risk, stop_penalty],
        "wide_roles": [wide_risk, roles_obs], "wide_roles_stoppen": [wide_risk, roles_obs, stop_penalty],
        "plain": [plain_enc], "nostop": [nostop], "stoppen": [stop_penalty], "port5": [port_x5], "wide": [wide_risk],
        # 합친 팔은 단일 팔 결과를 본 뒤 필요한 것만 만든다
        "port5wide": [port_x5, wide_risk], "port5wide_nostop": [port_x5, wide_risk, nostop],
        "port5wide_stoppen": [port_x5, wide_risk, stop_penalty]}

if __name__ == "__main__":
    import sys
    for algo, base in BASES.items():
        ref = yaml.safe_load((ROOT / f"configs/{base}.yaml").read_text(encoding="utf-8"))
        for arm, fns in ARMS.items():
            if (arm.startswith(("d_", "e_", "f_", "g_")) or arm == "dstar") and algo != "dqn":
                continue   # DQN 전용 팔
            if arm in ("cstar", "h_wrs") and algo in ("dqn", "a2cd"):
                continue   # 두 알고리즘은 기존 팔(f_side_stoppen, a_side)과 같다
            if arm not in ("cstar", "h_wrs") and algo not in ("dqn", "a2cd"):
                continue
            if arm.startswith("a_") and algo != "a2cd":
                continue   # A2C-D 전용 팔
            if len(sys.argv) > 1 and arm not in sys.argv[1:]:
                continue
            cfg = copy.deepcopy(ref)
            for fn in fns:
                fn(cfg)
            name = base.replace("_encounter_600k", f"_encounter_{arm}_600k")
            for key in ("model_path", "log_dir"):
                cfg["output"][key] = cfg["output"][key].replace("_encounter_600k", f"_encounter_{arm}_600k")
            header = f"# {base} + 조정 팔 '{arm}' (docs/make_tuning_configs.py로 생성, docs/reward_tuning.md 참고)\n"
            out = ROOT / "configs" / f"{name}.yaml"
            out.write_text(header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            print("wrote", out.name)
