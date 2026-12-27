"""dqn_ocean_calm_encounter_600k.yaml 의 조우·COLREGs·이탈 벌점 설정을 다른 알고리즘 설정에 똑같이 입힌다.

저장소 루트에서: python docs/make_encounter_configs.py
각 알고리즘의 기존 600k 설정(하이퍼파라미터, 이산화 등)은 그대로 두고, 환경의 세 블록만 더하고
저장 이름에 _encounter를 붙인다. 보상·환경이 알고리즘마다 같아야 공정한 비교가 된다.
"""
import copy
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
REF = yaml.safe_load((ROOT / "configs/dqn_ocean_calm_encounter_600k.yaml").read_text(encoding="utf-8"))
BASES = ["a2c_ocean_calm_600k", "a2c_ocean_calm_discrete_600k", "ppo_ocean_calm_600k",
         "ppo_ocean_calm_discrete_600k", "sarsa_ocean_calm_600k"]

for base in BASES:
    cfg = yaml.safe_load((ROOT / f"configs/{base}.yaml").read_text(encoding="utf-8"))
    cfg["env"]["traffic"]["encounter"] = copy.deepcopy(REF["env"]["traffic"]["encounter"])
    for key in ("colregs", "cross_track"):
        cfg["env"]["reward"][key] = copy.deepcopy(REF["env"]["reward"][key])
    for key in ("model_path", "log_dir"):
        cfg["output"][key] = cfg["output"][key].replace("_600k", "_encounter_600k")
    header = (f"# {base} + 조우 배 + COLREGs 벌점 + 항로 이탈 벌점 (docs/make_encounter_configs.py로 생성)\n"
              f"# 조우·벌점 설정은 dqn_ocean_calm_encounter_600k.yaml과 같다. 알고리즘 설정은 {base}.yaml 그대로.\n")
    out = ROOT / f"configs/{base.replace('_600k', '_encounter_600k')}.yaml"
    out.write_text(header + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print("wrote", out.relative_to(ROOT))
