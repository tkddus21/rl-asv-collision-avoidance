"""h_wrs 설정에서 '좌현 타 제한'(lock)과 '상대 배도 회피'(avoid) 변형 설정을 만든다. 기본 설정은 건드리지 않는다.

  *_lock.yaml      : 좌현 타 제한만 켠다(상대 배는 직진)
  *_lockavoid.yaml : 좌현 타 제한 + 상대 배가 규칙대로 우현으로 피한다
  *_avoid.yaml     : 상대 배가 피한다(제한·큰 벌점 없음, 시험의 기준)
  *_bigpen.yaml    : 상대 배가 피한다 + 방향 벌점 키움(side 2.0, pass 100)
"""
import copy
import pathlib
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASES = ["dqn_ocean_calm_encounter_wide_roles_stoppen", "a2c_ocean_calm_discrete_encounter_wide_roles_stoppen",
         "a2c_ocean_calm_encounter_h_wrs", "ppo_ocean_calm_discrete_encounter_h_wrs",
         "ppo_ocean_calm_encounter_h_wrs", "sarsa_ocean_calm_encounter_h_wrs"]

for b in BASES:
    ref = yaml.safe_load((ROOT / f"configs/{b}_600k.yaml").read_text(encoding="utf-8"))
    for suffix, avoid in (("lock", False), ("lockavoid", True), ("avoid", True), ("bigpen", True)):
        cfg = copy.deepcopy(ref)
        col = cfg["env"]["reward"]["colregs"]
        if suffix in ("lock", "lockavoid"):
            col["rudder_lock"] = {"enabled": True}
        if suffix == "bigpen":     # 한 판 합계가 도착·충돌 점수(100)와 견줄 크기: 잘못된 쪽 평균 36스텝*2.0 + 지나칠 때 100
            col["side_penalty"] = 2.0
            col["pass_penalty"] = 100.0
        cfg["env"]["traffic"]["encounter"]["avoid"] = avoid
        cfg["run_name"] = f"{ref['run_name']}_{suffix}" if "run_name" in ref else f"{b}_{suffix}"
        # 기본 설정의 모델·로그 경로를 그대로 두면 변형끼리 같은 모델 파일을 덮어쓴다 (한 번 겪은 사고)
        run = f"{b}_{suffix}_600k"
        out_cfg = cfg.setdefault("output", {})
        if "model_path" in out_cfg:
            out_cfg["model_path"] = f"results/models/{run}.zip"
        if "log_dir" in out_cfg:
            out_cfg["log_dir"] = f"results/logs/{run}"
        out = ROOT / f"configs/{run}.yaml"
        out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print("wrote", out.name)
