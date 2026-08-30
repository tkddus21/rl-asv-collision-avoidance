"""이산/연속 비교 실험 설정의 무결성 검증.

이 비교 실험의 결론이 성립하려면 '알고리즘과 행동 표현 외의 모든 조건이 같아야' 한다.
설정 파일을 손으로 고치다 보면 이 조건이 조용히 깨지기 쉬우므로 테스트로 고정한다.
(기존 dqn_easy vs ppo_medium이 알고리즘과 난이도를 동시에 바꿔 비교가 무의미해진
 전례가 있다 — docs/simulator.md B-4)
"""
import pathlib

import pytest
import yaml

CONFIG_DIR = pathlib.Path(__file__).resolve().parent.parent / "configs"

# SAC은 비교 집합에서 제외되었다 — 파일럿(seed 0)에서 학습이 전혀 진행되지 않았고
# (성공률 8%, 학습곡선 평탄) 원인이 규명되지 않았다. 설정 파일과 결과는 기록으로 남긴다.
# 자세한 내용은 docs/simulator.md 참고.
COMPARISON = [
    "ppo_ocean_calm",
    "ppo_ocean_calm_discrete",
    "a2c_ocean_calm",
    "a2c_ocean_calm_discrete",
    "dqn_ocean_calm",
    "sarsa_ocean_calm",
]
DISCRETE = {
    "ppo_ocean_calm_discrete",
    "a2c_ocean_calm_discrete",
    "dqn_ocean_calm",
    "sarsa_ocean_calm",
}
CONTINUOUS = {"ppo_ocean_calm", "a2c_ocean_calm"}
# 같은 행동공간이라 알고리즘 효과를 직접 비교할 수 있는 조합
ON_POLICY_PAIRS = [("ppo_ocean_calm", "ppo_ocean_calm_discrete"),
                   ("a2c_ocean_calm", "a2c_ocean_calm_discrete")]


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def configs() -> dict[str, dict]:
    return {name: _load(name) for name in COMPARISON}


def test_all_comparison_configs_exist(configs):
    assert set(configs) == set(COMPARISON)


def test_env_block_identical_except_discretize(configs):
    """discretize를 빼면 env 블록이 글자 단위로 같아야 한다."""
    stripped = {}
    for name, cfg in configs.items():
        env = dict(cfg["env"])
        env.pop("discretize", None)
        stripped[name] = env
    reference = stripped[COMPARISON[0]]
    for name, env in stripped.items():
        assert env == reference, f"{name}의 env 블록이 기준과 다릅니다"


def test_discretize_present_exactly_where_expected(configs):
    for name, cfg in configs.items():
        has = "discretize" in cfg["env"]
        assert has == (name in DISCRETE), f"{name}의 discretize 유무가 설계와 다릅니다"


def test_discrete_configs_share_same_action_grid(configs):
    grids = {name: configs[name]["env"]["discretize"] for name in DISCRETE}
    reference = grids["sarsa_ocean_calm"]
    for name, grid in grids.items():
        assert grid == reference, f"{name}의 이산화 격자가 다릅니다"
    assert len(reference["rudder_levels"]) * len(reference["throttle_levels"]) == 21


def test_three_discrete_algorithms_are_directly_comparable(configs):
    """A2C·DQN·SARSA가 같은 행동공간이라야 알고리즘 효과를 직접 비교할 수 있다."""
    trio = ["a2c_ocean_calm_discrete", "dqn_ocean_calm", "sarsa_ocean_calm"]
    algos = {configs[n]["algo"] for n in trio}
    assert algos == {"a2c", "dqn", "sarsa"}
    for n in trio:
        assert "discretize" in configs[n]["env"], f"{n}이 이산 행동공간이 아닙니다"


@pytest.mark.parametrize("cont,disc", ON_POLICY_PAIRS)
def test_each_on_policy_algorithm_has_a_representation_pair(configs, cont, disc):
    """PPO와 A2C 각각이 이산/연속 쌍을 이뤄야 '행동 표현 효과'를 두 번 재현할 수 있다."""
    assert configs[cont]["algo"] == configs[disc]["algo"]
    assert configs[cont]["policy"] == configs[disc]["policy"]
    env_d = dict(configs[disc]["env"]); env_d.pop("discretize")
    assert env_d == configs[cont]["env"]


def test_sac_is_excluded_but_preserved_for_the_record():
    """SAC은 비교에서 빠졌지만 설정 파일은 기록으로 남아 있어야 한다."""
    assert "sac_ocean_calm" not in COMPARISON
    assert (CONFIG_DIR / "sac_ocean_calm.yaml").exists()


def test_same_budget_and_seed_across_comparison(configs):
    """공정 비교의 최소 조건: 동일 환경 스텝 예산 + 동일 시드."""
    budgets = {c["total_timesteps"] for c in configs.values()}
    seeds = {c["seed"] for c in configs.values()}
    assert len(budgets) == 1, f"학습 예산이 서로 다릅니다: {budgets}"
    assert len(seeds) == 1, f"시드가 서로 다릅니다: {seeds}"


def test_sarsa_and_dqn_differ_only_by_algo(configs):
    """가치기반 두 설정의 유일한 차이는 algo와 출력 경로여야 한다.

    이 조건이 깨지면 'on-policy 타깃 vs off-policy 타깃'의 순수 효과를 잴 수 없다.
    """
    sarsa, dqn = configs["sarsa_ocean_calm"], configs["dqn_ocean_calm"]
    assert sarsa["algo"] == "sarsa" and dqn["algo"] == "dqn"
    assert sarsa["env"] == dqn["env"]
    assert sarsa["policy"] == dqn["policy"], "하이퍼파라미터가 달라 비교가 오염됩니다"
    assert sarsa["eval"] == dqn["eval"]


def test_on_policy_algorithms_share_matched_hyperparameters(configs):
    """PPO와 A2C는 맞출 수 있는 하이퍼파라미터를 맞춰야 '갱신 방식'의 차이만 남는다.

    A2C는 batch_size/n_epochs/clip_range를 받지 않으므로 완전 일치는 불가능하고,
    공통으로 존재하는 키만 검사한다.
    """
    ppo, a2c = configs["ppo_ocean_calm"]["policy"], configs["a2c_ocean_calm"]["policy"]
    for key in ("learning_rate", "gamma", "gae_lambda", "ent_coef"):
        assert ppo[key] == a2c[key], f"{key}가 달라 알고리즘 비교가 오염됩니다"


def test_value_based_keeps_exploration_nonzero(configs):
    """eps->0이면 Expected SARSA가 DQN과 수식상 같아져 비교가 무의미해진다."""
    for name in ("sarsa_ocean_calm", "dqn_ocean_calm"):
        eps = configs[name]["policy"]["exploration_final_eps"]
        assert eps >= 0.05, f"{name}의 exploration_final_eps({eps})가 너무 작습니다"


def test_calm_regime_chosen_for_value_based_q_scale(configs):
    """폭풍 레짐은 |Q|가 2900까지 커져 가치기반 회귀에 부적합하다(실측)."""
    for name, cfg in configs.items():
        assert cfg["env"]["climate"]["fixed_regime"] == "calm", f"{name}"


def test_output_paths_are_unique(configs):
    paths = [c["output"]["model_path"] for c in configs.values()]
    assert len(set(paths)) == len(paths), "모델 저장 경로가 겹쳐 결과를 덮어씁니다"


@pytest.mark.parametrize("name", COMPARISON)
def test_config_builds_a_working_env(name):
    """설정이 실제로 환경을 만들고, 행동공간 종류가 설계와 맞는지."""
    from gymnasium import spaces

    from src.utils import make_env

    cfg = _load(name)
    env = make_env(cfg["env"])
    if name in DISCRETE:
        assert isinstance(env.action_space, spaces.Discrete)
        assert env.action_space.n == 21
    else:
        assert isinstance(env.action_space, spaces.Box)
    env.close()


# --- 예산 2배(600k) 실행 설정 ---------------------------------------------
BUDGET_SUFFIX = "_600k"
BUDGET_CONFIGS = [f"{n}{BUDGET_SUFFIX}" for n in COMPARISON]


@pytest.fixture(scope="module")
def budget_configs() -> dict[str, dict]:
    return {name: _load(name) for name in BUDGET_CONFIGS}


@pytest.mark.parametrize("name", COMPARISON)
def test_budget_config_changes_only_budget_and_output(configs, budget_configs, name):
    """600k 설정은 300k 설정에서 예산·출력·탐색스케줄 외에는 같아야 한다.

    이게 깨지면 '예산 효과'라고 부른 차이에 다른 변경이 섞인다.
    """
    base, big = configs[name], budget_configs[f"{name}{BUDGET_SUFFIX}"]
    assert big["env"] == base["env"], "env 블록이 달라졌습니다"
    assert big["algo"] == base["algo"]
    assert big["eval"] == base["eval"]
    assert big["total_timesteps"] == 600_000

    allowed = {"exploration_fraction"}   # 절대 감쇠 길이를 맞추려면 바뀌어야 한다
    changed = {k for k in set(base["policy"]) | set(big["policy"])
               if base["policy"].get(k) != big["policy"].get(k)}
    assert changed <= allowed, f"policy에서 예상 밖의 변경: {changed - allowed}"


@pytest.mark.parametrize("name", BUDGET_CONFIGS)
def test_budget_config_saves_the_300k_checkpoint(budget_configs, name):
    """체크포인트가 없으면 300k 지점을 다시 학습해야 해 비용이 두 배가 된다."""
    assert budget_configs[name]["output"]["checkpoints"] == [300_000]


@pytest.mark.parametrize("name", BUDGET_CONFIGS)
def test_epsilon_decay_length_is_preserved_in_absolute_steps(budget_configs, name):
    """exploration_fraction은 '총 스텝의 비율'이라 예산이 늘면 감쇠도 늘어난다.

    그대로 두면 600k 실행의 300k 체크포인트가 300k 단독 학습(감쇠 90k)과 다른 조건에서
    학습된 것이 되어, 예산 효과와 탐색 스케줄 효과가 뒤섞인다.
    """
    policy = budget_configs[name]["policy"]
    if "exploration_fraction" not in policy:
        pytest.skip("가치기반 설정이 아님")
    decay_steps = policy["exploration_fraction"] * budget_configs[name]["total_timesteps"]
    assert decay_steps == pytest.approx(90_000), f"감쇠 길이가 90k가 아닙니다: {decay_steps}"


@pytest.mark.parametrize("name", BUDGET_CONFIGS)
def test_budget_configs_keep_gamma_at_099(budget_configs, name):
    """gamma=0.999 파일럿(5시드)에서 개선이 없었고 PPO 시간초과는 0.24 -> 0.34로 악화됐다."""
    assert budget_configs[name]["policy"]["gamma"] == 0.99


def test_budget_output_paths_do_not_collide_with_300k_runs(configs, budget_configs):
    paths = ([c["output"]["model_path"] for c in configs.values()]
             + [c["output"]["model_path"] for c in budget_configs.values()])
    assert len(set(paths)) == len(paths), "300k 결과를 덮어씁니다"


# --- 제어 조건 실험 (C2 행동반복 / C3 정지제거) -----------------------------
NOSTOP = [f"{n}_600k_nostop" for n in COMPARISON]
REPEAT = ["dqn_ocean_calm_600k_rep5", "sarsa_ocean_calm_600k_rep5"]
REPEAT_K = 5


@pytest.mark.parametrize("name", COMPARISON)
def test_nostop_removes_the_stop_action_everywhere(name):
    """정지 제거는 6설정 전부에 같은 방식으로 걸려야 통제 비교가 유지된다.

    연속은 행동공간 하한, 이산은 행동표에서 제거한다 — 수단은 달라도 결과는 같다.
    """
    from src.utils import make_env

    cfg = _load(f"{name}_600k_nostop")
    env = make_env(cfg["env"])
    if hasattr(env.action_space, "n"):
        import numpy as np
        table = np.array([env.action(i) for i in range(env.action_space.n)])
        assert (table[:, 1] >= 0.5).all(), "이산 행동표에 정지가 남아 있다"
    else:
        assert env.action_space.low[1] == pytest.approx(0.5)
        assert env.action_space.low[0] == pytest.approx(-1.0), "러더는 그대로여야 한다"
    env.close()


@pytest.mark.parametrize("name", COMPARISON)
def test_nostop_changes_nothing_but_the_throttle_floor(name):
    base, mod = _load(f"{name}_600k"), _load(f"{name}_600k_nostop")
    assert base["policy"] == mod["policy"], "정지 제거는 하이퍼파라미터를 건드리지 않는다"
    assert base["total_timesteps"] == mod["total_timesteps"]
    b_env, m_env = dict(base["env"]), dict(mod["env"])
    m_env.pop("min_throttle", None)
    b_env.pop("discretize", None)
    m_env.pop("discretize", None)
    assert b_env == m_env, "env 블록에서 스로틀 외의 것이 바뀌었다"


@pytest.mark.parametrize("name", REPEAT)
def test_action_repeat_preserves_environment_and_update_budget(name):
    """행동 반복은 결정 횟수를 줄인다. 환경 스텝과 경사 갱신을 baseline과 맞춰야
    '결정의 무게'만의 효과를 잴 수 있다."""
    mod = _load(name)
    base = _load(name.replace(f"_rep{REPEAT_K}", ""))
    k = mod["env"]["action_repeat"]
    assert k == REPEAT_K

    assert mod["total_timesteps"] * k == base["total_timesteps"], "환경 스텝이 다르다"

    def updates(c, mult):
        p = c["policy"]
        return c["total_timesteps"] / p["train_freq"] * p.get("gradient_steps", 1)

    assert updates(mod, k) == updates(base, 1), "경사 갱신 횟수가 다르다"
    for key in ("buffer_size", "learning_starts", "target_update_interval"):
        assert mod["policy"][key] * k == base["policy"][key], f"{key}가 환경스텝 기준으로 어긋난다"
    # eps 감쇠는 비율이라 그대로 두면 절대 환경스텝이 같아진다
    assert mod["policy"]["exploration_fraction"] == base["policy"]["exploration_fraction"]


@pytest.mark.parametrize("name", NOSTOP + REPEAT)
def test_condition_configs_do_not_overwrite_baseline_outputs(name):
    cfg = _load(name)
    assert name in cfg["output"]["model_path"]
    assert name in cfg["output"]["log_dir"]


@pytest.mark.parametrize("name", COMPARISON)
def test_algo_is_registered_in_train_and_evaluate(name):
    from src.evaluate import _ALGOS as EVAL_ALGOS
    from src.train import _ALGOS as TRAIN_ALGOS

    algo = _load(name)["algo"]
    assert algo in TRAIN_ALGOS
    assert algo in EVAL_ALGOS
