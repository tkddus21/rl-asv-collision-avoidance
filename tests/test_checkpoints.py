"""중간 체크포인트 저장 검증.

예산 효과(300k vs 600k)를 한 번의 학습으로 재려면 600k 학습 도중 300k 지점의 정책을
남겨야 한다. 이 파일은 (1) 그 저장이 정확한 스텝에서 일어나는지, (2) 그렇게 얻은
체크포인트를 '300k 단독 학습'과 비교해도 되는지(총 스텝 수에 의존하는 스케줄이 없는지)를
확인한다. (2)가 깨지면 실험 설계 자체가 성립하지 않는다.
"""
import numpy as np
import pytest
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.monitor import Monitor

from src.train import StepCheckpointCallback
from src.utils import checkpoint_path, make_env

ENV = {
    "type": "ocean", "world_size_m": 400.0, "max_episode_time_s": 60,
    "physics_substeps": 1, "ocean_field": {"resolution": 8},
    "climate": {"mode": "fixed", "fixed_regime": "calm"},
    "traffic": {"n_dynamic_ships": 1}, "hazards": {"n_static": 1},
}


def _ppo(seed=0):
    env = Monitor(make_env(ENV))
    env.reset(seed=seed)
    return PPO("MlpPolicy", env, seed=seed, n_steps=64, batch_size=32,
               n_epochs=1, verbose=0, device="cpu")


# --- 경로 규칙 -------------------------------------------------------------

def test_checkpoint_path_inserts_step_before_extension():
    assert checkpoint_path("results/models/x.zip", 300000).name == "x_at300000.zip"


def test_checkpoint_path_keeps_seed_suffix_and_does_not_double_it():
    """resolve_run이 이미 _s0을 붙인 경로에 스텝만 더 붙어야 한다."""
    p = checkpoint_path("results/models/ppo_ocean_calm_s3.zip", 300000)
    assert p.name == "ppo_ocean_calm_s3_at300000.zip"
    assert p.name.count("_s3") == 1


def test_checkpoint_path_keeps_parent_directory():
    p = checkpoint_path("results/models/x_s0.zip", 1000)
    assert p.parent.as_posix() == "results/models"


# --- 콜백 동작 -------------------------------------------------------------

class _StubModel:
    def __init__(self):
        self.num_timesteps = 0
        self.saved = []

    def save(self, path):
        self.saved.append(str(path))


def _fire(cb, model, step):
    model.num_timesteps = step
    cb.num_timesteps = step
    cb._on_step()


def test_callback_saves_each_requested_step_once():
    model = _StubModel()
    cb = StepCheckpointCallback([100, 200], "m.zip")
    cb.model = model
    for step in (50, 100, 150, 200, 250):
        _fire(cb, model, step)
    assert [p.split("_at")[-1] for p in model.saved] == ["100.zip", "200.zip"]


def test_callback_handles_steps_skipped_over():
    """num_timesteps는 한 번에 여러 스텝 건너뛸 수 있다 — 놓치면 안 된다."""
    model = _StubModel()
    cb = StepCheckpointCallback([100, 200], "m.zip")
    cb.model = model
    _fire(cb, model, 500)          # 100과 200을 한꺼번에 지나침
    assert len(model.saved) == 2


def test_callback_without_steps_saves_nothing():
    model = _StubModel()
    cb = StepCheckpointCallback([], "m.zip")
    cb.model = model
    _fire(cb, model, 10_000)
    assert model.saved == []


def test_callback_writes_a_loadable_model(tmp_path):
    model = _ppo()
    cb = StepCheckpointCallback([128], tmp_path / "run.zip", verbose=0)
    model.learn(total_timesteps=320, callback=cb)

    path = checkpoint_path(tmp_path / "run.zip", 128)
    assert path.exists(), "체크포인트가 저장되지 않았습니다"
    assert cb.saved == [path]
    PPO.load(str(path))            # 로딩 실패하면 예외


def test_checkpoint_differs_from_final_model(tmp_path):
    """중간 지점이 최종과 같다면 예산 효과를 잴 수 없다."""
    model = _ppo()
    cb = StepCheckpointCallback([128], tmp_path / "run.zip")
    model.learn(total_timesteps=640, callback=cb)
    model.save(str(tmp_path / "run.zip"))

    early = PPO.load(str(checkpoint_path(tmp_path / "run.zip", 128))).policy.state_dict()
    final = PPO.load(str(tmp_path / "run.zip")).policy.state_dict()
    diffs = [float((early[k] - final[k]).abs().max()) for k in early
             if early[k].dtype.is_floating_point]
    assert max(diffs) > 0, "체크포인트와 최종 모델이 동일합니다 (학습이 진행되지 않음)"


def test_checkpoint_is_reproducible_across_runs(tmp_path):
    """같은 시드면 체크포인트도 같아야 한다 — 시드 비교의 전제."""
    states = []
    for tag in ("a", "b"):
        model = _ppo(seed=7)
        cb = StepCheckpointCallback([128], tmp_path / f"{tag}.zip")
        model.learn(total_timesteps=256, callback=cb)
        states.append(PPO.load(str(checkpoint_path(tmp_path / f"{tag}.zip", 128))).policy.state_dict())
    for k in states[0]:
        assert np.array_equal(states[0][k].numpy(), states[1][k].numpy()), f"{k}가 재현되지 않습니다"


# --- 설계 전제: 총 스텝 수에 의존하는 스케줄이 있는가 ----------------------

def test_checkpoint_lags_standalone_by_exactly_one_update(tmp_path):
    """체크포인트는 같은 스텝의 단독 학습보다 정책 갱신 1회만큼 덜 학습돼 있다.

    _on_step이 롤아웃 수집 중에 불리기 때문이다. 알고 있는 편차이므로 테스트로 고정해
    두고(문서화), 실제 규모에서 무시할 수 있는지는 갱신 횟수로 판단한다
    — 여기서는 10회 중 1회지만 300k/PPO에서는 146회 중 1회다.
    """
    half, n_steps = 640, 64

    solo = _ppo()
    solo.n_steps = n_steps
    solo.learn(total_timesteps=half)
    solo_params = solo.policy.state_dict()

    long = _ppo()
    long.n_steps = n_steps
    cb = StepCheckpointCallback([half], tmp_path / "run.zip")
    long.learn(total_timesteps=2 * half, callback=cb)
    ck_params = PPO.load(str(checkpoint_path(tmp_path / "run.zip", half))).policy.state_dict()

    keys = [k for k in solo_params if solo_params[k].dtype.is_floating_point]
    gap = max(float((solo_params[k] - ck_params[k]).abs().max()) for k in keys)
    assert gap > 0, "완전히 같다면 이 주석과 문서를 갱신해야 한다 (SB3 동작이 바뀐 것)"

    # 편차가 '학습으로 인한 변화량'을 넘어서면 1회 갱신 차이로 설명할 수 없다
    init = _ppo().policy.state_dict()
    learned = max(float((solo_params[k] - init[k]).abs().max()) for k in keys)
    assert gap < learned, f"편차({gap:.2e})가 학습량({learned:.2e})만큼 큽니다 — 1회 갱신 차이가 아님"


@pytest.mark.parametrize("cls", [PPO, A2C])
def test_on_policy_schedules_do_not_depend_on_total_timesteps(cls):
    """PPO/A2C는 학습률·클리핑이 상수라, 600k 실행의 300k 지점이 300k 단독 학습과
    같은 조건에서 학습된다. 이것이 체크포인트로 두 예산을 대신할 수 있는 근거다.

    (설정에서 learning_rate를 스케줄 함수로 바꾸면 이 전제가 깨진다.)
    """
    env = Monitor(make_env(ENV))
    env.reset(seed=0)
    model = cls("MlpPolicy", env, learning_rate=3e-4, seed=0, verbose=0, device="cpu")
    assert model.lr_schedule(1.0) == model.lr_schedule(0.0), "학습률이 진행도에 따라 변합니다"
    if cls is PPO:
        assert model.clip_range(1.0) == model.clip_range(0.0), "클리핑이 진행도에 따라 변합니다"


def test_dqn_exploration_schedule_does_depend_on_total_timesteps():
    """DQN/SARSA의 exploration_fraction은 '총 스텝의 비율'이다.

    따라서 600k 설정에서 fraction을 그대로 두면 epsilon 감쇠가 180k에 걸쳐 일어나
    300k 체크포인트가 '300k 단독 학습(90k 감쇠)'과 다른 조건이 된다. 600k 설정은
    fraction을 0.15로 낮춰 절대 감쇠 길이를 90k로 맞춰야 한다.
    """
    env = Monitor(make_env({**ENV, "discretize": {}}))
    env.reset(seed=0)
    final_eps = 0.1

    def eps_at(fraction, total, step):
        """SB3의 실제 스케줄에 절대 스텝을 넣어 epsilon을 읽는다."""
        model = DQN("MlpPolicy", env, exploration_fraction=fraction,
                    exploration_initial_eps=1.0, exploration_final_eps=final_eps,
                    seed=0, verbose=0, device="cpu")
        return model.exploration_schedule(1.0 - step / total)

    # 300k 설정: 90k에서 감쇠가 끝난다
    assert eps_at(0.3, 300_000, 89_000) > final_eps
    assert eps_at(0.3, 300_000, 90_000) == pytest.approx(final_eps)

    # 같은 fraction으로 600k를 돌리면 90k 지점에서 아직 감쇠 중 — 300k 단독과 다른 조건
    assert eps_at(0.3, 600_000, 90_000) > final_eps

    # fraction을 0.15로 낮추면 절대 감쇠 길이가 90k로 같아진다
    assert eps_at(0.15, 600_000, 89_000) > final_eps
    assert eps_at(0.15, 600_000, 90_000) == pytest.approx(final_eps)
