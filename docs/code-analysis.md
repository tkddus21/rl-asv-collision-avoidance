# 코드 분석 문서 — RL 기반 자율운항선박 충돌회피

> 대상 저장소: `rl-asv-collision-avoidance`
> 분석 시점 기준 커밋: `8b866f6` (전 팀의 결과보고서 코드 업데이트)
> 작성일: 2026-07-26

---

## 목차

1. [요약](#1-요약)
2. [저장소 구조와 두 개의 코드 계통](#2-저장소-구조와-두-개의-코드-계통)
3. [계통 A — `src/` : Gymnasium + Stable-Baselines3 파이프라인](#3-계통-a--src--gymnasium--stable-baselines3-파이프라인)
   - 3.1 [환경: `ASVGridEnv`](#31-환경-asvgridenv)
   - 3.2 [학습 스크립트 `train.py`](#32-학습-스크립트-trainpy)
   - 3.3 [평가 스크립트 `evaluate.py`](#33-평가-스크립트-evaluatepy)
   - 3.4 [유틸리티 `utils.py`](#34-유틸리티-utilspy)
   - 3.5 [설정 파일 스키마](#35-설정-파일-스키마)
4. [계통 B — `examples/` : 과거 팀 결과보고서 코드](#4-계통-b--examples--과거-팀-결과보고서-코드)
   - 4.1 [`gridworld_env_demo.py` (김은서팀) — Tkinter 그리드월드](#41-gridworld_env_demopy-김은서팀--tkinter-그리드월드)
   - 4.2 [`rl_agents_demo.py` (손선아팀) — TensorFlow 에이전트 4종](#42-rl_agents_demopy-손선아팀--tensorflow-에이전트-4종)
5. [두 계통 비교표](#5-두-계통-비교표)
6. [실행 방법](#6-실행-방법)
7. [확인된 문제점 및 개선 후보](#7-확인된-문제점-및-개선-후보)
8. [부록 — 파일별 인덱스](#8-부록--파일별-인덱스)
9. [ASVOceanEnv 설계 기록 (기후·해양 결합 연속제어 환경)](#9-asvoceanenv-설계-기록-기후해양-결합-연속제어-환경)

---

## 1. 요약

자율운항선박(ASV, Autonomous Surface Vessel)이 정적/동적 장애물(타 선박)을 회피하며 목표
지점에 도달하는 과제를 **2D 그리드월드**로 추상화하고, 여기에 여러 강화학습 알고리즘
(DQN, PPO, A2C, Deep SARSA)을 적용해 성능을 비교하는 연구용 코드베이스다.

저장소에는 성격이 다른 두 갈래의 코드가 함께 들어 있다.

| 계통 | 위치 | 성격 | 스택 |
|---|---|---|---|
| **A. 재구성 파이프라인** | `src/`, `configs/`, `notebooks/` | 설정(YAML) 기반의 재현 가능한 학습·평가 파이프라인. 현재 저장소의 표준 진입점 | Gymnasium + Stable-Baselines3 + PyTorch |
| **B. 과거 결과보고서 코드** | `examples/` | 과거 두 팀이 각각 제출한 원본 코드. 시각화(Tkinter) 중심의 데모이자 알고리즘 구현 레퍼런스 | Tkinter + TensorFlow/Keras |

두 계통은 **서로 import 관계가 없고 의존성도 겹치지 않는다.** 계통 B는 `requirements.txt`에
명시되지 않은 패키지(TensorFlow, Pillow, tkinter)를 요구한다 —
[7장](#7-확인된-문제점-및-개선-후보) 참조.

---

## 2. 저장소 구조와 두 개의 코드 계통

```
rl-asv-collision-avoidance/
├── README.md                     # 프로젝트 개요·사용법
├── requirements.txt              # 계통 A 의존성 (pip)
├── environment.yml               # 계통 A 의존성 (conda, env name: rl-asv)
├── LICENSE
│
├── configs/                      # 실험 설정 (YAML)
│   ├── dqn_easy.yaml             #   DQN / 10x10 / 장애물 3개
│   └── ppo_medium.yaml           #   PPO / 16x16 / 장애물 7개
│
├── src/                          # ── 계통 A ──
│   ├── __init__.py               #   (비어 있음)
│   ├── envs/
│   │   ├── __init__.py           #   Gymnasium 레지스트리에 "ASVGrid-v0" 등록
│   │   └── asv_grid_env.py       #   ASVGridEnv 본체
│   ├── train.py                  #   YAML → SB3 학습
│   ├── evaluate.py               #   정책 롤아웃 → 지표 CSV + 막대그래프
│   └── utils.py                  #   설정 로딩 / 시드 / 환경 팩토리
│
├── examples/                     # ── 계통 B ──
│   ├── gridworld_env_demo.py     #   김은서팀: Tkinter 20x20 환경
│   └── rl_agents_demo.py         #   손선아팀: SARSA/DQN/A2C/PPO 구현
│
├── notebooks/
│   └── run_colab.ipynb           # Colab에서 계통 A를 돌리는 노트북
│
├── results/
│   ├── metrics.csv               # 평가 지표 누적 (현재 헤더만 존재 = 기록된 실험 없음)
│   └── figures/                  # 평가 그래프 출력 위치 (비어 있음)
│
└── docs/
    ├── code-analysis.md          # (이 문서)
    └── paper/                    # 논문 원고 자리 (비어 있음)
```

`.gitignore`는 `results/models/`, `results/logs/`, `*.zip`, `*.pt` 등 학습 산출물을 추적에서
제외한다. 즉 **저장소에는 학습된 모델 가중치가 포함되어 있지 않다.**

---

## 3. 계통 A — `src/` : Gymnasium + Stable-Baselines3 파이프라인

데이터 흐름:

```
configs/*.yaml
     │  load_config()
     ▼
  train.py ──► make_env() ──► ASVGridEnv ──► Monitor ──► SB3 DQN/PPO
     │                                                      │
     │                                              model.learn()
     ▼                                                      ▼
results/logs/<run>/  (TensorBoard)          results/models/<run>.zip
                                                            │
                                                            ▼
                                                     evaluate.py
                                                            │
                                    ┌───────────────────────┴────────────┐
                                    ▼                                    ▼
                          results/metrics.csv                results/figures/<run>_eval.png
```

`run_name`은 설정 파일의 **파일명 stem**에서 파생된다 (`configs/dqn_easy.yaml` → `dqn_easy`).
따라서 로그 디렉터리, 모델 경로, CSV의 `run_name` 컬럼이 모두 자동으로 일관된다.

### 3.1 환경: `ASVGridEnv`

[src/envs/asv_grid_env.py](../src/envs/asv_grid_env.py) — Gymnasium `gym.Env` 인터페이스를
따르는 정사각 그리드월드.

#### 생성 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `grid_size` | 12 | 한 변의 셀 수 (정사각) |
| `n_static_obstacles` | 4 | 정적 장애물(암초·부표 등) 개수 |
| `n_dynamic_obstacles` | 3 | 동적 장애물(타 선박) 개수. 매 스텝 무작위 이동 |
| `safety_radius` | 1 | 체비셰프 거리 기준 안전반경. 이 이내 접근 시 근접 페널티 |
| `max_steps` | 200 | 에피소드 최대 스텝 (초과 시 `truncated`) |
| `render_mode` | `None` | `"human"`(stdout 출력) / `"ansi"`(문자열 반환) |

#### 행동 공간 — `Discrete(5)`

`_ACTION_DELTAS` ([asv_grid_env.py:11-20](../src/envs/asv_grid_env.py#L11-L20))는 `(dx, dy)` 순서다.

| index | delta | 의미 |
|---|---|---|
| 0 | `(0, 0)` | 정지 (침로 유지) |
| 1 | `(0, +1)` | 상 |
| 2 | `(0, -1)` | 하 |
| 3 | `(-1, 0)` | 좌 |
| 4 | `(+1, 0)` | 우 |

이동 후 `np.clip`으로 그리드 경계에 고정된다 — 즉 **벽을 넘어가려는 행동은 실패가 아니라
제자리 유지**로 처리되며 별도 페널티가 없다.

#### 관측 공간 — `Box(0.0, 1.0, shape=(4 + 2N,))`, `N = n_static + n_dynamic`

`_get_obs()` ([asv_grid_env.py:176-180](../src/envs/asv_grid_env.py#L176-L180))는 모든 좌표를
평탄화한 뒤 `grid_size - 1`로 나눠 `[0, 1]`로 정규화한다.

```
[ agent_x, agent_y, goal_x, goal_y,
  static_0_x, static_0_y, ..., static_{S-1}_y,
  dynamic_0_x, dynamic_0_y, ..., dynamic_{D-1}_y ]
```

설계상 특징:

- **절대 좌표**를 그대로 넣는다. 상대 위치(에이전트→목표, 에이전트→장애물)나 장애물의 속도/침로는
  관측에 포함되지 않는다. 동적 장애물의 진행 방향은 단일 프레임에서 관측 불가능(부분 관측).
- 장애물 순서가 **정적 → 동적 고정 순서**이므로 인덱스마다 의미가 일관된다. 다만 장애물 개수가
  바뀌면 관측 차원이 바뀌어 정책 재사용이 불가능하다.
- 관측 차원 예: `dqn_easy`는 `4 + 2×3 = 10`, `ppo_medium`은 `4 + 2×7 = 18`.

#### 보상 설계 — `step()` ([asv_grid_env.py:108-114](../src/envs/asv_grid_env.py#L108-L114))

| 항목 | 값 | 조건 |
|---|---|---|
| 이동 비용 | `-0.01` | 매 스텝 무조건 |
| 근접 페널티 | `-0.5` | `min_obstacle_distance <= safety_radius` 이고 충돌은 아닐 때 |
| 충돌 | `-10.0` | 장애물 셀과 좌표 일치 |
| 목표 도달 | `+10.0` | 목표 셀과 좌표 일치 |

거리는 **체비셰프 거리**(`np.max(np.abs(...))`)를 쓴다 — 대각선 인접도 거리 1로 취급하므로
`safety_radius=1`이면 8방향 인접 셀 전부가 근접 페널티 대상이다.

종료 조건:
- `terminated = collided or reached_goal` (MDP상 진짜 종결)
- `truncated = step_count >= max_steps` (시간 초과)

#### 한 스텝의 실행 순서

```
step_count += 1
  → 에이전트 이동 (clip)
  → 동적 장애물 이동 (각자 5개 delta 중 균등 무작위 선택, clip)
  → 충돌 판정 / 목표 도달 판정 / 근접 판정
  → 보상 합산 → (obs, reward, terminated, truncated, info)
```

에이전트가 먼저 움직이고 장애물이 나중에 움직이므로, **장애물이 에이전트 셀로 들어오는 경우도
충돌로 잡힌다**(정박 중 피추돌 상황 표현). 반대로 서로 위치를 맞바꾸는 경우는 잡히지 않는다
([7장 A-2](#a-환경-asvgridenv) 참조).

#### `info` 딕셔너리

`_get_info()`가 매 스텝 제공: `agent_pos`, `goal_pos`, `min_obstacle_distance`, `step_count`.
`step()`에서 여기에 `collision`, `reached_goal` 두 키를 추가한다 — `evaluate.py`가 성공률/충돌률
집계에 이 두 키를 사용한다.

#### `reset()`

`_sample_free_cell()`로 **에이전트 → 목표 → 정적 장애물 → 동적 장애물** 순서로 중복 없이 배치한다
(rejection sampling). 배치 이후 동적 장애물은 서로 겹치거나 정적 장애물·목표 위로 이동할 수 있다.

`seed`가 주어지면 내부 `self._rng`를 새로 만든다. `super().reset(seed=seed)`도 호출하지만
Gymnasium이 제공하는 `self.np_random`은 실제로 사용되지 않고 **자체 `_rng`만 쓴다.**

#### `render()`

ASCII 렌더링. `.`=빈 셀, `#`=정적 장애물, `o`=동적 장애물, `G`=목표, `A`=에이전트.
`grid[::-1]`로 행을 뒤집어 y축이 위로 증가하도록 출력한다(해도 관례와 일치).

#### 환경 등록

[src/envs/\_\_init\_\_.py](../src/envs/__init__.py)가 `ASVGrid-v0` ID로 Gymnasium 레지스트리에
등록하지만, 현재 파이프라인은 `gym.make()`를 쓰지 않고 `make_env()`가 클래스를 직접 생성한다.
등록은 외부 코드(노트북 등)에서의 편의용이다.

### 3.2 학습 스크립트 `train.py`

[src/train.py](../src/train.py) — 40여 줄의 얇은 래퍼.

1. `--config`로 YAML 로드, 파일명에서 `run_name` 추출
2. `set_seed(config.seed)` — `random` / `numpy` / `torch` 전역 시드
3. `algo` 문자열을 `{"dqn": DQN, "ppo": PPO}`로 매핑 (그 외는 `ValueError`)
4. `Monitor(make_env(config.env))`로 환경 생성 — 에피소드 리턴/길이 집계용
5. `output.log_dir`, `output.model_path` 디렉터리 생성
6. `config.policy`에서 `policy` 키만 뽑아 첫 인자로 쓰고(기본 `MlpPolicy`), **나머지는 알고리즘
   생성자 kwargs로 그대로 전개**
7. `model.learn(total_timesteps, tb_log_name=run_name)` → `model.save()`

주목할 점:

- 단일 환경(벡터화 없음), 학습 중 평가 콜백·체크포인트 없음, 조기 종료 없음. 학습이 끝나야 산출물이 나온다.
- `Monitor`에 파일명을 주지 않아 **모니터 CSV는 디스크에 남지 않는다.** 학습 곡선은 TensorBoard 로그로만 확인 가능.
- 변수명이 `policy_kwargs`지만 SB3의 `policy_kwargs`(신경망 구조 지정)와는 **다른 것**이다.
  실제로는 알고리즘 생성자 인자(learning_rate, buffer_size 등)로 들어간다. 혼동 주의
  ([7장 B-1](#b-학습평가-파이프라인)).

### 3.3 평가 스크립트 `evaluate.py`

[src/evaluate.py](../src/evaluate.py)

`evaluate()` ([evaluate.py:38-74](../src/evaluate.py#L38-L74))가 `n_episodes`만큼 **결정론적**
(`deterministic=True`) 롤아웃을 수행하고 다음 5개 지표를 집계한다.

| 지표 | 정의 |
|---|---|
| `success_rate` | 마지막 스텝 `info["reached_goal"]`가 True인 에피소드 비율 |
| `collision_rate` | 마지막 스텝 `info["collision"]`가 True인 에피소드 비율 |
| `avg_reward` | 에피소드 누적 보상 평균 |
| `avg_steps` | 에피소드 길이 평균 (경로 효율 대리 지표) |
| `avg_min_obstacle_distance` | 에피소드 내 최소 장애물 거리의 평균 (안전 여유 지표) |

결과는 두 곳으로 나간다.

- `append_metrics_csv()` — `results/metrics.csv`에 **한 줄 append**. 파일이 없으면 헤더를 먼저 쓴다.
  즉 여러 실험 결과가 한 파일에 시계열로 누적되며, `timestamp`는 UTC ISO-8601이다.
- `plot_metrics_bar()` — `results/figures/<run_name>_eval.png`에 성공률/충돌률 2개 막대만 그린다
  (y축 0~1 고정, 성공=청록 `#2a9d8f`, 충돌=주황 `#e76f51`).

`--model-path`, `--n-episodes`로 설정값을 덮어쓸 수 있다. 미지정 시 각각
`output.model_path`, `eval.n_episodes`(기본 50)를 사용한다.

### 3.4 유틸리티 `utils.py`

[src/utils.py](../src/utils.py) — 4개 함수, 총 37줄.

| 함수 | 역할 |
|---|---|
| `load_config(path)` | `yaml.safe_load`로 dict 반환 |
| `set_seed(seed)` | `random`, `numpy` 시드 고정. `torch`는 있으면 고정, 없으면 조용히 통과 |
| `make_env(env_config)` | `ASVGridEnv(**env_config)` — YAML의 `env:` 블록을 그대로 키워드 전개 (지연 import) |
| `run_name_from_config(path)` | 경로의 stem 반환 |

`make_env`가 dict를 그대로 전개하므로, YAML `env:` 블록의 키는 **`ASVGridEnv.__init__`의
시그니처와 정확히 일치해야 한다.** 오타가 있으면 `TypeError`로 즉시 실패한다(조용한 무시 없음).

### 3.5 설정 파일 스키마

```yaml
algo: dqn | ppo            # 필수. 그 외 값이면 ValueError
seed: 0                    # 기본 0
total_timesteps: 200000    # 기본 100000

env:                       # ASVGridEnv 생성자 인자로 그대로 전개
  grid_size: 10
  n_static_obstacles: 2
  n_dynamic_obstacles: 1
  safety_radius: 1
  max_steps: 150

policy:                    # policy 키만 분리, 나머지는 알고리즘 생성자 kwargs
  policy: MlpPolicy
  learning_rate: 0.0001
  ...

eval:
  n_episodes: 50           # 기본 50

output:
  model_path: results/models/dqn_easy.zip
  log_dir: results/logs/dqn_easy
```

#### 제공된 두 설정 비교

| 항목 | `dqn_easy.yaml` | `ppo_medium.yaml` |
|---|---|---|
| 알고리즘 | DQN (off-policy, value-based) | PPO (on-policy, actor-critic) |
| 총 스텝 | 200,000 | 500,000 |
| 그리드 | 10×10 | 16×16 |
| 정적 / 동적 장애물 | 2 / 1 | 4 / 3 |
| 관측 차원 | 10 | 18 |
| 최대 스텝 | 150 | 250 |
| 학습률 | 1e-4 | 3e-4 |
| 고유 파라미터 | `buffer_size` 50k, `train_freq` 4, `target_update_interval` 1000, `exploration_fraction` 0.2, `exploration_final_eps` 0.05 | `n_steps` 2048, `n_epochs` 10, `gae_lambda` 0.95, `ent_coef` 0.01, `clip_range` 0.2 |
| 공통 | `gamma` 0.99, `batch_size` 64, `MlpPolicy`, `seed` 0, `eval.n_episodes` 50 | 동일 |

두 설정은 알고리즘과 난이도를 **동시에** 바꾸므로, 이 둘을 그대로 비교하면 알고리즘 효과와
난이도 효과가 교락(confounded)된다. 알고리즘 비교가 목적이라면 동일 `env:` 블록으로 맞춘
설정 쌍이 추가로 필요하다.

---

## 4. 계통 B — `examples/` : 과거 팀 결과보고서 코드

커밋 `8b866f6`의 메시지가 출처를 명시한다: `gridworld_env_demo.py`는 **김은서팀**,
`rl_agents_demo.py`는 **손선아팀**의 결과보고서 코드다. 두 파일은 함께 동작하도록 짝지어져 있다
(`rl_agents_demo.py`가 `gridworld_env_demo.py`의 `Env`를 import).

### 4.1 `gridworld_env_demo.py` (김은서팀) — Tkinter 그리드월드

[examples/gridworld_env_demo.py](../examples/gridworld_env_demo.py) — `tk.Tk`를 상속한 `Env` 클래스.
**GUI 창 자체가 곧 환경**이며, Gymnasium 인터페이스가 아니라 자체 규약을 쓴다.

#### 기본 사양

| 항목 | 값 |
|---|---|
| 그리드 | 20 × 20 (`WIDTH`, `HEIGHT`), 셀 크기 `UNIT` 30px |
| 시작 / 목표 | 고정: `(0, 0)` → `(19, 19)` |
| 상태 | `[grid_x, grid_y]` — 2차원 리스트 |
| 행동 | 4개 (`u`, `d`, `l`, `r`) — 정지 없음 |
| `step()` 반환 | `(next_state, reward, done)` **3-tuple** (`info` 없음, `truncated` 없음) |
| 에피소드 상한 | `max_episode_steps=600` |

#### 난이도 프리셋 `DIFF_PRESETS`

| | easy | medium | hard |
|---|---|---|---|
| 고정 장애물 | 10 | 15 | 20 |
| 이동 장애물 | 4 | 6 | 8 |
| `obstacle_tick` (이동 주기) | 4스텝마다 | 2스텝마다 | 매 스텝 |
| step / fixed / moving 페널티 | -1 / -30 / -50 | 동일 | 동일 |
| `seed_policy` | `ep` | `ep` | `ep` |

`obstacle_tick`이 작을수록 장애물이 자주 움직여 난이도가 올라간다. 기본 생성자는
`difficulty="hard"`다 ([gridworld_env_demo.py:44](../examples/gridworld_env_demo.py#L44)).

#### 계통 A에는 없는 세 가지 설계 요소

**① 포텐셜 기반 보상 셰이핑 (potential-based reward shaping)**

```python
_dist_to_goal(x, y) = |19 - x| + |19 - y|          # 맨해튼 거리
_phi(x, y)          = -SHAPING_ALPHA * dist        # SHAPING_ALPHA = 1.0
shaping             = GAMMA * φ(s') - φ(s)         # GAMMA = 0.99
reward             += shaping
```

Ng et al.(1999)의 potential-based shaping 형태로, 이론적으로 최적 정책을 바꾸지 않으면서 목표
방향 진행에 조밀한(dense) 학습 신호를 준다. 20×20에 희소 보상만 있으면 탐색이 사실상 불가능하므로
이 항이 학습 성립의 핵심이다.

**② 에피소드 진행에 따른 페널티 증가 스케줄 `_penalty_mult()`**

```python
penalty_schedule = {"kind": "linear", "k": 0.02, "max_mult": 3.0,
                    "base": 1.0, "gamma": 1.02}

linear : mult = 1.0 + 0.02 * (episode - 1)
exp    : mult = base * (1.02 ** (episode - 1))
공통     mult = min(mult, max_mult=3.0)
```

학습 초반에는 충돌 페널티를 약하게 주어 탐색을 허용하고, 후반으로 갈수록 최대 3배까지 강화하는
일종의 **커리큘럼**이다. 대신 보상 함수가 시간에 따라 변하므로 MDP가 비정상(non-stationary)이 된다.

**③ 리셋 시 장애물 재배치 정책 `seed_policy`**

| 값 | 동작 |
|---|---|
| `"ep"` | 매 에피소드 장애물을 **완전히 새로 배치** (모든 프리셋의 기본값) — 일반화를 강제 |
| `"fixed"` | 초기 배치 상태로 복원 (같은 지도 반복) |
| `"slow"` | 5 에피소드마다 재배치, 그 사이에는 방향만 랜덤화 |
| 기타 | 위치 유지, 방향/속도만 랜덤화 |

#### 이동 장애물 로직 `_move_obstacles()`

`step_counter % obstacle_tick != 0`이면 해당 스텝은 건너뛴다. 이동 시:

1. 현재 방향으로 1칸 시도
2. **벽 충돌 / 고정 장애물 충돌 / 세이프존 진입**이면 반대 방향 `(d + 2) % 4`로 뒤집고 재시도
3. 그래도 못 움직이면 방향만 무작위로 바꾸고 이번 스텝은 정지

세이프존은 시작점 주변 `(x<3 and y<3)`과 목표점 주변 `(x>16 and y>16)`으로, **장애물이 시작·목표
지점을 봉쇄하지 못하게 하는 안전장치**다.

방향 상수는 `_move_obstacles` 기준 `0:상, 1:좌, 2:하, 3:우`이며, 이 배치에서 `(d+2)%4`가 정확히
반대 방향(상↔하, 좌↔우)이 된다. 다만 초기화 지점의 주석
([gridworld_env_demo.py:177](../examples/gridworld_env_demo.py#L177))은 `0:상, 1:하, 2:좌, 3:우`로
적혀 있어 **주석이 실제 매핑과 불일치**한다(동작에는 영향 없음).

#### 충돌 처리

충돌하면 **에이전트는 이동하지 않고 제자리에 머무르며**(벽처럼 취급) `collision_count`가 증가하고
페널티를 받는다. 계통 A처럼 에피소드가 종료되지는 않는다 — 즉 한 에피소드 안에서 여러 번 충돌할 수 있고,
`evaluate_policy()`가 "평균 충돌 횟수"와 "충돌 발생 에피소드 비율"을 따로 집계하는 이유가 여기에 있다.

#### 렌더링

`render()`가 `time.sleep(self.render_speed)` 후 `self.update()`를 호출한다. 학습 루프에서
`render_speed = 0.0`으로 낮춰 속도를 확보하지만, **Tkinter 이벤트 루프 갱신 자체는 스텝마다
발생**하므로 GUI 없는 순수 계산 대비 오버헤드가 크고 헤드리스 환경에서는 실행 불가다.

### 4.2 `rl_agents_demo.py` (손선아팀) — TensorFlow 에이전트 4종

[examples/rl_agents_demo.py](../examples/rl_agents_demo.py) — 512줄 단일 파일에 신경망 2종,
에이전트 4종, 학습 루프 4종, 평가 함수, CLI가 모두 들어 있다.

#### 공용 신경망

| 클래스 | 구조 | 용도 |
|---|---|---|
| `QNet` | `Dense(256, relu) → Dense(128, relu) → Dense(action_size)` | SARSA, DQN의 Q 함수 |
| `ActorCritic` | `Dense(256, relu) → Dense(128, relu) → {policy logits, value scalar}` | A2C, PPO (몸통 공유) |

두 네트워크 모두 Adam(`clipnorm=5.0`)으로 학습하며, 생성 시 더미 입력을 흘려 가중치를 미리 빌드한다.

#### 에이전트 4종

**`AgentSARSA`** — Deep SARSA (on-policy TD)
- 타깃: `r + γ·Q(s', a')`, 여기서 `a'`는 **실제 다음에 취한 행동** (max가 아님)
- 손실: Huber(δ=1.0), 리플레이 버퍼 없이 **매 스텝 샘플 1개로 즉시 갱신**
- ε 감소: **코사인 스케줄** — `1.0 → 0.10`을 40 에피소드에 걸쳐
  ([rl_agents_demo.py:109-113](../examples/rl_agents_demo.py#L109-L113))
- `input_signature`를 명시한 `tf.function`으로 리트레이싱 억제

**`AgentDQN`** — Double DQN + Replay + Target Network
- `ReplayBuffer`: `deque(maxlen=100_000)`, 균등 샘플링(`replace=False`), 배치 64
- **Double DQN**: 온라인 네트워크로 argmax를 고르고, 타깃 네트워크로 그 행동의 값을 평가
  (`double=False`면 일반 DQN의 `max`) ([rl_agents_demo.py:184-190](../examples/rl_agents_demo.py#L184-L190))
- 타깃 동기화: `total_steps % 500 == 0`
- ε 감소: **선형** — `1.0 → 0.05`를 20,000 **스텝**에 걸쳐 (에피소드 단위가 아님)

**`AgentA2C`** — Advantage Actor-Critic
- 에피소드 전체를 모은 뒤 1회 갱신 (Monte-Carlo 리턴 + 마지막 상태 값으로 부트스트랩)
- 손실 `= policy_loss + 0.5·value_loss - 0.01·entropy`
- 어드밴티지에 `stop_gradient`를 걸어 정책 손실이 가치망으로 역전파되지 않게 함

**`AgentPPO`** — PPO-Clip
- **GAE(λ=0.95)** 어드밴티지, 배치 단위 정규화 (`(adv - mean) / (std + 1e-8)`)
- 클리핑 비율 0.2, 에폭 4회, 미니배치 256
- `entropy_coef` 기본값이 **0.0** — A2C(0.01)와 달리 엔트로피 보너스가 꺼져 있다
- `value_coef` 0.5

#### 상태 표현 — 가장 중요한 한계

```python
STATE_SIZE = 2   # Env의 상태는 [grid_x, grid_y]
```

네 에이전트 모두 **자기 좌표 2개만** 입력으로 받는다. 장애물 위치는 관측에 전혀 포함되지 않는다.
게다가 기본 `seed_policy="ep"`는 매 에피소드 장애물을 새로 배치하므로, **같은 상태 `(x, y)`가
에피소드마다 완전히 다른 위험도를 갖는다**(state aliasing). 학습되는 것은 사실상
"장애물 분포에 대해 평균적으로 안전한 목표 지향 경로"이며, 이는 진정한 의미의 반응형 충돌회피가 아니다.
좌표 정규화(`/19`)도 없어 입력 스케일이 0~19다.

계통 A의 `ASVGridEnv`가 장애물 좌표를 관측에 포함시킨 것은 이 한계를 겨냥한 개선으로 보인다.

#### 평가 `evaluate_policy()`

`Env.step()`이 `info`를 반환하지 않으므로 우회 방식으로 지표를 만든다
([rl_agents_demo.py:355-388](../examples/rl_agents_demo.py#L355-L388)):

- **목표 도달** = 최종 좌표가 `(WIDTH-1, HEIGHT-1)`인지 직접 비교
- **충돌 횟수** = `env.collision_count`의 에피소드 전후 차분

반환 지표: `avg_return`, `success_rate`, `avg_collisions`(에피소드당 평균 충돌 횟수),
`collision_rate`(1회 이상 충돌한 에피소드 비율).

#### CLI

```bash
python rl_agents_demo.py --agent {sarsa,dqn,a2c,ppo} \
                         --difficulty {easy,medium,hard} \
                         --episodes 50 --eval-episodes 5
```

`_TRAINERS` 딕셔너리가 `(에이전트 클래스, 학습 함수, 행동선택 어댑터)` 3-튜플을 매핑한다. PPO만
`select_action`이 3-tuple을 반환하므로 람다로 첫 원소만 뽑아 인터페이스를 맞춘다
([rl_agents_demo.py:469-474](../examples/rl_agents_demo.py#L469-L474)).

`main()`은 학습 중 `render_speed=0.0`, 평가 중 `0.05`로 바꿔 결과를 눈으로 확인할 수 있게 하고,
`try/except/finally`로 예외 발생 여부와 무관하게 `env.destroy()`를 보장한다.

---

## 5. 두 계통 비교표

| 항목 | 계통 A (`src/`) | 계통 B (`examples/`) |
|---|---|---|
| 프레임워크 | Gymnasium + Stable-Baselines3 (PyTorch) | 자체 구현 (TensorFlow/Keras) |
| 환경 인터페이스 | 표준 `gym.Env`, 5-tuple `step()` | 자체 규약, 3-tuple `step()` |
| 그리드 | 설정 가능 (10 / 16) | 20 × 20 고정 |
| 시작·목표 | 매 에피소드 무작위 | `(0,0)` → `(19,19)` 고정 |
| 행동 수 | 5 (정지 포함) | 4 |
| 상태 차원 | `4 + 2N` (장애물 좌표 포함, 정규화) | 2 (자기 좌표만, 비정규화) |
| 보상 | 희소 (+10/-10) + 근접 -0.5 + 스텝 -0.01 | 셰이핑 포함, 장애물 종류별 페널티, 에피소드별 증폭 |
| 충돌 시 | 에피소드 즉시 종료 | 이동만 차단, 에피소드 계속 |
| 지원 알고리즘 | DQN, PPO (SB3 구현) | Deep SARSA, Double DQN, A2C, PPO (직접 구현) |
| 시각화 | ASCII 렌더 + matplotlib 막대그래프 | Tkinter 실시간 GUI |
| 설정 방식 | YAML | 코드 내 상수 + CLI 플래그 |
| 결과 기록 | `results/metrics.csv` 누적 + PNG + TensorBoard | stdout 출력만 |
| 헤드리스 실행 | 가능 | 불가 (디스플레이 필요) |
| 재현성 | `seed` 고정, 설정 파일로 관리 | `Env(seed=1)` 기본, 에이전트 시드 미고정 |

**요약**: 계통 B는 알고리즘을 밑바닥부터 구현해 학습 과정을 눈으로 보여주는 **교육·시연용 원본**이고,
계통 A는 검증된 라이브러리 위에서 실험을 설정 파일로 관리하고 지표를 자동 축적하는
**재현 가능한 연구 파이프라인**이다.

---

## 6. 실행 방법

### 설치

```bash
# 계통 A
pip install -r requirements.txt
# 또는
conda env create -f environment.yml && conda activate rl-asv

# 계통 B는 추가 설치 필요 (requirements.txt에 없음)
pip install tensorflow pillow
```

### 계통 A — 학습 / 평가

README는 `python src/train.py --config ...`를 안내하지만, 이 형태는 저장소 루트가
`sys.path`에 들어가지 않아 `from src.utils import ...`가 실패한다
([7장 B-2](#b-학습평가-파이프라인)). **모듈 실행 형태를 권장한다.**

```bash
# 저장소 루트에서
python -m src.train    --config configs/dqn_easy.yaml
python -m src.evaluate --config configs/dqn_easy.yaml
python -m src.evaluate --config configs/ppo_medium.yaml --n-episodes 200

# 학습 곡선 확인
tensorboard --logdir results/logs
```

### 계통 B — 데모

```bash
cd examples          # gridworld_env_demo를 직접 import하므로 이 디렉터리에서 실행
python gridworld_env_demo.py                       # 랜덤 정책 시각화
python rl_agents_demo.py --agent dqn --difficulty easy --episodes 50
python rl_agents_demo.py --agent ppo --difficulty hard --episodes 200 --eval-episodes 10
```

### Colab

`notebooks/run_colab.ipynb`가 clone → 설치 → 학습 → 평가 → `pandas`로 지표 확인까지의
흐름을 담고 있다. 첫 셀의 저장소 URL이 `<your-username>` 플레이스홀더이므로 실제 URL로 교체해야 한다.

---

## 7. 확인된 문제점 및 개선 후보

코드를 읽으며 확인된 사항이다. 심각도는 연구 결과의 타당성에 미치는 영향 기준으로 매겼다.

### A. 환경 (`ASVGridEnv`)

| # | 심각도 | 위치 | 내용 |
|---|---|---|---|
| A-1 | 중 | [asv_grid_env.py:99-104](../src/envs/asv_grid_env.py#L99-L104) | **통과(pass-through) 충돌 미검출.** 에이전트와 동적 장애물이 서로 위치를 맞바꾸면 최종 좌표가 다르므로 충돌로 판정되지 않는다. 실제 선박 조우에서는 정면 충돌 상황이다. 이동 전후 좌표 쌍을 비교해 스왑을 검사해야 한다. |
| A-2 | 중 | [asv_grid_env.py:105-121](../src/envs/asv_grid_env.py#L105-L121) | **목표 도달과 충돌이 동시에 성립 가능.** 동적 장애물이 목표 셀로 이동하면 `collided`와 `reached_goal`이 모두 True가 되고, 보상은 `-10 + 10 - 0.01 = -0.01`, `evaluate.py`는 그 에피소드를 성공이자 충돌로 **이중 집계**한다. → 성공률 + 충돌률 합이 1을 넘을 수 있다. |
| A-3 | 하 | [asv_grid_env.py:149-156](../src/envs/asv_grid_env.py#L149-L156) | 동적 장애물이 **서로 겹치거나 정적 장애물 위로 이동**할 수 있고, 목표 셀도 점유할 수 있다. 선박 항해 시뮬레이션으로서는 비현실적. |
| A-4 | 하 | [asv_grid_env.py:99-101](../src/envs/asv_grid_env.py#L99-L101) | 경계를 벗어나는 행동이 `clip`으로 무음 처리된다. 벽 충돌에 대한 페널티가 없어 에이전트가 벽에 붙어 "정지" 대용으로 쓸 수 있다. |
| A-5 | 하 | [asv_grid_env.py:72-74](../src/envs/asv_grid_env.py#L72-L74) | `super().reset(seed=seed)`로 만들어진 `self.np_random`을 쓰지 않고 자체 `_rng`만 사용한다. Gymnasium 시드 규약과 이원화되어 있어, SB3가 `env.seed()` 계열로 제어하려 할 때 예상과 다르게 동작할 수 있다. |
| A-6 | 하 | [asv_grid_env.py:143-147](../src/envs/asv_grid_env.py#L143-L147) | `_sample_free_cell`이 rejection sampling 무한 루프다. `n_obstacles + 2 >= grid_size²`인 설정이면 영원히 멈추지 않는다. 방어 코드나 최대 시도 횟수가 필요. |
| A-7 | 하 | 설계 | 관측에 **장애물의 진행 방향/속도가 없다.** 단일 프레임으로는 동적 장애물의 접근 여부를 알 수 없어 원리적으로 부분 관측 문제다. 프레임 스태킹, 속도 벡터 추가, 또는 순환 정책이 필요하다. |

### B. 학습/평가 파이프라인

| # | 심각도 | 위치 | 내용 |
|---|---|---|---|
| B-1 | 중 | [train.py:43-53](../src/train.py#L43-L53) | 변수명 `policy_kwargs`가 SB3의 동명 인자(신경망 구조 지정)와 혼동된다. 실제로는 알고리즘 생성자 kwargs다. `algo_kwargs` 등으로 개명 권장. 또한 YAML에서 진짜 `policy_kwargs`(net_arch 등)를 지정할 경로가 없다. |
| B-2 | 중 | README / 노트북 | `python src/train.py`는 `sys.path[0]`이 `src/`가 되어 `from src.utils import ...`가 `ModuleNotFoundError`로 실패한다. `python -m src.train` 또는 `PYTHONPATH=.` 필요. README·`run_colab.ipynb` 양쪽 수정 대상. |
| B-3 | 중 | [evaluate.py:52-66](../src/evaluate.py#L52-L66) | 성공/충돌 판정을 **마지막 스텝의 `info`만으로** 한다. `truncated`로 끝난 에피소드도 정상 처리되지만, 루프 밖에서 `info`를 참조하는 구조라 `while` 본문이 한 번도 실행되지 않으면 `UnboundLocalError`가 난다(현 환경에서는 발생하지 않으나 취약). |
| B-4 | 중 | 설정 설계 | `dqn_easy`와 `ppo_medium`이 알고리즘과 난이도를 동시에 바꿔 **비교 실험으로서 교락**되어 있다. 알고리즘 비교용으로 `dqn_medium.yaml` / `ppo_easy.yaml`을 추가해 2×2를 채우는 것이 타당하다. |
| B-5 | 하 | [train.py:34](../src/train.py#L34) | `Monitor`에 파일 경로를 주지 않아 에피소드 단위 CSV 로그가 남지 않는다. `Monitor(env, filename=str(log_dir / "monitor"))`로 학습 곡선을 파일로 보존할 수 있다. |
| B-6 | 하 | [train.py](../src/train.py) 전반 | 학습 중 주기적 평가(`EvalCallback`)와 체크포인트(`CheckpointCallback`)가 없다. 장시간 학습이 중단되면 전량 손실이며, 최종 모델이 최고 성능 모델이라는 보장도 없다. |
| B-7 | 하 | 평가 설계 | 시드 1개(`seed: 0`)의 단일 런만 기록한다. RL은 시드 간 분산이 커서 다중 시드 평균 ± 표준편차가 사실상 필수다. `evaluate`가 CSV에 누적 append하는 구조라 다중 시드 확장 자체는 쉽다. |
| B-8 | 하 | [evaluate.py:87-98](../src/evaluate.py#L87-L98) | 그래프가 단일 런의 성공률/충돌률 막대 2개뿐이다. 알고리즘 간 비교 그래프나 학습 곡선은 없다. `results/figures/`가 비어 있는 상태. |

### C. 계통 B (`examples/`)

| # | 심각도 | 위치 | 내용 |
|---|---|---|---|
| C-1 | 상 | [gridworld_env_demo.py:391](../examples/gridworld_env_demo.py#L391) | **`moving_penalty`가 사실상 적용되지 않는다.** 충돌 시 에이전트는 이동하지 않으므로(L369) `grid_x, grid_y`는 **이전 위치**인데, `collided_with_moving`은 이 이전 위치를 장애물 위치와 비교한다. 따라서 거의 항상 False가 되어 이동 장애물과 부딪혀도 `fixed_penalty(-30)`가 적용된다. 의도한 `-50`과의 구분이 무력화된 상태 — 결과 해석에 직접 영향. 비교 대상은 `new_grid_x, new_grid_y`여야 한다. |
| C-2 | 중 | [gridworld_env_demo.py:291-293](../examples/gridworld_env_demo.py#L291-L293) | `seed_policy="fixed"`에서 `self.moving_obstacles = self.moving_init`은 **리스트 참조 대입**이다. 이후 `_move_obstacles`가 원소를 갱신하면 `moving_init`도 함께 변해 "초기 상태 복원"이 첫 에피소드 이후 무효가 된다. `copy.deepcopy` 또는 슬라이스 복사 필요. (현 프리셋은 모두 `"ep"`라 실사용 경로는 아님) |
| C-3 | 중 | [rl_agents_demo.py:391](../examples/rl_agents_demo.py#L391) | `STATE_SIZE = 2`로 **장애물을 관측할 수 없다.** 충돌회피 학습이라는 목표와 상태 표현이 근본적으로 불일치한다. 이 코드로 얻은 충돌률은 "회피 능력"이 아니라 "평균적으로 안전한 경로 학습" 결과로 해석해야 한다. |
| C-4 | 중 | `requirements.txt`, `environment.yml` | `tensorflow`, `pillow`가 어느 의존성 파일에도 없다. `tkinter`는 배포판에 따라 별도 설치가 필요하다. 계통 B를 문서에 남길 것이라면 `requirements-examples.txt`를 분리하는 편이 낫다. |
| C-5 | 하 | [rl_agents_demo.py:324-341](../examples/rl_agents_demo.py#L324-L341) | `_train_minibatch`가 `update()` **내부에서 정의된 `tf.function`**이다. 호출마다 새 함수 객체가 만들어져 그래프 리트레이싱이 반복되고 학습이 크게 느려진다. 메서드로 승격하거나 `__init__`에서 한 번만 생성해야 한다. |
| C-6 | 하 | [rl_agents_demo.py:193](../examples/rl_agents_demo.py#L193) | `Huber(delta=1.0)`을 학습 스텝 안에서 매번 새로 인스턴스화한다. `self.loss_fn`이 이미 있으므로 그것을 쓰면 된다. |
| C-7 | 하 | [rl_agents_demo.py:15](../examples/rl_agents_demo.py#L15) | `from gridworld_env_demo import ...`가 상대 경로 import라 `examples/` 디렉터리에서 실행할 때만 동작한다. |
| C-8 | 하 | [gridworld_env_demo.py:4,86-87](../examples/gridworld_env_demo.py#L86-L87) | `load_images()`가 `(None, None, None)`을 반환하고 `self.shapes`는 어디에도 쓰이지 않는다. `PIL` import도 그 때문에 불필요하다 — 죽은 코드. |
| C-9 | 하 | [gridworld_env_demo.py:239](../examples/gridworld_env_demo.py#L239) | 세이프존 판정에 `16`이 하드코딩되어 있다. `WIDTH`/`HEIGHT` 기반 상수여야 20×20 이외 크기에서도 성립한다. |
| C-10 | 하 | [gridworld_env_demo.py:177](../examples/gridworld_env_demo.py#L177) | 방향 상수 주석(`0:상, 1:하, 2:좌, 3:우`)이 실제 매핑(`0:상, 1:좌, 2:하, 3:우`)과 불일치. 동작은 정상이나 오독을 유발한다. |
| C-11 | 하 | [gridworld_env_demo.py:186-195](../examples/gridworld_env_demo.py#L186-L195) | 페널티 스케줄이 에피소드에 따라 보상 함수를 바꾼다(비정상 MDP). 의도된 커리큘럼이지만, 서로 다른 에피소드 구간의 리턴을 직접 비교할 수 없다는 점을 결과 해석 시 명시해야 한다. |
| C-12 | **상** | [rl_agents_demo.py:469-474](../examples/rl_agents_demo.py#L469-L474), [355-388](../examples/rl_agents_demo.py#L355-L388) | **평가가 탐욕 정책이 아니라 탐색 정책을 측정한다.** `_TRAINERS`가 평가용 행동 선택자로 학습에 쓰던 `select_action`을 **그대로** 넘기므로, `AgentDQN`/`AgentSARSA`는 평가 중에도 ε-greedy 무작위 행동을 계속한다. 실측: 2 에피소드 학습 후 같은 상태를 300회 질의하면 DQN은 ε=0.929로 행동이 거의 균등 분포(88/73/70/69), SARSA는 ε=0.994였다. 게다가 `AgentDQN.select_action`은 `self.total_steps += 1`을 수행하므로 **평가가 학습용 ε 스케줄 카운터를 오염**시킨다(실측 1200 → 1500). 보고된 `success_rate`/`collision_rate`는 학습된 정책의 성능이 아니다. `src/evaluate.py`가 `deterministic=True`를 쓰는 것과 대조된다. → 평가 전 `agent.epsilon = 0.0`으로 두거나, 탐욕 전용 선택 함수를 별도로 넘겨야 한다. A2C/PPO도 softmax 샘플링이라 결정론적이지 않다(정도는 덜함). |

### D. 저장소 관리

| # | 내용 |
|---|---|
| D-1 | `results/metrics.csv`에 **헤더만 있고 데이터가 없다** — 현재 저장소에 기록된 실험 결과가 없다. `results/figures/`, `docs/paper/`도 비어 있다. |
| D-2 | `notebooks/run_colab.ipynb` 첫 셀의 저장소 URL이 `<your-username>` 플레이스홀더 그대로다. |
| D-3 | 테스트 코드가 전혀 없다. 최소한 환경의 보상·종료 조건에 대한 단위 테스트(A-1, A-2 같은 엣지 케이스 포함)는 확보할 가치가 있다. |
| D-4 | README의 프로젝트 구조 트리에 `examples/`, `environment.yml`이 누락되어 실제 구조와 어긋난다. |

### 권장 처리 순서

1. **B-2** (실행 자체가 안 되는 문제 — [실측 확인됨](run-guide.md#부록--실행-검증-기록))
2. **C-12 / C-1** (보고된 수치를 무효화하는 버그 — C-12는 실측 확인됨)
3. **A-1 / A-2** (환경 정합성 — 지표 신뢰도의 전제)
4. **B-4 / B-7** (실험 설계 — 알고리즘 비교의 타당성)
5. 나머지 성능·정리 항목

---

## 8. 부록 — 파일별 인덱스

| 파일 | 줄 수 | 핵심 심볼 | 한 줄 요약 |
|---|---|---|---|
| [src/envs/asv_grid_env.py](../src/envs/asv_grid_env.py) | 189 | `ASVGridEnv`, `_ACTION_DELTAS` | Gymnasium 규약 ASV 충돌회피 그리드월드 |
| [src/envs/\_\_init\_\_.py](../src/envs/__init__.py) | 11 | `register("ASVGrid-v0")` | Gymnasium 레지스트리 등록 |
| [src/train.py](../src/train.py) | 63 | `main()`, `_ALGOS` | YAML → SB3 DQN/PPO 학습 |
| [src/evaluate.py](../src/evaluate.py) | 141 | `evaluate()`, `append_metrics_csv()`, `plot_metrics_bar()` | 정책 롤아웃 → 5개 지표 → CSV/PNG |
| [src/utils.py](../src/utils.py) | 37 | `load_config()`, `set_seed()`, `make_env()`, `run_name_from_config()` | 공통 유틸 4종 |
| [configs/dqn_easy.yaml](../configs/dqn_easy.yaml) | 29 | — | DQN / 10×10 / 200k 스텝 |
| [configs/ppo_medium.yaml](../configs/ppo_medium.yaml) | 29 | — | PPO / 16×16 / 500k 스텝 |
| [examples/gridworld_env_demo.py](../examples/gridworld_env_demo.py) | 437 | `Env`, `DIFF_PRESETS`, `_phi()`, `_penalty_mult()` | 김은서팀 Tkinter 20×20 환경 (셰이핑 + 난이도 프리셋) |
| [examples/rl_agents_demo.py](../examples/rl_agents_demo.py) | 512 | `QNet`, `ActorCritic`, `AgentSARSA/DQN/A2C/PPO`, `evaluate_policy()` | 손선아팀 TensorFlow 에이전트 4종 + 학습/평가 루프 |
| [notebooks/run_colab.ipynb](../notebooks/run_colab.ipynb) | 8 cells | — | Colab 실행 시나리오 |
| [src/envs/asv_ocean_env.py](../src/envs/asv_ocean_env.py) | 526 | `ASVOceanEnv` | 기후·해양 결합 연속제어 환경 ([9장](#9-asvoceanenv-설계-기록-기후해양-결합-연속제어-환경)) |
| [src/envs/ocean/fields.py](../src/envs/ocean/fields.py) | 311 | `ClimateRegime`, `OceanState`, `_SpectralGrid` | 기후 레짐 + FFT 스펙트럴 필드 생성기 |
| [src/envs/ocean/ship_dynamics.py](../src/envs/ocean/ship_dynamics.py) | 117 | `ShipParams`, `ShipState`, `step_ship()` | 3-DOF 노모토 선박 운동학 |
| [src/envs/ocean/traffic.py](../src/envs/ocean/traffic.py) | 100 | `TrafficManager`, `OtherShip` | 타선박 트래픽 (등속직선 + 단순 반응형) |
| [src/envs/ocean/rewards.py](../src/envs/ocean/rewards.py) | 73 | `closest_point_of_approach()`, `potential_shaping()` 외 | CPA/셰이핑/내항성/연료 보상 구성요소 |
| [src/envs/ocean/renderer.py](../src/envs/ocean/renderer.py) | 93 | `OceanRenderer` | matplotlib 렌더러 (quiver+contourf, rgb_array) |
| [configs/sac_ocean_calm.yaml](../configs/sac_ocean_calm.yaml) | 66 | — | SAC / ocean / 평온 레짐 / 300k 스텝 |
| [tests/](../tests/) | 445 | 44개 테스트 | 필드·동역학·보상·Env 통합 단위테스트 |
| [watch_ocean_policy.py](../watch_ocean_policy.py) | 82 | `main()` | ocean 정책 항적을 PNG 프레임으로 저장 |

---

## 9. ASVOceanEnv 설계 기록 (기후·해양 결합 연속제어 환경)

> 추가일: 2026-08-03. 1~8장이 다루는 기존 두 계통과 별개로, `src/`에 병렬 추가된 세 번째
> 세대의 환경이다. 기존 `ASVGridEnv`·`examples/`는 무변경. 실행 방법은
> [run-guide.md 6장](run-guide.md#6-코드-4-asvoceanenv--기후해양-결합-연속제어-시뮬레이터) 참고.
>
> **전용 기술 문서**: [ocean-simulator.md](ocean-simulator.md) — 물리 모델 상세, YAML 전체
> 레퍼런스, 튜닝 가이드, 그리고 **구현 후 전수 검토 결과**를 담고 있다. 검토에서 치명 2건
> (항력 500배 과대 계상으로 목표 도달 불가, 폭풍 레짐 완전 마비)과 심각 1건(셰이핑 γ<1의
> 무위도식 보상 유인)이 실측으로 확인·수정되었다 — 이 장의 9.4~9.5에 적힌 내용은 설계
> 의도이고, 최종 캘리브레이션 값과 검증 근거는 전용 문서 4장·9장이 기준이다.

### 9.1 동기와 확정 요구사항

`ASVGridEnv`는 이산 좌표·이산 행동의 추상화라 실제 자율운항에서 중요한 변수 — 해류 표류,
파고·바람에 의한 속도 저하와 안전운항한계, 선박의 관성/회두 지연 — 를 표현할 수 없다.
이를 보완하기 위해 다음 4가지가 요구사항으로 확정되었다.

| 결정 항목 | 선택 | 함의 |
|---|---|---|
| 데이터 소스 | 절차적 합성 생성 | 실측 API/다운로드 없음. 오프라인·시드 재현 가능 |
| 환경 요소 | 해류·파고/파향·바람 | 시정/안개는 범위 제외 |
| 운동 모델 | 연속 운동학 (Nomoto류) | 연속 행동공간 → DQN 불가, PPO/SAC 사용 |
| 공간 | 추상 연속 평면 | 실제 지리좌표·특정 해역 데이터 의존 없음 |

### 9.2 기후 vs 해양 — 2계층 구조

- **기후(Climate)** = 에피소드 시작 시 1회 샘플링되는 통계적 레짐. `CLIMATE_REGISTRY`에
  `calm`/`moderate`/`storm` 3종이 정의되어 있고, 각각 해류·풍속·파고의 평균/표준편차와
  방향 집중도(von Mises κ)를 갖는다. **수치는 실측 해양기상 통계가 아닌 임의 설계값**이다
  (절차적 합성 요구사항상 문제는 아니나 논문 인용 시 명시 필요).
- **해양(Ocean)** = 그 레짐이 하이퍼파라미터를 정하는 순간 필드. `OceanState`가 해류/바람
  벡터장과 파고 스칼라장을 소유하고, 에피소드 중 서서히 갱신한다.

관측에 순간 필드 값과 함께 기후 레짐 one-hot을 넣어, 정책이 레짐에 조건화된 행동(폭풍 레짐에서
더 보수적인 항로 등)을 학습할 수 있게 했다.

### 9.3 필드 생성 — numpy FFT 스펙트럴 합성

외부 노이즈 라이브러리 없이 구현했다: 랜덤 위상 + 가우시안 스펙트럼 → 역FFT로 공간적으로
매끄러운 Gaussian random field를 만들고(`_SpectralGrid`), 각 푸리에 모드를
Ornstein-Uhlenbeck 과정으로 갱신한다. 파장이 긴 모드는 느리게, 짧은 모드는 빠르게 변하도록
시정수를 파수에 반비례시켰다 — 대규모 기상계는 오래 지속되고 잔물결은 빨리 바뀌는 직관.

성능: 매 물리 스텝 FFT를 다시 하지 않는다. `OceanState.advance()`가 시간을 누적하다가
`update_interval_s`(기본 60초)를 넘을 때만 스냅샷을 갱신하고, 그 사이 위치 쿼리는
bilinear 보간(`_bilinear_sample`)으로 처리한다. 파향은 "바람이 파랑을 만든다"는 인과를 반영해
풍향 기준 약한 편차만 준다.

### 9.4 선박 동역학 — 3-DOF 간이 모델

상태 (x, y, ψ, u, r). 1차 Nomoto `T·dr/dt + r = K·δ`로 회두, 1차 지연으로 전진속도 수렴,
상대풍속²·파고² 비례 저항. **파고가 `hs_limit_m` 초과 시 저항이 10배 계수로 급증**하는 비선형
항이 있다 — 내항성능 한계의 물리적 표현이자, 보상의 seakeeping 페널티와 함께 "기상 회피
항로"를 학습하게 만드는 두 갈래 중 하나다. 해류는 힘이 아니라 대지속도에 더해지는 운동학적
표류로 단순화했다(정지 상태에서도 표류함 — 테스트로 검증됨).

Nomoto T/K, 항력계수 등은 실측 캘리브레이션 없는 정성적 값이다. `ASVGridEnv`도 같은 수준의
단순화 모델이므로 저장소 내 일관성은 유지된다.

### 9.5 보상 설계 (6항)

| 항 | 구현 | 근거 |
|---|---|---|
| 포텐셜 셰이핑 | `potential_shaping()` — φ(s)=−α·dist | `examples/gridworld_env_demo.py`의 검증된 패턴 재사용 (Ng et al. 불변성) |
| CPA 근접위험 | `closest_point_of_approach()` + `cpa_risk_penalty()` | 해사 표준 지표(dcpa/tcpa). 그리드 env의 "안전반경"의 연속판 |
| 내항성(seakeeping) | 파고의 `hs_limit_m` 초과분 비례 페널티 | 기후 결합의 실질적 의미 — 기상 회피 항로 학습 |
| 연료비용 | 스로틀²+러더²+역조류 비례 | weather routing(에너지 효율 항로) 연구 주제와 연결 |
| 종료 페널티 | 충돌 −100 / 좌초 −100 | 좌초 = 위험물 근접 또는 월드 경계 이탈 |
| 목표 보너스 | +100 | — |

`info["reward_breakdown"]`에 항별 기여도를 남겨 가중치 튜닝 시 관찰 가능하다. 초기 가중치는
실험적 조정이 필요한 추정값이다.

### 9.6 파이프라인 통합과 하위호환

- `utils.py::make_env()` — `env_config.pop("type", "grid")`로 분기. `type` 키가 없는 기존
  YAML은 자동으로 `grid` → **하위호환 보장** (스모크 회귀 테스트로 실측 확인).
- `train.py`/`evaluate.py` — `_ALGOS`에 `sac` 추가. `train.py`에 DQN+연속행동공간 사전 가드.
- `_get_info()`가 그리드 env와 키를 맞춰(`reached_goal`/`collision`/`min_obstacle_distance`)
  `evaluate.py`의 집계 로직을 공유한다. **좌초는 `collision`에 OR로 합산**되므로 ocean env의
  `collision_rate`는 "충돌+좌초율"이다 — 분리가 필요하면 `grounded` 키로 별도 집계 가능.

### 9.7 구현 중 실측으로 발견·수정한 문제

**`evaluate.py`/`watch_policy.py`의 `int(action)` 캐스팅** — 계획 단계에서 "무수정 재사용
가능"으로 판단했으나, `env.step(int(action))`이 이산 행동(스칼라) 전용이라 연속 행동(2차원
배열)에서 `TypeError`로 즉시 실패했다. `env.action_space`가 `Discrete`일 때만 캐스팅하도록
수정해 두 환경 모두와 호환시켰다. 코드 리뷰만으로는 놓치고 실제 실행에서 드러난 사례
([run-guide.md 부록 15번](run-guide.md#2차-asvoceanenv-신규-구현-2026-08-03)).

### 9.8 알려진 한계 (후속 연구 후보)

| # | 내용 |
|---|---|
| O-1 | **전방 예보가 공간적 lookahead뿐** — 진행방향 전방 지점의 "현재 스냅샷"만 관측에 제공. 시간적 예측(T초 뒤 필드)은 미구현. 폭풍 레짐 급변 시 부정확할 수 있음. 최근 두 스냅샷의 선형 외삽이 자연스러운 확장 |
| O-2 | 타선박 회피가 "전방 근접 시 소폭 변침" 수준 — COLREGs 미구현. 규정 준수 학습 연구로 확장 가능 |
| O-3 | 기후 레짐 3종의 수치가 임의 설계값 — 실측 통계(예: KMA 해양기상부이) 기반 캘리브레이션 여지 |
| O-4 | 보상 6항의 가중치 스케일이 초기 추정값 — `reward_breakdown` 관찰 기반 튜닝 필요 |
| O-5 | 후진 미지원(스로틀 0~1) — 접이안 시나리오에는 행동공간 확장 필요 |
| O-6 | 충돌 판정이 원형 근사(선박 길이 기준) — 선체 형상·침로 고려한 타원 도메인이 더 정확 |
