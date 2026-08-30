# 실행 안내

> 이 저장소의 코드를 **실제로 돌리기 위한** 문서다. 환경 준비, 코드 4종의 실행 방법,
> VS Code 설정, 자주 겪는 문제, 그리고 실행이 되는지 직접 확인한 기록을 담는다.
>
> 시뮬레이터가 어떻게 만들어졌고 어떻게 동작하는지는 [simulator.md](simulator.md),
> 실험 결과는 [experiments.md](experiments.md)를 보라.

## 목차

- [1. 한눈에 보기](#1-한눈에-보기)
- [2. 공통 준비 — 실행 환경 2개 분리](#2-공통-준비--실행-환경-2개-분리)
- [3. 코드 1 김은서팀 — Tkinter 시뮬레이터](#3-코드-1-김은서팀--tkinter-시뮬레이터)
- [4. 코드 2 손선아팀 — TensorFlow 에이전트 학습 + GUI](#4-코드-2-손선아팀--tensorflow-에이전트-학습--gui)
- [5. 코드 3 현재 파이프라인 — SB3 학습 + 시각화 스크립트](#5-코드-3-현재-파이프라인--sb3-학습--시각화-스크립트)
- [6. 코드 4 ASVOceanEnv — 기후·해양 결합 연속제어 시뮬레이터](#6-코드-4-asvoceanenv--기후해양-결합-연속제어-시뮬레이터)
- [7. VS Code에서 실행하기](#7-vs-code에서-실행하기)
- [8. 자주 겪는 문제와 해결](#8-자주-겪는-문제와-해결)
- [9. 실행 순서 추천](#9-실행-순서-추천)
- [부록 A — 실행 검증 기록](#부록-a--실행-검증-기록)
- [부록 B — 저장소 코드 계통 분석](#부록-b--저장소-코드-계통-분석)

---

## 1. 한눈에 보기

| | ① 김은서팀<br>`gridworld_env_demo.py` | ② 손선아팀<br>`rl_agents_demo.py` | ③ ASVGridEnv<br>`src/` (이산) | ④ ASVOceanEnv<br>`src/` (연속·기후/해양) |
|---|---|---|---|---|
| **역할** | 시뮬레이터(환경) 단독 | 에이전트 학습 + 평가 | 설정 기반 학습·평가 파이프라인 | 같은 파이프라인의 3번째 세대 환경 |
| **스택** | Tkinter + NumPy + Pillow | TensorFlow/Keras (① 환경을 사용) | Gymnasium + Stable-Baselines3 (PyTorch) | 동일 (신규 의존성 0개) |
| **쓸 환경** | `.venv-examples` | `.venv-examples` | `.venv` | `.venv` (③과 동일, 새 환경 불필요) |
| **시뮬레이터 실행** | `python gridworld_env_demo.py` | 학습 스크립트가 내부에서 생성 | 직접 실행 진입점 없음 → `watch_policy.py` | `watch_gui.py` (재생 뷰어) · `watch_ocean_policy.py` (PNG) |
| **학습** | ❌ 없음 (랜덤 정책만) | ✅ SARSA / DQN / A2C / PPO | ✅ DQN / PPO (이산) | ✅ PPO / A2C / SAC (연속) · DQN / SARSA (이산화 래퍼) |
| **GUI 시각화** | ✅ Tkinter 창 (기본 동작) | ✅ Tkinter 창 (학습·평가 모두) | ❌ 없음 — 터미널 ASCII 렌더만 | ✅ **Tkinter 재생 뷰어** (되감기·스크럽) + PNG |
| **결과 저장** | ❌ 없음 | ❌ **없음** (stdout 출력만) | ✅ 모델 `.zip` + CSV + PNG + TensorBoard | ✅ 동일 + 에피소드 기록(`results/records/`) |
| **헤드리스 실행** | 불가 (디스플레이 필요) | 불가 | 가능 | 가능 (기록까지. 재생 뷰어만 디스플레이 필요) |
| **실행 위치** | `examples/` 안에서 | `examples/` 안에서 (**필수**) | 저장소 **루트**에서 | 저장소 **루트**에서 |
| **실행 검증** | ✅ 통과 | ✅ 4종 전부 통과 | ✅ 학습·평가·시각화 통과 | ✅ 단위테스트 179개 + 실측 검증 통과 |

> **핵심 주의 5가지**
> 1. ①과 ②는 **한 세트**다. ②가 `from gridworld_env_demo import Env`로 ①을 가져다 쓴다.
> 2. ②는 **학습된 모델을 저장하지 않는다.** 프로세스가 끝나면 가중치가 사라진다. → [4.5절](#45-학습-결과-저장하기-코드-추가-필요) 참조
> 3. ③은 GUI가 없고, 게다가 `train.py`/`evaluate.py`가 **`render()`를 한 번도 호출하지 않는다.** 눈으로 보려면 [watch_policy.py](../watch_policy.py)를 쓴다. → [5.4절](#54-항적-시각화--watch_policypy) 참조
> 4. ②의 평가 지표는 **ε-greedy 탐색이 켜진 채로 측정된다.** 논문·보고서에 그대로 인용하면 안 된다. → [4.4절](#44-터미널-출력) 참조
> 5. ④(ASVOceanEnv)는 본래 연속 행동공간이라 DQN·SARSA를 바로 쓸 수 없다. `env.discretize`
>    설정으로 이산화 래퍼(러더 7단계 × 스로틀 3단계 = 21개 행동)를 씌우면 사용 가능하며,
>    래퍼 없이 시도하면 `train.py`가 명확한 에러로 막아준다. → [6장](#6-코드-4-asvoceanenv--기후해양-결합-연속제어-시뮬레이터) 참조

---

## 2. 공통 준비 — 실행 환경 2개 분리

①②는 **TensorFlow**, ③은 **PyTorch** 기반이고 NumPy 요구 버전이 서로 다르다
(TF 2.15는 NumPy 1.x, SB3 쪽은 NumPy 2.x로 해결됨). **환경을 반드시 분리해야 한다.**

### ✅ 이미 구성되어 있음

이 저장소에는 두 환경이 **venv로 생성되어 있고, 아래 [부록](#부록-a--실행-검증-기록)의 검증을
모두 통과**했다. 그대로 쓰면 된다. (둘 다 `.gitignore` 처리되어 저장소에는 올라가지 않는다.)

| 환경 | 경로 | 용도 |
|---|---|---|
| `.venv` | `.venv\Scripts\python.exe` | ③ `src/` 파이프라인 |
| `.venv-examples` | `.venv-examples\Scripts\python.exe` | ①② `examples/` 팀 코드 |

**설치된 실제 버전 (검증 완료):**

| 환경 | Python | 주요 패키지 |
|---|---|---|
| `.venv` | 3.11.9 | `stable-baselines3` 2.3.2 · `gymnasium` 0.29.1 · `torch` 2.13.0+cpu · `numpy` 2.4.6 · `matplotlib` 3.11.1 · `tensorboard` 2.21.0 |
| `.venv-examples` | 3.11.9 | `tensorflow` 2.15.1 · `keras` **2.15.0** · `numpy` 1.26.4 · `pillow` 12.3.0 · tkinter 8.6 |

사용할 때는 활성화하거나 인터프리터를 직접 지정하면 된다.

```powershell
# 활성화 방식
.\.venv\Scripts\Activate.ps1            # ③ 용
.\.venv-examples\Scripts\Activate.ps1   # ①② 용

# 또는 직접 지정 (활성화 불필요, 이 문서의 예시는 이 방식을 쓴다)
.\.venv\Scripts\python.exe -m src.train --config configs/dqn_easy.yaml
```

### Python 버전 — 3.11을 써야 한다 (중요)

**Python 3.13에서는 두 환경 모두 구성할 수 없다.**

| | 3.11 | 3.12 | 3.13 |
|---|---|---|---|
| `tensorflow` 2.15 (Keras 2) | ✅ | ❌ (2.16+ 필요 = Keras 3) | ❌ |
| `stable-baselines3` 2.3.2 | ✅ | ✅ | ⚠️ 일부 의존성 휠 부재 |

②의 코드는 **Keras 2** API 기준으로 작성되었다. TF 2.16부터 `tensorflow.keras`가 Keras 3로
바뀌면서 `Model` 서브클래싱 + `tf.function` + `set_weights` 조합의 동작이 달라지므로,
**TF 2.15.1(= Keras 2.15)을 네이티브로 쓸 수 있는 Python 3.11**이 가장 안전하다.
실제로 3.11 + TF 2.15.1 조합에서 4개 에이전트가 모두 정상 동작했다.

부득이 TF 2.16+를 써야 한다면 다음으로 우회할 수 있다(이 저장소에서는 불필요).

```powershell
pip install tf-keras
$env:TF_USE_LEGACY_KERAS = "1"
```

### 환경을 처음부터 다시 만들려면

```powershell
# Python 3.11 설치 (없는 경우)
winget install --id Python.Python.3.11 -e --scope user

# ③ src/ 용
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# ①② examples/ 용 — requirements.txt에 없는 의존성을 직접 설치
py -3.11 -m venv .venv-examples
.\.venv-examples\Scripts\python.exe -m pip install "tensorflow==2.15.1" "numpy<2" pillow
```

`examples/`에 필요한 3개 패키지는 **어느 의존성 파일에도 없다.**

| 패키지 | 필요한 이유 |
|---|---|
| `tensorflow==2.15.1` | ② 에이전트 전체 (`QNet`, `ActorCritic`, 학습 루프). Keras 2 API 사용 |
| `numpy<2` | TF 2.15가 NumPy 2.x와 호환되지 않음 (1.26.4로 해결됨) |
| `pillow` | ①의 `from PIL import ImageTk, Image` — **import 시점에 즉시 필요**하다. 실제로 이미지를 쓰진 않지만 없으면 `ImportError`로 실행 자체가 안 된다 |
| `tkinter` | ①의 GUI. python.org 3.11 설치본에 포함되어 있다(8.6 확인) |

**tkinter 확인:**

```powershell
.\.venv-examples\Scripts\python.exe -c "import tkinter; tkinter.Tk(); print('tkinter OK', tkinter.TkVersion)"
```

빈 창이 잠깐 떴다가 `tkinter OK 8.6`이 출력되면 정상이다. Linux라면 `sudo apt install python3-tk`가 필요하다.

> **GPU 참고**: 이 코드의 신경망은 `Dense(256)→Dense(128)` 수준이라 **CPU로 충분**하다.
> Windows 네이티브 TF는 2.10 이후 GPU를 지원하지 않으므로(WSL2 필요) GPU 설정에 시간을 쓸 필요 없다.
> 설치된 `torch`도 CPU 빌드(`2.13.0+cpu`)다.

> **conda 대안**: `environment.yml`(python=3.10)로도 ③ 환경을 만들 수 있다.
> 다만 이 머신에는 conda가 설치되어 있지 않아 venv 방식으로 구성했다.

---

## 3. 코드 1 김은서팀 — Tkinter 시뮬레이터

> 대상 파일: [examples/gridworld_env_demo.py](../examples/gridworld_env_demo.py) · 실행 환경: `.venv-examples`

**학습 기능은 없다.** 환경 그 자체이며, 단독 실행하면 랜덤 정책으로 시뮬레이터가 어떻게
움직이는지 GUI로 보여준다. 팀 ②의 학습을 돌리기 전에 **환경이 정상 동작하는지 확인하는 용도**로 먼저 실행해 보면 좋다.

### 3.1 실행

```powershell
cd examples
..\.venv-examples\Scripts\python.exe gridworld_env_demo.py
```

Tkinter 창(600 × 650 px)이 열리고, 빨간 사각형이 무작위로 움직이기 시작한다.
**종료는 창을 닫으면 된다.**

> ✅ **검증 완료** — 창이 정상적으로 열리고 20초간 안정적으로 실행됨을 확인했다.
> 다만 기본 설정(`hard`, `render_speed=0.1`, `delay_ms=100`)에서는 **20초 안에 에피소드가
> 하나도 끝나지 않아 터미널 출력이 비어 있다.** 초당 약 5스텝이라 600스텝 에피소드에
> 2분이 걸리기 때문이다. 바로 결과를 보고 싶으면 아래 [3.4절](#34-난이도속도-바꾸기)에서 속도를 올려야 한다.

### 3.2 GUI 화면 읽는 법

```
┌──────────────────────────────┐
│ ■(빨강)                      │  ← 에이전트(ASV), 시작점 (0,0) 좌상단
│    ■(회색)   ●(보라)          │
│         ■(회색)               │
│   ●(보라)         ■(회색)     │
│                              │
│                       ●(금색) │  ← 목표 지점, 고정 (19,19) 우하단
└──────────────────────────────┘
```

| 도형 | 색 | 의미 |
|---|---|---|
| 사각형 | 빨강 (테두리 진빨강) | 에이전트 = 자율운항선박(ASV) |
| 원 | 금색 (테두리 주황) | 목표 지점 |
| 사각형 | 회색 (테두리 검정) | **고정** 장애물 (암초·부표) |
| 원 | 보라 (테두리 진보라) | **이동** 장애물 (타 선박) |
| 선 | 연회색 | 20×20 그리드 라인 |

- 그리드는 20×20, 한 칸 30px (`UNIT`)
- 시작점 `(0,0)`과 목표점 `(19,19)`는 **고정**이다 (③과 달리 매번 랜덤이 아니다)
- 이동 장애물은 시작점·목표점 주변 3칸(세이프존)에 들어오지 않는다 — 봉쇄 방지 장치
- **충돌해도 에피소드가 끝나지 않는다.** 에이전트가 제자리에 머무를 뿐이라, 화면상으로는
  "벽에 막힌 것처럼" 보인다. 한 에피소드에서 여러 번 충돌할 수 있다

### 3.3 터미널 출력

에피소드가 끝날 때마다 한 줄씩 나온다.

```
[episode 1] done -> state=[7, 12], reward=-13.99, collisions=5
[episode 2] done -> state=[19, 19], reward=86.01, collisions=2
```

`collisions`가 그 에피소드의 누적 충돌 횟수다. 랜덤 정책이라 목표(`[19, 19]`)에
도달하는 일은 거의 없다 — 정상이다.

### 3.4 난이도·속도 바꾸기

파일 맨 아래 `if __name__ == "__main__":` 블록
([gridworld_env_demo.py:428-437](../examples/gridworld_env_demo.py#L428-L437))의
`Env()` 인자를 수정한다.

```python
if __name__ == "__main__":
    env = Env(difficulty="easy",       # "easy" | "medium" | "hard"  (기본값: "hard")
              seed=1,                  # 장애물 배치 시드
              render_speed=0.05,       # 스텝당 sleep(초). 작을수록 빠름
              max_episode_steps=600)   # 에피소드 상한
    env.reset()
    run_random_policy(env, delay_ms=50)   # Tk 이벤트 간격(ms). 작을수록 빠름
    env.mainloop()
```

| 난이도 | 고정 장애물 | 이동 장애물 | 장애물 이동 주기 |
|---|---|---|---|
| `easy` | 10 | 4 | 4스텝마다 |
| `medium` | 15 | 6 | 2스텝마다 |
| `hard` | 20 | 8 | **매 스텝** |

> ⚠️ 단독 실행 시 기본 난이도가 **`hard`**다. 처음 보는 거라면 `difficulty="easy"`로 낮추는 편이 흐름을 파악하기 좋다.

**속도는 두 곳이 곱해진다**: `step()` 안의 `time.sleep(render_speed)` +
`run_random_policy`의 `env.after(delay_ms)`. 기본값(0.1초 + 100ms)이면 초당 약 5스텝이라
600스텝 에피소드에 2분이 걸린다. 빠르게 보고 싶으면 **둘 다** 줄여야 한다.

---

## 4. 코드 2 손선아팀 — TensorFlow 에이전트 학습 + GUI

> 대상 파일: [examples/rl_agents_demo.py](../examples/rl_agents_demo.py) · 실행 환경: `.venv-examples`

①의 환경 위에서 **4가지 알고리즘을 직접 구현**해 학습시킨다. 학습 과정이 GUI로 실시간 표시된다.

### 4.1 실행

```powershell
cd examples          # ★ 반드시 examples/ 안에서. from gridworld_env_demo import ... 때문
..\.venv-examples\Scripts\python.exe rl_agents_demo.py --agent dqn --difficulty easy --episodes 100
```

> ✅ **검증 완료** — `sarsa` / `dqn` / `a2c` / `ppo` **4종 모두 정상 종료**(exit 0)를 확인했다.
> 시작 시 `WARNING:tensorflow: ... is deprecated` 경고가 두어 줄 나오는데, TF 2.15의 내부
> 호환성 경고이며 **무시해도 된다.** 없애려면 실행 전 `$env:TF_CPP_MIN_LOG_LEVEL = "3"`.

| 옵션 | 선택지 | 기본값 | 설명 |
|---|---|---|---|
| `--agent` | `sarsa` \| `dqn` \| `a2c` \| `ppo` | `dqn` | 학습할 알고리즘 |
| `--difficulty` | `easy` \| `medium` \| `hard` | `easy` | 환경 난이도 |
| `--episodes` | 정수 | `50` | 학습 에피소드 수 |
| `--eval-episodes` | 정수 | `5` | 학습 후 평가 에피소드 수 |

### 4.2 에피소드 수는 몇으로 잡아야 하나

**기본값 50은 탐색 스케줄을 끝내기에도 부족하다.** 알고리즘별 탐색 감소 설정에서 역산한 최소치는 다음과 같다.

| 에이전트 | 탐색 감소 설정 | 감소 완료에 필요한 최소 에피소드 | 권장 |
|---|---|---|---|
| `sarsa` | ε: 1.0 → 0.10, **40 에피소드**에 걸쳐 코사인 감소 | 40 | **80 이상** |
| `dqn` | ε: 1.0 → 0.05, **20,000 스텝**에 걸쳐 선형 감소 | 약 34 (600스텝/에피소드 기준) | **100 이상** |
| `a2c` | 엔트로피 보너스 0.01로 탐색 유지 | — | **200 이상** |
| `ppo` | 엔트로피 보너스 **0.0** (꺼져 있음) | — | **200 이상** |

`sarsa`와 `ppo`는 구조적으로 느리다 — SARSA는 **매 스텝** TF 그래프를 호출해 샘플 1개로 갱신하고,
PPO는 `update()` 안에서 `tf.function`을 매번 새로 정의해 그래프 리트레이싱이 반복된다. 처음에는 `--agent dqn --difficulty easy`로 시작하는 것을 권한다.

### 4.3 GUI 동작 — 학습 중에도 창이 뜬다

`Env`가 `tk.Tk`를 **상속**하므로 창을 끄고 학습할 수 있는 옵션이 없다. 대신 `main()`이
단계별로 렌더 속도를 바꾼다 ([rl_agents_demo.py:495-499](../examples/rl_agents_demo.py#L495-L499)).

| 단계 | `render_speed` | 화면 |
|---|---|---|
| 학습 | `0.0` | 창은 떠 있고 갱신되지만 지연 없이 최대 속도로 진행 — 매우 빠르게 깜빡인다 |
| 평가 | `0.05` | 눈으로 따라갈 수 있는 속도로 감속 |

**평가가 끝나면 `finally: env.destroy()`로 창이 즉시 닫힌다.** 마지막 화면을 보고 싶다면
평가 직후에 `input()`을 넣거나 `--eval-episodes`를 늘려서 관찰 시간을 확보해야 한다.

### 4.4 터미널 출력

학습 중 10 에피소드마다 진행 상황이 찍힌다(`log_every=10`).

```
=== DQN 학습 시작 (100 episodes, difficulty=easy) ===
[DQN] episode 10/100 return=-412.3 eps=0.851
[DQN] episode 20/100 return=-288.7 eps=0.703
...
=== DQN 평가 (5 episodes) ===
avg_return=45.20 success_rate=60.00% avg_collisions=1.40 collision_rate=40.00%
```

| 최종 지표 | 의미 |
|---|---|
| `avg_return` | 에피소드 누적 보상 평균 (셰이핑 항 포함) |
| `success_rate` | 목표 `(19,19)` 도달 에피소드 비율 |
| `avg_collisions` | **에피소드당 평균 충돌 횟수** (충돌해도 에피소드가 안 끝나므로 1보다 클 수 있음) |
| `collision_rate` | 1회 이상 충돌한 에피소드 비율 |

> 🚨 **이 지표들을 그대로 인용하면 안 된다.** 평가 단계에서 학습 때 쓰던 `select_action`을
> 그대로 사용하므로 **ε-greedy 무작위 탐색이 꺼지지 않는다**
> (실측 확인).
> 2 에피소드 학습 직후 DQN의 ε는 **0.929**로, 같은 상태에서 행동이 거의 균등 분포(88/73/70/69)로
> 나왔다. 즉 측정된 것은 학습된 정책이 아니라 "거의 무작위 정책"이다.
> 실제로 검증 실행에서 DQN이 `success_rate=100%`와 `avg_collisions=37`을 동시에 보고했는데,
> 이는 정책 성능이 아니라 무작위 행보의 결과다. 평가 직전에 `agent.epsilon = 0.0`을 넣어야
> 의미 있는 수치가 나온다.
>
> `return` 값끼리 비교할 때도 주의: 충돌 페널티가 에피소드 진행에 따라 최대 3배까지 커지는
> 스케줄이 걸려 있어, 초반 에피소드와
> 후반 에피소드의 리턴을 같은 잣대로 비교할 수 없다.

### 4.5 학습 결과 저장하기 (코드 추가 필요)

**이 코드에는 모델 저장 로직이 전혀 없다.** 학습이 끝나면 평가만 하고 프로세스가 종료되며,
가중치는 그대로 사라진다. 재사용하려면 `main()`의 학습 직후에 다음을 추가한다.

```python
# main() 안, train_fn(env, agent, args.episodes) 바로 다음 줄에

os.makedirs("../results/models", exist_ok=True)
tag = f"{args.agent}_{args.difficulty}"
if args.agent in ("sarsa",):
    agent.model.save_weights(f"../results/models/{tag}.weights.h5")
elif args.agent == "dqn":
    agent.q.save_weights(f"../results/models/{tag}.weights.h5")
else:  # a2c, ppo — ActorCritic
    agent.model.save_weights(f"../results/models/{tag}.weights.h5")
print(f"가중치 저장: ../results/models/{tag}.weights.h5")
```

에이전트마다 신경망을 담는 속성 이름이 다르다는 점에 주의: `AgentDQN`은 `.q`(+ `.q_target`),
나머지 셋은 `.model`이다. 나중에 불러올 때는 동일한 `state_size`/`action_size`로 객체를
만든 뒤 `load_weights()`를 호출하면 된다.

### 4.6 학습을 더 빠르게 (선택)

GUI 갱신이 병목이다. `main()`에서 학습 직전에 렌더를 사실상 끄면 크게 빨라진다.

```python
# 학습 구간에서만 적용
env.render_speed = 0.0
env.render = lambda: None          # ★ Tk 갱신 자체를 건너뜀
train_fn(env, agent, args.episodes)

# 평가 전 원복
import types
env.render = types.MethodType(type(env).render, env)
env.render_speed = 0.05
```

**트레이드오프**: `self.update()`가 호출되지 않으므로 학습 동안 창이 "응답 없음" 상태로 보인다.
계산은 정상 진행되며 평가 단계에서 정상으로 돌아온다. 진행 상황은 터미널 로그로 확인하면 된다.

`reset()`에도 `time.sleep(0.1)`이 고정으로 들어 있어
([gridworld_env_demo.py:282](../examples/gridworld_env_demo.py#L282)) 에피소드당 0.1초가
추가된다. 200 에피소드면 20초 — 급하면 이 줄도 함께 손봐야 한다.

### 4.7 재현성에 대한 주의

`Env.__init__`이 `np.random.seed(seed)`로 **NumPy 전역 시드**를 건드린다. 이 시드가 장애물 배치뿐
아니라 에이전트의 ε-greedy 탐색 난수까지 함께 좌우한다. 반면 **TensorFlow 가중치 초기화는 시드가
고정되어 있지 않다.** 따라서 같은 명령을 두 번 돌려도 결과가 완전히 같지는 않다.
엄밀한 재현이 필요하면 `main()` 시작부에 `tf.random.set_seed(...)`를 추가해야 한다.

---

## 5. 코드 3 현재 파이프라인 — SB3 학습 + 시각화 스크립트

> 대상 디렉터리: [src/](../src/) · 실행 환경: `.venv`

Gymnasium 표준 환경 + Stable-Baselines3. **GUI가 없는 대신** 설정 파일로 실험을 관리하고
지표·모델·TensorBoard 로그를 자동 저장한다.

### 5.1 학습

```powershell
# ★ 저장소 루트에서, 반드시 -m 모듈 형태로
.\.venv\Scripts\python.exe -m src.train --config configs/dqn_easy.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/ppo_medium.yaml
```

> ⚠️ **실측 확인됨** — README에 적힌 `python src/train.py --config ...`는 **동작하지 않는다.**
>
> ```
> File "D:\rl-asv-collision-avoidance\src\train.py", line 10, in <module>
>     from src.utils import load_config, make_env, run_name_from_config, set_seed
> ModuleNotFoundError: No module named 'src'
> ```
>
> 저장소 루트가 `sys.path`에 들어가지 않기 때문이다.
> `-m` 형태를 쓰거나 `$env:PYTHONPATH = "."`를 설정해야 한다. 같은 문제가
> `src/evaluate.py`와 `notebooks/run_colab.ipynb`에도 그대로 있다.

산출물:
- `results/models/<run_name>.zip` — 학습된 모델
- `results/logs/<run_name>/` — TensorBoard 로그

`<run_name>`은 설정 파일명에서 나온다 (`configs/dqn_easy.yaml` → `dqn_easy`).

### 5.2 학습 곡선 보기 (TensorBoard)

```bash
tensorboard --logdir results/logs
# 브라우저에서 http://localhost:6006
```

이것이 ③에서 제공되는 **유일한 실시간 시각화**다. 에피소드 리턴/길이, 손실, 탐색률 등을 볼 수 있다.

### 5.3 평가

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --config configs/dqn_easy.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/dqn_easy.yaml --n-episodes 200
.\.venv\Scripts\python.exe -m src.evaluate --config configs/dqn_easy.yaml --model-path results/models/dqn_easy.zip
```

산출물:
- `results/metrics.csv` — **한 줄 append** (여러 실험이 시계열로 누적된다)
- `results/figures/<run_name>_eval.png` — 성공률/충돌률 막대그래프

> ✅ **검증 완료** — 학습 → 모델 저장 → 평가 → CSV 추가 → PNG 생성까지 전 체인이 동작한다.
> 이 두 경로는 **YAML의 `output:` 블록과 무관하게 하드코딩**되어 있으므로
> (`Path("results/metrics.csv")`, `Path("results/figures")`), 실행 위치가 저장소 루트가
> 아니면 엉뚱한 곳에 파일이 생긴다.

### 5.4 항적 시각화 — `watch_policy.py`

`ASVGridEnv`에 `render()`가 구현되어 있지만 **`train.py`와 `evaluate.py` 어디에서도 호출하지
않는다.** 게다가 Tkinter GUI가 아니라 터미널 ASCII 출력이다. 정책이 실제로 어떻게 움직이는지
보려면 저장소 루트의 [watch_policy.py](../watch_policy.py)를 쓴다.

```powershell
# 저장소 루트에서 (루트에서 실행해야 src import가 해결된다)
.\.venv\Scripts\python.exe watch_policy.py --config configs/dqn_easy.yaml
.\.venv\Scripts\python.exe watch_policy.py --config configs/ppo_medium.yaml --seed 7 --delay 0.5
.\.venv\Scripts\python.exe watch_policy.py --config configs/dqn_easy.yaml --episodes 3 --delay 0
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--config` | (필수) | YAML 설정. `algo`와 `env` 블록을 읽는다 |
| `--model-path` | 설정의 `output.model_path` | 모델 `.zip` 경로 |
| `--seed` | `123` | 에피소드 시드. 바꾸면 다른 배치가 나온다 |
| `--delay` | `0.3` | 스텝당 대기(초). `0`이면 즉시 |
| `--episodes` | `1` | 관찰할 에피소드 수 (시드는 `seed + i`) |

`evaluate.py`와 동일하게 `deterministic=True`로 행동을 뽑으므로, 여기서 보이는 항적이
평가 지표를 만든 바로 그 정책의 행동이다.

**실제 출력** (8×8 검증 설정, 시작 시점과 종료 시점):

```
===== 에피소드 1/1 (seed=5) =====
A=에이전트  G=목표  #=정적장애물  o=동적장애물
........
G....A..
........
...#....
........
.....#..
........
.......o

step=  1  reward= -0.01  누적=   -0.01  최근접거리=2
...
step=  5  reward= +9.99  누적=   +9.95  최근접거리=3
........
A.......
........
...#....
........
.....#..
........
.......o

=== 종료: 목표 도달 (5스텝, 누적보상 +9.95) ===
```

**심볼**: `A`=에이전트(ASV), `G`=목표, `#`=정적 장애물, `o`=동적 장애물, `.`=빈 셀.
y축은 위로 증가하도록 뒤집어 출력되므로 해도(海圖) 감각과 일치한다.
에이전트가 목표 셀에 도달하면 `G` 위에 `A`가 덮여 그려진다(마지막 프레임의 `A` 위치가 원래 `G` 자리).

> `render_mode="ansi"`로 주면 출력 대신 문자열이 반환된다. 프레임을 리스트로 모아 파일로 저장하거나
> 애니메이션으로 만들 때 쓸 수 있다.

### 5.5 ③에 GUI가 필요하다면

현재 구조에서 선택지는 세 가지다.

| 방법 | 난이도 | 비고 |
|---|---|---|
| 위 ASCII 스크립트 | 낮음 | 즉시 사용 가능. 헤드리스·SSH 환경에서도 동작 |
| matplotlib 애니메이션 추가 | 중간 | `evaluate.py`가 이미 matplotlib에 의존하므로 새 의존성 없음. 항적을 PNG/GIF로 저장 가능 |
| 김은서팀 Tkinter 렌더러 이식 | 높음 | ①의 `_build_canvas`/`canvas.move` 로직을 `ASVGridEnv.render()`에 연결. 두 팀 코드의 장점 결합 |

> 두 번째 옵션(matplotlib 애니메이션)은 이미 아래 [코드 4](#6-코드-4-asvoceanenv--기후해양-결합-연속제어-시뮬레이터)에서
> `ASVOceanEnv` 전용으로 구현되어 있다. `ASVGridEnv`에도 같은 방식을 적용할 수 있다.

---

## 6. 코드 4 ASVOceanEnv — 기후·해양 결합 연속제어 시뮬레이터

> 대상 파일: [src/envs/asv_ocean_env.py](../src/envs/asv_ocean_env.py),
> [src/envs/ocean/](../src/envs/ocean/) · 실행 환경: `.venv` (③과 동일, **새 환경 불필요**)

③(`ASVGridEnv`)과 나란히 존재하는 세 번째 세대의 환경이다. 이산 좌표·이산 행동 대신
**연속 좌표·연속 행동**(러더각/스로틀)을 쓰고, 선박은 1차 노모토 모델로 관성·회두 지연을
갖는다. 기후(에피소드 단위 통계적 레짐: 평온/보통/폭풍)가 해양(에피소드 중 서서히 변하는
순간 필드: 해류·바람·파고)의 하이퍼파라미터를 정하는 2계층 구조다.

> 📘 **전용 기술 문서: [simulator.md](simulator.md)** — 물리 모델·MDP 명세·
> YAML 전체 레퍼런스·보상 튜닝 가이드, 그리고 구현 검토 결과(수정된 문제 3건과 알려진
> 한계 12건)를 담고 있다. 이 절은 실행 절차만 다룬다. 설계 경위는
> [simulator.md 9장](simulator.md#4-설계-결정) 참고.

### 지원 알고리즘과 설정 파일

| 설정 파일 | 알고리즘 | 행동 | 비고 |
|---|---|---|---|
| `sac_ocean_calm.yaml` | SAC | 연속 | 기본·권장 |
| `ppo_ocean_calm.yaml` | PPO | 연속 | 대조군 |
| `ppo_ocean_calm_discrete.yaml` | PPO | 이산 21 | **대조군 — 행동 표현 효과 분리용** |
| `dqn_ocean_calm.yaml` | DQN | 이산 21 | 이산화 래퍼 필요 |
| `sarsa_ocean_calm.yaml` | Expected SARSA | 이산 21 | 이산화 래퍼 필요 |

5개 설정의 `env` 블록은 `discretize` 유무를 빼면 **완전히 동일**하다(테스트로 강제).
`dqn`/`sarsa`는 하이퍼파라미터까지 같아 **`algo` 한 줄만 다르다.**

```powershell
# 이산 제어 (가치기반)
.\.venv\Scripts\python.exe -m src.train    --config configs/sarsa_ocean_calm.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/sarsa_ocean_calm.yaml

# 5개를 모두 돌리면 results/metrics.csv에 나란히 누적되어 바로 비교할 수 있다
```

> ⚠️ 가치기반(`dqn`/`sarsa`)을 `discretize` 없이 쓰면 `train.py`가 시작 전에 차단하고
> 해결 방법을 알려준다. 배경과 설계 근거는
> [simulator.md 7.1~7.2절](simulator.md#111-이산-행동-옵션--envdiscretize) 참고.

**③과 마찬가지로 GUI가 없다** — `train.py`/`evaluate.py`는 `render()`를 호출하지 않는다.
대신 matplotlib 기반 렌더러가 있어([src/envs/ocean/renderer.py](../src/envs/ocean/renderer.py)),
정책의 항적을 PNG로 저장해 볼 수 있다(아래 6.4절).

### 6.1 새 의존성 없음 — `.venv`를 그대로 쓴다

`ASVOceanEnv`는 numpy FFT 기반 필드 생성만 쓰고 외부 패키지를 추가로 요구하지 않는다.
③에서 이미 만든 `.venv`(gymnasium + stable-baselines3 + torch)를 그대로 쓰면 된다.
유일하게 추가된 것은 `tests/` 실행용 `pytest`이며, 시뮬레이터 자체와는 무관하다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # pytest 한 줄 추가됨
```

### 6.2 학습 — SAC (연속 행동공간)

DQN은 이산 행동공간만 지원하므로 쓸 수 없다. `PPO` 또는 `SAC`을 쓴다 — 대표 설정
[configs/sac_ocean_calm.yaml](../configs/sac_ocean_calm.yaml)은 평온 레짐 고정, SAC 알고리즘이다.

```powershell
.\.venv\Scripts\python.exe -m src.train --config configs/sac_ocean_calm.yaml
```

> ✅ **검증 완료** — 초단기 스모크 설정(`total_timesteps: 600`)으로 실행해 4 에피소드,
> 약 112 fps로 정상 학습·저장까지 확인했다. 실제 논문/보고서용 실험은
> `configs/sac_ocean_calm.yaml`의 `total_timesteps: 300000` 그대로(또는 더 길게) 돌려야 한다 —
> SAC는 리플레이 버퍼가 어느 정도 채워져야(`learning_starts`) 의미 있는 정책이 나온다.

**DQN으로 실행하면 어떻게 되는지** (`train.py`가 사전에 막는다). `algo: dqn`인 채로
`env.type: ocean` 설정을 돌리면 학습 시작 전에 다음 에러로 즉시 중단된다(실측 확인됨):

```
ValueError: DQN은 이산 행동공간(Discrete)만 지원합니다. 연속 행동공간(ocean env 등)에는
ppo 또는 sac을 사용하세요.
```

### 6.3 평가

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --config configs/sac_ocean_calm.yaml
```

산출물은 ③과 동일한 위치·형식이다 — `results/metrics.csv`에 한 줄 추가, `results/figures/`에
성공률/충돌률 막대그래프.

> ⚠️ **구현 중 실측으로 발견한 문제**: 원래 `src/evaluate.py`는 `env.step(int(action))`로
> 행동을 정수로 캐스팅했는데, 이는 `ASVGridEnv`의 이산 행동(스칼라)에만 맞는 코드였다.
> `ASVOceanEnv`의 연속 행동(2차원 배열)에 그대로 적용하면
> `TypeError: only 0-dimensional arrays can be converted to Python scalars`로 즉시 실패했다.
> `env.action_space`가 `Discrete`일 때만 `int()` 캐스팅을 하도록 고쳐 두 환경 모두와
> 호환되게 했다 — 계획 단계에서는 "무수정으로 재사용 가능"이라 판단했던 부분인데, 실제로
> 돌려보고서야 드러난 차이다. `watch_policy.py`도 같은 이유로 함께 고쳤다.

### 6.4 항적 시각화 — `watch_ocean_policy.py`

연속 좌표라 `watch_policy.py`의 ASCII 렌더가 맞지 않는다. 대신
[watch_ocean_policy.py](../watch_ocean_policy.py)가 매 N스텝마다 matplotlib 프레임을 PNG로 저장한다.

```powershell
.\.venv\Scripts\python.exe watch_ocean_policy.py --config configs/sac_ocean_calm.yaml
.\.venv\Scripts\python.exe watch_ocean_policy.py --config configs/sac_ocean_calm.yaml --seed 7 --every 10
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--config` | (필수) | YAML 설정 |
| `--model-path` | 설정의 `output.model_path` | 모델 `.zip` 경로 |
| `--seed` | `123` | 에피소드 시드 |
| `--out-dir` | `results/figures/ocean_watch` | PNG 저장 폴더 |
| `--every` | `5` | N스텝마다 한 장씩 저장 |

**실제 저장된 프레임** (스모크 설정, 8번째 저장 프레임):

파고(등고선, 파란색이 짙을수록 높음), 해류·바람(옅은 청록/회색 quiver), 정적 위험물(▲),
타선박(●, 헤딩 화살표), 목표(★), ASV(●, 빨간 헤딩 화살표)가 모두 올바르게 표시됨을
실제 실행으로 확인했다.

### 6.5 GUI 재생 뷰어 — `watch_gui.py`

`watch_ocean_policy.py`는 한 번 흘려보내면 끝이라 **실패한 에피소드를 되감을 수 없다.**
[watch_gui.py](../watch_gui.py)는 정책을 먼저 굴려 기록해 두고(`results/records/`)
그 기록을 재생하는 Tkinter 창을 띄운다. 신규 의존성은 없다(tkinter는 표준 라이브러리).

```powershell
# 기록이 없으면 만들고 GUI를 연다
.\.venv\Scripts\python.exe watch_gui.py --config configs/a2c_ocean_calm_600k.yaml --train-seed 0

# 이미 만들어 둔 기록만 열기
.\.venv\Scripts\python.exe watch_gui.py --records results/records/a2c_ocean_calm_600k_s0

# 600k 학습의 300k 체크포인트 정책 보기
.\.venv\Scripts\python.exe watch_gui.py --config configs/sarsa_ocean_calm_600k.yaml --train-seed 1 --at-step 300000
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--config` | — | YAML 설정 (`--records`와 둘 중 하나 필수) |
| `--records` | — | 기록 폴더를 바로 연다 |
| `--train-seed` | 설정의 `seed` | 학습에 쓴 시드 (모델 경로의 `_s{seed}` 해석) |
| `--at-step` | 없음 | 체크포인트 정책 재생 |
| `--episodes` | `10` | 기록할 에피소드 수 |
| `--rerecord` | 꺼짐 | 기록이 있어도 다시 만든다 |
| `--no-gui` | 꺼짐 | 기록만 하고 창은 띄우지 않는다 |

**조작:** `Space` 재생/정지 · `←` `→` 한 프레임씩 · 하단 슬라이더로 임의 지점 이동 ·
"실패한 것만" 체크박스로 시간초과·좌초·충돌 에피소드만 추림.

**화면** (실제 출력 — SARSA 시드 1의 시간초과 에피소드):

![재생 뷰어 지도](images/figG1_replay_map.png)

목표(★)까지 가지 못하고 중간에 멈춘 항적이 그대로 보인다. 우측 패널에는 속도·러더·스로틀·
안전여유와 보상 5항목(`shaping`/`cpa`/`seakeeping`/`fuel`/`terminal`)이 프레임마다 표시된다.

**실측 성능** (1800스텝 에피소드, Ryzen 7 5800X3D):

| 항목 | 값 |
|---|---|
| 기록 파일 크기 | 평균 163 KB (8개 = 1.3 MB) |
| 로딩 | 4 ms |
| 프레임 갱신 | 0.18 ms (순차) / 0.28 ms (임의 점프) |
| 재생 속도 | 1배속 15 fps · 4배속 59 fps |

해양 필드가 60초마다만 갱신되므로 1800스텝에 필드 스냅샷이 30장뿐이다 — 기록이 가볍고
스크럽이 즉각 반응하는 이유다.

### 6.6 관측·행동·보상 요약

| 구분 | 내용 |
|---|---|
| 행동 | `Box([-1,0], [1,1])` — `[0]`=러더 명령(정규화), `[1]`=스로틀(0~1). 후진 미지원 |
| 관측 | 자기선박 상태(7) + 로컬 해양 순간값(9) + 전방 예보(2×지점수) + 기후 레짐 one-hot(3) + 정적 위험물 top-K(3×K) + 타선박 top-K(8×K), 모두 `[-1,1]` 정규화 |
| 보상 | 포텐셜 셰이핑(목표 접근) + CPA 기반 근접위험 페널티 + 안전운항한계(파고) 초과 페널티 + 연료비용 페널티 + 충돌/좌초 종료 페널티 + 목표 도달 보너스 |
| 종료 | 목표 도달, 타선박과 실제 충돌, 정적 위험물 근접(좌초) 또는 월드 경계 이탈(좌초), 시간 초과 |

`info` 딕셔너리는 `ASVGridEnv`와 키를 맞췄다(`reached_goal`, `collision`, `min_obstacle_distance`)
— 그래서 `evaluate.py`가 두 환경 모두에서 그대로 동작한다. 좌초는 `grounded` 키로 별도 확인
가능하며 `collision`에도 OR로 합산되어 있다(집계 단순화, [simulator.md](simulator.md#4-설계-결정) 참고).

### 6.7 단위테스트

물리 엔진(필드 생성기·선박 동역학·보상 함수)은 Gymnasium 없이 순수 numpy로 동작하므로
독립적으로 테스트할 수 있다.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

> ✅ **검증 완료** — 44개 테스트 전부 통과(`tests/test_fields.py`, `test_ship_dynamics.py`,
> `test_rewards.py`, `test_ocean_env.py`). 필드 생성기의 시드 결정성, 선박 동역학의 물리적
> 정합성(무행동시 감속, 러더 방향과 회두 방향 일치, 해류만으로 표류 등), CPA를 해석적으로
> 검증 가능한 케이스(직접 접근·평행 이동)로 확인, `gymnasium.utils.env_checker.check_env`
> 통과, 동일 seed로 `reset()` 두 번 시 궤적 완전 재현(오프라인 재현성)까지 포함한다.

### 6.8 설정 커스터마이징

`configs/sac_ocean_calm.yaml`의 `climate.mode`를 `random`으로 바꾸면 매 에피소드 레짐이
무작위로 바뀐다(기본 균등 분포, `climate.weights`로 조정 가능). `fixed_regime`을 `storm`으로
바꾸면 폭풍 레짐 고정 — 파고·풍속이 훨씬 커지므로 같은 정책이라도 성능이 크게 달라질 것이다
(레짐 간 비교 실험에 활용).

```yaml
env:
  climate:
    mode: fixed
    fixed_regime: storm   # calm | moderate | storm
```

---

## 7. VS Code에서 실행하기

터미널이 아니라 IDE에서 실행할 때는 **별도 설정이 필요하다.** 설정 없이 실행 버튼을 누르면
`python`이 Microsoft Store의 앱 실행 별칭 스텁으로 잡혀 **exit code 9009**로 실패한다
(아래 [7.3절](#73-9009-오류의-정체) 참조).

### 7.1 준비된 설정 파일

`.vscode/` 에 세 파일이 만들어져 있고, 각 명령은 실제 실행으로 검증했다.

| 파일 | 역할 |
|---|---|
| `settings.json` | 기본 인터프리터를 `.venv`로 고정, Code Runner가 파일 위치에 따라 올바른 venv와 작업 디렉터리를 쓰도록 매핑 |
| `launch.json` | **F5 디버그 실행** 구성 10개 (코드 1·2·3·4 전부) |
| `tasks.json` | **터미널 태스크** 9개 (학습·평가·시각화·TensorBoard·환경 점검) |

> `.gitignore`에 `.vscode/`가 들어 있어 이 설정은 **로컬에만 남는다.** 팀원과 공유하려면
> `.gitignore`에서 해당 줄을 빼야 한다.

### 7.2 실행 방법 3가지

**(a) F5 디버그 실행 — 가장 권장**

`실행 및 디버그` 패널에서 구성을 고르고 F5. 인터프리터·작업 디렉터리·인자가 모두 맞춰져 있다.

| 구성 이름 | 실행 대상 |
|---|---|
| ① 김은서팀 시뮬레이터 (GUI, 랜덤 정책) | `examples/gridworld_env_demo.py` |
| ② 손선아팀 에이전트 학습 (DQN / easy) | `rl_agents_demo.py --agent dqn --difficulty easy --episodes 100` |
| ② 손선아팀 에이전트 학습 (알고리즘/난이도 직접 입력) | 실행 시 알고리즘·난이도·에피소드 수를 **드롭다운으로 선택** |
| ③ src 학습 (dqn_easy) / (ppo_medium) | `-m src.train --config ...` |
| ③ src 평가 (dqn_easy) | `-m src.evaluate --config ...` |
| ③ 항적 시각화 (watch_policy) | `watch_policy.py --config ...` |
| ④ ASVOcean 학습/평가 (sac_ocean_calm) | `-m src.train`/`-m src.evaluate --config configs/sac_ocean_calm.yaml` |
| ④ ASVOcean 항적 시각화 (PNG 프레임) | `watch_ocean_policy.py --config configs/sac_ocean_calm.yaml` |

**(b) 태스크 실행** — `Ctrl+Shift+P` → `Tasks: Run Task`

설정 파일을 고르는 태스크는 실행할 때 `configs/dqn_easy.yaml` / `configs/ppo_medium.yaml` /
`configs/sac_ocean_calm.yaml` 중에서 선택할 수 있다. `환경 점검 (두 venv 모두)` 태스크로
두 환경이 멀쩡한지 한 번에 확인할 수 있다.

```
[.venv-examples] py 3.11.9 | tf 2.15.1 | keras 2.15.0 | numpy 1.26.4 | pillow 12.3.0 | tk 8.6
[.venv] py 3.11.9 | numpy 2.4.6 | sb3 2.3.2 | torch 2.13.0+cpu
```

**(c) Code Runner (▶ 버튼 / `Ctrl+Alt+N`)**

`settings.json`이 다음을 처리한다.

- `code-runner.runInTerminal: true` — 출력 채널이 아닌 **터미널**에서 실행. Tkinter GUI가 뜨려면 필수다
- `code-runner.fileDirectoryAsCwd: true` — 파일이 있는 폴더에서 실행
  → `examples/*.py`는 cwd=`examples/`(상대 import 해결), `watch_policy.py`는 cwd=루트(`src` import 해결)
- `executorMapByGlob` — `*_demo.py`는 `.venv-examples`, 그 외는 `.venv`

> ⚠️ **`src/train.py`와 `src/evaluate.py`는 ▶ 버튼으로 실행할 수 없다.**
> `-m` 모듈 형태와 `--config` 인자가 필요하기 때문이다.
> 이 둘은 F5 구성이나 태스크를 써야 한다.

### 7.3 9009 오류의 정체

```
python : 'python' 용어가 ... 인식되지 않습니다   /   exit code 9009
```

이 머신에서 `python`은 PATH상 `%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe`로 잡힌다.
이것은 실제 Python이 아니라 **Microsoft Store 설치를 유도하는 스텁**이며, 호출되면 9009로 끝난다.
설치된 Python 3.11/3.13은 PATH에 등록되어 있지 않고 `py` 런처만 등록되어 있다.

**해결책은 PATH를 건드리는 게 아니라 venv를 명시하는 것이다.** 애초에 필요한 것은 시스템
Python이 아니라 각 코드에 맞는 venv이기 때문이며, 위 설정 파일들이 정확히 그 일을 한다.

터미널에서 직접 치고 싶다면 다음 중 하나를 쓴다.

```powershell
# 1) venv 활성화 후에는 python이 그대로 동작한다
.\.venv\Scripts\Activate.ps1
python -m src.train --config configs/dqn_easy.yaml

# 2) 활성화 없이 전체 경로 지정
.\.venv\Scripts\python.exe -m src.train --config configs/dqn_easy.yaml

# 3) py 런처는 PATH에 있으므로 동작하지만, venv가 아닌 시스템 Python이라 패키지가 없다
py -3.11 --version   # 버전 확인 용도로만
```

새 통합 터미널을 열면 Python 확장이 `.venv`를 자동 활성화하므로 그 안에서는 `python`이 바로 동작한다.
단, `examples/` 코드를 돌릴 때는 `.venv-examples`를 따로 활성화해야 한다.

---

## 8. 자주 겪는 문제와 해결

| 증상 | 원인 | 해결 |
|---|---|---|
| **`python` 실행 시 exit code 9009** | `python`이 Microsoft Store 앱 실행 별칭 스텁으로 잡힘 (**실측 확인됨**) | venv를 명시한다 — [7.3절](#73-9009-오류의-정체) 참조 |
| IDE ▶ 버튼으로 `src/train.py` 실행 실패 | `-m` 모듈 형태와 `--config` 인자가 필요 | F5 구성 또는 태스크 사용 — [7.2절](#72-실행-방법-3가지) 참조 |
| Code Runner로 실행 시 GUI 창이 안 뜸 | 출력 채널에서 실행되어 Tk가 못 뜸 | `code-runner.runInTerminal: true` (설정 완료됨) |
| `ModuleNotFoundError: No module named 'src'` | `python src/train.py`로 실행 (**실측 재현됨**) | `python -m src.train`으로 실행 (저장소 루트에서) |
| `ModuleNotFoundError: No module named 'gridworld_env_demo'` | `examples/` 밖에서 ②를 실행 | `cd examples` 후 실행 |
| 잘못된 venv의 python을 씀 (`tensorflow` 또는 `stable_baselines3` 없음) | 두 환경을 섞어 씀 | ①②는 `.venv-examples`, ③은 `.venv` — [2장](#2-공통-준비--실행-환경-2개-분리) 표 확인 |
| `ModuleNotFoundError: No module named 'PIL'` | Pillow 미설치 (①이 import 시점에 요구) | `.venv-examples`에 `pip install pillow` |
| `ModuleNotFoundError: No module named 'tkinter'` | 배포판에 tkinter 미포함 | python.org 3.11 설치본 사용(포함됨), Linux는 `sudo apt install python3-tk` |
| `ModuleNotFoundError: No module named 'tensorflow'` | ②의 의존성이 `requirements.txt`에 없음 | `pip install "tensorflow==2.15.1" "numpy<2"` |
| TF 설치 자체가 실패 (후보 버전 없음) | **Python 3.12/3.13에서 TF 2.15 휠이 없음** | Python **3.11** 사용 — [2장](#python-버전--311을-써야-한다-중요) 참조 |
| TF import 시 NumPy 관련 오류 | TF 2.15 + NumPy 2.x 충돌 | `pip install "numpy<2"` |
| Keras `Model`/`set_weights` 관련 오류 | TF 2.16+ 의 Keras 3 | TF 2.15(Keras 2.15)로 내리거나 `tf-keras` 설치 후 `TF_USE_LEGACY_KERAS=1` |
| 실행 시 `WARNING:tensorflow: ... is deprecated` | TF 2.15 내부 호환성 경고 | **정상.** 무시해도 된다. `$env:TF_CPP_MIN_LOG_LEVEL = "3"`으로 숨김 |
| ① 단독 실행 시 터미널 출력이 안 나옴 | 에피소드가 아직 안 끝남 (기본 hard + 느린 렌더로 2분/에피소드) | [3.4절](#34-난이도속도-바꾸기)에서 `difficulty="easy"`, `render_speed` 축소 |
| 학습 중 창이 "응답 없음" | Tk 이벤트 루프가 갱신되지 않음 | 정상 동작일 수 있음([4.6절](#46-학습을-더-빠르게-선택) 적용 시). 터미널 로그로 진행 확인 |
| 학습 중 창을 닫았더니 traceback | `self.update()`가 `TclError` 발생 | `finally: env.destroy()`가 정리해 준다. 다만 **학습 결과는 소실**된다 |
| 평가 화면을 볼 새 없이 창이 닫힘 | 평가 후 즉시 `env.destroy()` | `--eval-episodes`를 늘리거나 `destroy()` 앞에 `input()` 추가 |
| ② 학습이 너무 느림 | GUI 갱신 + SARSA 스텝별 갱신 / PPO 리트레이싱 | `--agent dqn --difficulty easy`로 시작, [4.6절](#46-학습을-더-빠르게-선택) 적용 |
| ② 성능이 안 오름 | 에피소드 수 부족 (기본 50) | [4.2절](#42-에피소드-수는-몇으로-잡아야-하나) 권장치 참조 |
| ③ `results/figures/`가 비어 있음 | 평가를 아직 안 돌림 | `python -m src.evaluate --config ...` 실행 |
| ③ 모델 파일 없음 (`.zip` 로드 실패) | `.gitignore`가 `results/models/` 제외 | 저장소에 모델이 없는 게 정상. 먼저 학습을 돌려야 한다 |
| ④ `ValueError: DQN은 이산 행동공간...` | `algo: dqn` + `env.type: ocean` 조합 (**의도된 가드**) | `algo`를 `sac` 또는 `ppo`로 변경 — [6.2절](#62-학습--sac-연속-행동공간) 참조 |
| ④ `TypeError: only 0-dimensional arrays ...` | 구버전 `evaluate.py`/`watch_policy.py`가 연속 행동을 `int()` 캐스팅 | 최신 코드로 갱신 (이미 수정됨 — `Discrete`일 때만 캐스팅) |
| ④ 학습이 그리드보다 훨씬 느림 | 연속 제어 + SAC 특성상 정상 (~112 fps 실측) | `physics_substeps`/`ocean_field.resolution` 축소, `world_size_m` 축소로 에피소드 단축 가능 |

---

## 9. 실행 순서 추천

처음 이 저장소를 받았다면 다음 순서로 진행하면 각 팀 코드를 빠르게 파악할 수 있다.

**1단계 — 환경이 어떻게 생겼는지 눈으로 확인** (약 2분)

```powershell
cd examples
# gridworld_env_demo.py 하단의 Env() 인자를 difficulty="easy", render_speed=0.02 로 수정 후
..\.venv-examples\Scripts\python.exe gridworld_env_demo.py
```

**2단계 — 학습되는 모습 관찰** (난이도 easy, DQN 기준 수분)

```powershell
..\.venv-examples\Scripts\python.exe rl_agents_demo.py --agent dqn --difficulty easy --episodes 100 --eval-episodes 5
```

**3단계 — 알고리즘 비교** (같은 난이도로 고정하고 `--agent`만 교체)

```powershell
..\.venv-examples\Scripts\python.exe rl_agents_demo.py --agent sarsa --difficulty easy --episodes 100
..\.venv-examples\Scripts\python.exe rl_agents_demo.py --agent a2c   --difficulty easy --episodes 200
..\.venv-examples\Scripts\python.exe rl_agents_demo.py --agent ppo   --difficulty easy --episodes 200
```

> 결과가 stdout에만 남으므로 비교하려면 로그를 파일로 받아두는 편이 좋다:
> `... rl_agents_demo.py --agent dqn --difficulty easy --episodes 100 | Tee-Object -FilePath ..\results\dqn_easy_log.txt`
>
> 🚨 비교에 앞서 [4.4절](#44-터미널-출력)의 ε-greedy 문제를 반드시 먼저 해결할 것.
> 그러지 않으면 네 알고리즘 모두 "무작위 정책"을 측정하게 되어 비교가 무의미하다.

**4단계 — 정량 실험은 현재 파이프라인으로**

```powershell
cd ..                                       # 저장소 루트로
.\.venv\Scripts\python.exe -m src.train    --config configs/dqn_easy.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/dqn_easy.yaml
.\.venv\Scripts\tensorboard.exe --logdir results/logs
```

**5단계 — 학습된 정책의 항적 확인**

```powershell
.\.venv\Scripts\python.exe watch_policy.py --config configs/dqn_easy.yaml
```

**6단계 — 기후·해양 결합 시뮬레이터(ASVOceanEnv)로 확장**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v                                  # 물리 엔진 정합성 확인
.\.venv\Scripts\python.exe -m src.train    --config configs/sac_ocean_calm.yaml  # SAC 학습 (30만 스텝, 오래 걸림)
.\.venv\Scripts\python.exe -m src.evaluate --config configs/sac_ocean_calm.yaml
.\.venv\Scripts\python.exe watch_ocean_policy.py --config configs/sac_ocean_calm.yaml
```

---

---

## 부록 A — 실행 검증 기록

### 1차: 팀 코드 3종 (2026-07-26)

환경은 Windows 11 + Python 3.11.9, [2장](#2-공통-준비--실행-환경-2개-분리)의 두 venv.

| # | 대상 | 명령 | 결과 |
|---|---|---|---|
| 1 | ③ 환경 | `import numpy, gymnasium, stable_baselines3, torch` | ✅ numpy 2.4.6 / gymnasium 0.29.1 / sb3 2.3.2 / torch 2.13.0+cpu |
| 2 | ③ `ASVGridEnv` | 생성 → `reset(seed=0)` → 3스텝 → `render()` | ✅ 관측 `(10,)` float32 `[0,1]`, `Discrete(5)`, ASCII 렌더 정상 |
| 3 | ③ 학습 (README 방식) | `python src/train.py --config ...` | ❌ **`ModuleNotFoundError: No module named 'src'`** |
| 4 | ③ 학습 (모듈 방식) | `python -m src.train --config ...` | ✅ 2,000스텝 학습 완료 (~1,081 fps), `.zip` 저장 |
| 5 | ③ 평가 | `python -m src.evaluate --config ...` | ✅ 10 에피소드 평가 → `metrics.csv` 추가 + `_eval.png`(14,956 B) 생성 |
| 6 | ③ 시각화 | `python watch_policy.py --config ...` | ✅ 렌더 정상, "목표 도달 (5스텝, 누적보상 +9.95)" |
| 7 | ① 환경 로직 | easy/medium/hard 각 1 에피소드(80스텝) | ✅ 장애물 수가 프리셋과 일치 (10/4, 15/6, 20/8), 충돌 카운트 동작 |
| 8 | ① GUI 단독 실행 | `python gridworld_env_demo.py` | ✅ Tk 창 20초간 안정적으로 유지 (에피소드 미완료로 stdout은 비어 있음) |
| 9 | ② 에이전트 4종 | `--difficulty easy --episodes 2 --eval-episodes 1` | ✅ `dqn` 62s / `sarsa` 74s / `a2c` 48s / `ppo` 49s, **모두 exit 0** |
| 10 | ② 평가 정책 점검 | 같은 상태 300회 질의 | ⚠️ DQN ε=0.929로 행동 균등 분포, `total_steps` 1200→1500 오염 (C-12) |

**검증 중 새로 발견한 문제**: 위 10번 — ②의 평가가 탐욕 정책이 아니라 탐색 정책을 측정한다. 코드 리뷰만으로는 놓치기 쉬운
항목이며, 보고된 `success_rate`/`collision_rate`의 의미를 근본적으로 바꾼다.

### 2차: ASVOceanEnv 신규 구현 (2026-08-03)

같은 머신·같은 `.venv`에서 검증했다.

| # | 대상 | 명령/방법 | 결과 |
|---|---|---|---|
| 11 | ④ 단위테스트 | `python -m pytest tests/ -v` | ✅ **44개 전부 통과** (5.3초) — 필드 결정성·매끄러움, 동역학 정합성, CPA 해석 검증, `check_env`, seed 재현성 |
| 12 | ③ 회귀 확인 | 그리드 DQN 스모크 학습·평가 | ✅ 기존 파이프라인 동작 동일 (하위호환 유지 확인) |
| 13 | ④ DQN 가드 | `algo: dqn` + `env.type: ocean` | ✅ 학습 시작 전 명확한 `ValueError`로 중단 (의도된 동작) |
| 14 | ④ SAC 학습 | 600스텝 스모크 | ✅ 4 에피소드, ~112 fps, `.zip` 저장 |
| 15 | ④ 평가 | `python -m src.evaluate --config ...` | ⚠️→✅ 최초 실행 시 `TypeError`(연속 행동 `int()` 캐스팅) 발견 → `evaluate.py`/`watch_policy.py` 수정 후 정상: `metrics.csv` 추가 + PNG 생성, 그리드 평가도 재확인 |
| 16 | ④ 시각화 | `python watch_ocean_policy.py --config ...` | ✅ 15장 PNG 저장, 프레임 육안 확인 — 파고 contourf·해류/바람 quiver·선박 헤딩 화살표 모두 정상 |

**검증 중 새로 발견한 문제**: 위 15번 — 계획 단계에서 "evaluate.py 무수정 재사용 가능"으로
판단했으나, `env.step(int(action))`의 `int()` 캐스팅이 이산 행동 전용이라 연속 행동공간에서
즉시 실패했다. 행동공간 타입을 확인해 분기하도록 수정했다([6.3절](#63-평가) 참조).

> 검증에 쓴 임시 산출물(스모크 모델·로그, `metrics.csv` 기록, 스모크 PNG)은 모두 정리했다.
> `results/metrics.csv`는 헤더만 남은 원래 상태다.

---

---

## 부록 B — 저장소 코드 계통 분석

> 위 3~6장이 "어떻게 돌리는가"라면, 이 부록은 "무엇을 돌리고 있는가"다.
> 저장소에는 세대가 다른 코드가 공존한다.

### 2. 저장소 구조와 두 개의 코드 계통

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
│   ├── metrics.csv               # 평가 지표 누적
│   ├── logs/                     # 학습곡선(monitor.csv) + TensorBoard
│   ├── models/                   # 학습된 정책 .zip
│   └── records/                  # GUI 재생용 에피소드 기록
│
└── docs/
    ├── getting-started.md        # (이 문서) 실행 안내
    ├── simulator.md              # 시뮬레이터 제작기·기술 명세
    ├── experiments.md            # 평가 프로토콜·실험 결과
    └── images/                   # 문서 그림 (make_figures.py로 재생성)
```

`.gitignore`는 `results/models/`, `results/logs/`, `*.zip`, `*.pt` 등 학습 산출물을 추적에서
제외한다. 즉 **저장소에는 학습된 모델 가중치가 포함되어 있지 않다.**

---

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
충돌로 잡힌다**(정박 중 피추돌 상황 표현). 반대로 서로 위치를 맞바꾸는 경우는 잡히지 않는다 (참조).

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

### 4. 계통 B — `examples/` : 과거 팀 결과보고서 코드

커밋 `8b866f6`의 메시지가 출처를 명시한다: `gridworld_env_demo.py`는 **김은서팀**,
`rl_agents_demo.py`는 **손선아팀**의 결과보고서 코드다. 두 파일은 함께 동작하도록 짝지어져 있다
(`rl_agents_demo.py`가 `gridworld_env_demo.py`의 `Env`를 import).

#### 4.1 `gridworld_env_demo.py` (김은서팀) — Tkinter 그리드월드

[examples/gridworld_env_demo.py](../examples/gridworld_env_demo.py) — `tk.Tk`를 상속한 `Env` 클래스.
**GUI 창 자체가 곧 환경**이며, Gymnasium 인터페이스가 아니라 자체 규약을 쓴다.

##### 기본 사양

| 항목 | 값 |
|---|---|
| 그리드 | 20 × 20 (`WIDTH`, `HEIGHT`), 셀 크기 `UNIT` 30px |
| 시작 / 목표 | 고정: `(0, 0)` → `(19, 19)` |
| 상태 | `[grid_x, grid_y]` — 2차원 리스트 |
| 행동 | 4개 (`u`, `d`, `l`, `r`) — 정지 없음 |
| `step()` 반환 | `(next_state, reward, done)` **3-tuple** (`info` 없음, `truncated` 없음) |
| 에피소드 상한 | `max_episode_steps=600` |

##### 난이도 프리셋 `DIFF_PRESETS`

| | easy | medium | hard |
|---|---|---|---|
| 고정 장애물 | 10 | 15 | 20 |
| 이동 장애물 | 4 | 6 | 8 |
| `obstacle_tick` (이동 주기) | 4스텝마다 | 2스텝마다 | 매 스텝 |
| step / fixed / moving 페널티 | -1 / -30 / -50 | 동일 | 동일 |
| `seed_policy` | `ep` | `ep` | `ep` |

`obstacle_tick`이 작을수록 장애물이 자주 움직여 난이도가 올라간다. 기본 생성자는
`difficulty="hard"`다 ([gridworld_env_demo.py:44](../examples/gridworld_env_demo.py#L44)).

##### 계통 A에는 없는 세 가지 설계 요소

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

##### 이동 장애물 로직 `_move_obstacles()`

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

##### 충돌 처리

충돌하면 **에이전트는 이동하지 않고 제자리에 머무르며**(벽처럼 취급) `collision_count`가 증가하고
페널티를 받는다. 계통 A처럼 에피소드가 종료되지는 않는다 — 즉 한 에피소드 안에서 여러 번 충돌할 수 있고,
`evaluate_policy()`가 "평균 충돌 횟수"와 "충돌 발생 에피소드 비율"을 따로 집계하는 이유가 여기에 있다.

##### 렌더링

`render()`가 `time.sleep(self.render_speed)` 후 `self.update()`를 호출한다. 학습 루프에서
`render_speed = 0.0`으로 낮춰 속도를 확보하지만, **Tkinter 이벤트 루프 갱신 자체는 스텝마다
발생**하므로 GUI 없는 순수 계산 대비 오버헤드가 크고 헤드리스 환경에서는 실행 불가다.

#### 4.2 `rl_agents_demo.py` (손선아팀) — TensorFlow 에이전트 4종

[examples/rl_agents_demo.py](../examples/rl_agents_demo.py) — 512줄 단일 파일에 신경망 2종,
에이전트 4종, 학습 루프 4종, 평가 함수, CLI가 모두 들어 있다.

##### 공용 신경망

| 클래스 | 구조 | 용도 |
|---|---|---|
| `QNet` | `Dense(256, relu) → Dense(128, relu) → Dense(action_size)` | SARSA, DQN의 Q 함수 |
| `ActorCritic` | `Dense(256, relu) → Dense(128, relu) → {policy logits, value scalar}` | A2C, PPO (몸통 공유) |

두 네트워크 모두 Adam(`clipnorm=5.0`)으로 학습하며, 생성 시 더미 입력을 흘려 가중치를 미리 빌드한다.

##### 에이전트 4종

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

##### 상태 표현 — 가장 중요한 한계

```python
STATE_SIZE = 2   # Env의 상태는 [grid_x, grid_y]
```

네 에이전트 모두 **자기 좌표 2개만** 입력으로 받는다. 장애물 위치는 관측에 전혀 포함되지 않는다.
게다가 기본 `seed_policy="ep"`는 매 에피소드 장애물을 새로 배치하므로, **같은 상태 `(x, y)`가
에피소드마다 완전히 다른 위험도를 갖는다**(state aliasing). 학습되는 것은 사실상
"장애물 분포에 대해 평균적으로 안전한 목표 지향 경로"이며, 이는 진정한 의미의 반응형 충돌회피가 아니다.
좌표 정규화(`/19`)도 없어 입력 스케일이 0~19다.

계통 A의 `ASVGridEnv`가 장애물 좌표를 관측에 포함시킨 것은 이 한계를 겨냥한 개선으로 보인다.

##### 평가 `evaluate_policy()`

`Env.step()`이 `info`를 반환하지 않으므로 우회 방식으로 지표를 만든다
([rl_agents_demo.py:355-388](../examples/rl_agents_demo.py#L355-L388)):

- **목표 도달** = 최종 좌표가 `(WIDTH-1, HEIGHT-1)`인지 직접 비교
- **충돌 횟수** = `env.collision_count`의 에피소드 전후 차분

반환 지표: `avg_return`, `success_rate`, `avg_collisions`(에피소드당 평균 충돌 횟수),
`collision_rate`(1회 이상 충돌한 에피소드 비율).

##### CLI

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

### 5. 두 계통 비교표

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

### 8. 부록 — 파일별 인덱스

> 줄 수는 갱신 시점의 값이다. 코드가 바뀌면 어긋나므로 대략적인 규모로만 읽으면 된다.

**환경**

| 파일 | 줄 수 | 핵심 심볼 | 한 줄 요약 |
|---|---|---|---|
| [src/envs/asv_grid_env.py](../src/envs/asv_grid_env.py) | 156 | `ASVGridEnv`, `_ACTION_DELTAS` | Gymnasium 규약 ASV 충돌회피 그리드월드 |
| [src/envs/\_\_init\_\_.py](../src/envs/__init__.py) | 12 | `register("ASVGrid-v0")`, `register("ASVOcean-v0")` | Gymnasium 레지스트리 등록 |
| [src/envs/discretize.py](../src/envs/discretize.py) | 93 | `DiscretizeActionWrapper` | 연속 행동 → 21개 이산 버튼 (DQN/SARSA용) |

**학습·평가 파이프라인**

| 파일 | 줄 수 | 핵심 심볼 | 한 줄 요약 |
|---|---|---|---|
| [src/train.py](../src/train.py) | 100 | `main()`, `StepCheckpointCallback` | YAML → SB3 학습 + 중간 체크포인트 |
| [src/evaluate.py](../src/evaluate.py) | 216 | `evaluate()`, `append_metrics_csv()`, `metrics_lock()` | 정책 롤아웃 → 7개 지표 → CSV/PNG |
| [src/utils.py](../src/utils.py) | 87 | `load_config()`, `make_env()`, `resolve_run()`, `checkpoint_path()` | 공통 유틸 |
| [src/algos/\_\_init\_\_.py](../src/algos/__init__.py) | 26 | `ALGOS`, `resolve_algo()` | 알고리즘 레지스트리 (5종) |
| [src/algos/expected_sarsa.py](../src/algos/expected_sarsa.py) | 96 | `ExpectedSarsa` | SB3 `DQN` 상속, 타깃만 기대값으로 |
| [run_comparison.ps1](../run_comparison.ps1) | 177 | — | 다중 시드·설정 일괄 실행 (병렬·체크포인트 평가) |

**시각화**

| 파일 | 줄 수 | 핵심 심볼 | 한 줄 요약 |
|---|---|---|---|
| [src/viz/record.py](../src/viz/record.py) | 127 | `EpisodeRecord`, `save_episode()` | 에피소드 기록 자료구조·파일 형식 |
| [src/viz/recorder.py](../src/viz/recorder.py) | 170 | `record_episode()`, `record_runs()` | 정책 실행 → 기록 (같은 시드로 여러 알고리즘) |
| [src/viz/artist.py](../src/viz/artist.py) | 113 | `MapArtist` | matplotlib 그리기 (Tk 무관) |
| [src/viz/app.py](../src/viz/app.py) | 296 | `ReplayApp`, `launch()` | Tkinter 재생 뷰어 |
| [src/envs/ocean/renderer.py](../src/envs/ocean/renderer.py) | 72 | `OceanRenderer` | 구세대 렌더러 (`env.render()`용) |

**진입점**

| 파일 | 줄 수 | 핵심 심볼 | 한 줄 요약 |
|---|---|---|---|
| [watch_policy.py](../watch_policy.py) | 63 | `main()` | 그리드 정책 항적 (터미널 ASCII) |
| [watch_ocean_policy.py](../watch_ocean_policy.py) | 65 | `main()` | ocean 정책 항적을 PNG 프레임으로 저장 |
| [watch_gui.py](../watch_gui.py) | 76 | `main()`, `COMPARISON_CONFIGS` | 기록 + GUI 재생 뷰어 실행 |

**과거 팀 코드**

| 파일 | 줄 수 | 핵심 심볼 | 한 줄 요약 |
|---|---|---|---|
| [examples/gridworld_env_demo.py](../examples/gridworld_env_demo.py) | 369 | `Env`, `DIFF_PRESETS`, `_phi()`, `_penalty_mult()` | 김은서팀 Tkinter 20×20 환경 (셰이핑 + 난이도 프리셋) |
| [examples/rl_agents_demo.py](../examples/rl_agents_demo.py) | 436 | `QNet`, `ActorCritic`, `AgentSARSA/DQN/A2C/PPO`, `evaluate_policy()` | 손선아팀 TensorFlow 에이전트 4종 + 학습/평가 루프 |
| [notebooks/run_colab.ipynb](../notebooks/run_colab.ipynb) | 8 cells | — | Colab 실행 시나리오 |
| [src/envs/asv_ocean_env.py](../src/envs/asv_ocean_env.py) | 526 | `ASVOceanEnv` | 기후·해양 결합 연속제어 환경 ([9장](simulator.md#4-설계-결정)) |
| [src/envs/ocean/fields.py](../src/envs/ocean/fields.py) | 262 | `ClimateRegime`, `OceanState`, `_SpectralGrid` | 기후 레짐 + FFT 스펙트럴 필드 생성기 |
| [src/envs/ocean/ship_dynamics.py](../src/envs/ocean/ship_dynamics.py) | 100 | `ShipParams`, `ShipState`, `step_ship()` | 3-DOF 노모토 선박 운동학 |
| [src/envs/ocean/traffic.py](../src/envs/ocean/traffic.py) | 86 | `TrafficManager`, `OtherShip` | 타선박 트래픽 (등속직선 + 단순 반응형) |
| [src/envs/ocean/rewards.py](../src/envs/ocean/rewards.py) | 63 | `closest_point_of_approach()`, `potential_shaping()` 외 | CPA/셰이핑/내항성/연료 보상 구성요소 |

**설정·테스트**

| 경로 | 규모 | 한 줄 요약 |
|---|---|---|
| [configs/](../configs/) | 22개 YAML | 그리드 2 · ocean 비교 6 · 600k 6 · γ 파일럿 6 · SAC 1 · 참조본 1 |
| [tests/](../tests/) | 1,503줄 / 184개 테스트 | 물리 엔진·환경·이산화·SARSA·설정 불변식·체크포인트·시각화 |

---

## 관련 문서

- [simulator.md](simulator.md) — 시뮬레이터 제작기·기술 명세·YAML 레퍼런스·용어집
- [experiments.md](experiments.md) — 평가 프로토콜·실험 결과·다음 단계
