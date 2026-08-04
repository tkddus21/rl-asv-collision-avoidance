# 팀별 코드 실행 가이드 — 시뮬레이터 / 학습 / GUI 시각화

> 이 저장소는 **같은 주제(자율운항선박 충돌회피 RL)를 연구한 여러 팀의 코드**를 모아둔 것이다.
> 팀마다 스택·인터페이스·실행 방법이 전부 다르므로, 코드별로 나눠 정리한다.
> 코드 내부 구조 분석은 [code-analysis.md](code-analysis.md) 참조.

---

## 목차

1. [한눈에 보기](#1-한눈에-보기)
2. [공통 준비 — 실행 환경 2개 분리](#2-공통-준비--실행-환경-2개-분리)
3. [코드 1 김은서팀 — Tkinter 시뮬레이터](#3-코드-1-김은서팀--tkinter-시뮬레이터)
4. [코드 2 손선아팀 — TensorFlow 에이전트 학습 + GUI](#4-코드-2-손선아팀--tensorflow-에이전트-학습--gui)
5. [코드 3 현재 파이프라인 — SB3 학습 + 시각화 스크립트](#5-코드-3-현재-파이프라인--sb3-학습--시각화-스크립트)
6. [코드 4 ASVOceanEnv — 기후·해양 결합 연속제어 시뮬레이터](#6-코드-4-asvoceanenv--기후해양-결합-연속제어-시뮬레이터)
7. [VS Code에서 실행하기](#7-vs-code에서-실행하기)
8. [자주 겪는 문제와 해결](#8-자주-겪는-문제와-해결)
9. [실행 순서 추천](#9-실행-순서-추천)
10. [부록 — 실행 검증 기록](#부록--실행-검증-기록)

---

## 1. 한눈에 보기

| | ① 김은서팀<br>`gridworld_env_demo.py` | ② 손선아팀<br>`rl_agents_demo.py` | ③ ASVGridEnv<br>`src/` (이산) | ④ ASVOceanEnv<br>`src/` (연속·기후/해양) |
|---|---|---|---|---|
| **역할** | 시뮬레이터(환경) 단독 | 에이전트 학습 + 평가 | 설정 기반 학습·평가 파이프라인 | 같은 파이프라인의 3번째 세대 환경 |
| **스택** | Tkinter + NumPy + Pillow | TensorFlow/Keras (① 환경을 사용) | Gymnasium + Stable-Baselines3 (PyTorch) | 동일 (신규 의존성 0개) |
| **쓸 환경** | `.venv-examples` | `.venv-examples` | `.venv` | `.venv` (③과 동일, 새 환경 불필요) |
| **시뮬레이터 실행** | `python gridworld_env_demo.py` | 학습 스크립트가 내부에서 생성 | 직접 실행 진입점 없음 → `watch_policy.py` | 직접 실행 진입점 없음 → `watch_ocean_policy.py` |
| **학습** | ❌ 없음 (랜덤 정책만) | ✅ SARSA / DQN / A2C / PPO | ✅ DQN / PPO (이산) | ✅ PPO / SAC (연속) |
| **GUI 시각화** | ✅ Tkinter 창 (기본 동작) | ✅ Tkinter 창 (학습·평가 모두) | ❌ 없음 — 터미널 ASCII 렌더만 | ✅ matplotlib PNG(quiver+contourf) |
| **결과 저장** | ❌ 없음 | ❌ **없음** (stdout 출력만) | ✅ 모델 `.zip` + CSV + PNG + TensorBoard | ✅ 동일 |
| **헤드리스 실행** | 불가 (디스플레이 필요) | 불가 | 가능 | 가능 |
| **실행 위치** | `examples/` 안에서 | `examples/` 안에서 (**필수**) | 저장소 **루트**에서 | 저장소 **루트**에서 |
| **실행 검증** | ✅ 통과 | ✅ 4종 전부 통과 | ✅ 학습·평가·시각화 통과 | ✅ 단위테스트 44개 + 스모크 통과 |

> **핵심 주의 5가지**
> 1. ①과 ②는 **한 세트**다. ②가 `from gridworld_env_demo import Env`로 ①을 가져다 쓴다.
> 2. ②는 **학습된 모델을 저장하지 않는다.** 프로세스가 끝나면 가중치가 사라진다. → [4.5절](#45-학습-결과-저장하기-코드-추가-필요) 참조
> 3. ③은 GUI가 없고, 게다가 `train.py`/`evaluate.py`가 **`render()`를 한 번도 호출하지 않는다.** 눈으로 보려면 [watch_policy.py](../watch_policy.py)를 쓴다. → [5.4절](#54-항적-시각화--watch_policypy) 참조
> 4. ②의 평가 지표는 **ε-greedy 탐색이 켜진 채로 측정된다.** 논문·보고서에 그대로 인용하면 안 된다. → [4.4절](#44-터미널-출력) 참조
> 5. ④(ASVOceanEnv)는 이산 행동공간 알고리즘(DQN)과 호환되지 않는다. `train.py`가 이를 감지해 명확한 에러로 막아준다. → [6장](#6-코드-4-asvoceanenv--기후해양-결합-연속제어-시뮬레이터) 참조

---

## 2. 공통 준비 — 실행 환경 2개 분리

①②는 **TensorFlow**, ③은 **PyTorch** 기반이고 NumPy 요구 버전이 서로 다르다
(TF 2.15는 NumPy 1.x, SB3 쪽은 NumPy 2.x로 해결됨). **환경을 반드시 분리해야 한다.**

### ✅ 이미 구성되어 있음

이 저장소에는 두 환경이 **venv로 생성되어 있고, 아래 [부록](#부록--실행-검증-기록)의 검증을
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
| `pillow` | ①의 `from PIL import ImageTk, Image` — **import 시점에 즉시 필요**하다. 실제로 이미지를 쓰진 않지만([code-analysis.md C-8](code-analysis.md#c-계통-b-examples)) 없으면 `ImportError`로 실행 자체가 안 된다 |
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
PPO는 `update()` 안에서 `tf.function`을 매번 새로 정의해 그래프 리트레이싱이 반복된다
([code-analysis.md C-5](code-analysis.md#c-계통-b-examples)). 처음에는 `--agent dqn --difficulty easy`로 시작하는 것을 권한다.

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
> ([code-analysis.md C-12](code-analysis.md#c-계통-b-examples), 실측 확인).
> 2 에피소드 학습 직후 DQN의 ε는 **0.929**로, 같은 상태에서 행동이 거의 균등 분포(88/73/70/69)로
> 나왔다. 즉 측정된 것은 학습된 정책이 아니라 "거의 무작위 정책"이다.
> 실제로 검증 실행에서 DQN이 `success_rate=100%`와 `avg_collisions=37`을 동시에 보고했는데,
> 이는 정책 성능이 아니라 무작위 행보의 결과다. 평가 직전에 `agent.epsilon = 0.0`을 넣어야
> 의미 있는 수치가 나온다.
>
> `return` 값끼리 비교할 때도 주의: 충돌 페널티가 에피소드 진행에 따라 최대 3배까지 커지는
> 스케줄이 걸려 있어([code-analysis.md C-11](code-analysis.md#c-계통-b-examples)), 초반 에피소드와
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
> 저장소 루트가 `sys.path`에 들어가지 않기 때문이다
> ([code-analysis.md B-2](code-analysis.md#b-학습평가-파이프라인)).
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

> 📘 **전용 기술 문서: [ocean-simulator.md](ocean-simulator.md)** — 물리 모델·MDP 명세·
> YAML 전체 레퍼런스·보상 튜닝 가이드, 그리고 구현 검토 결과(수정된 문제 3건과 알려진
> 한계 12건)를 담고 있다. 이 절은 실행 절차만 다룬다. 설계 경위는
> [code-analysis.md 9장](code-analysis.md#9-asvoceanenv-설계-기록-기후해양-결합-연속제어-환경) 참고.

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

### 6.5 관측·행동·보상 요약

| 구분 | 내용 |
|---|---|
| 행동 | `Box([-1,0], [1,1])` — `[0]`=러더 명령(정규화), `[1]`=스로틀(0~1). 후진 미지원 |
| 관측 | 자기선박 상태(7) + 로컬 해양 순간값(9) + 전방 예보(2×지점수) + 기후 레짐 one-hot(3) + 정적 위험물 top-K(3×K) + 타선박 top-K(8×K), 모두 `[-1,1]` 정규화 |
| 보상 | 포텐셜 셰이핑(목표 접근) + CPA 기반 근접위험 페널티 + 안전운항한계(파고) 초과 페널티 + 연료비용 페널티 + 충돌/좌초 종료 페널티 + 목표 도달 보너스 |
| 종료 | 목표 도달, 타선박과 실제 충돌, 정적 위험물 근접(좌초) 또는 월드 경계 이탈(좌초), 시간 초과 |

`info` 딕셔너리는 `ASVGridEnv`와 키를 맞췄다(`reached_goal`, `collision`, `min_obstacle_distance`)
— 그래서 `evaluate.py`가 두 환경 모두에서 그대로 동작한다. 좌초는 `grounded` 키로 별도 확인
가능하며 `collision`에도 OR로 합산되어 있다(집계 단순화, [code-analysis.md](code-analysis.md#9-asvoceanenv-설계-기록-기후해양-결합-연속제어-환경) 참고).

### 6.6 단위테스트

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

### 6.7 설정 커스터마이징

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
> `-m` 모듈 형태와 `--config` 인자가 필요하기 때문이다([code-analysis.md B-2](code-analysis.md#b-학습평가-파이프라인)).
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

## 부록 — 실행 검증 기록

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
| 10 | ② 평가 정책 점검 | 같은 상태 300회 질의 | ⚠️ DQN ε=0.929로 행동 균등 분포, `total_steps` 1200→1500 오염 ([C-12](code-analysis.md#c-계통-b-examples)) |

**검증 중 새로 발견한 문제**: 위 10번 — ②의 평가가 탐욕 정책이 아니라 탐색 정책을 측정한다
([code-analysis.md C-12](code-analysis.md#c-계통-b-examples)). 코드 리뷰만으로는 놓치기 쉬운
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

## 관련 문서

- [code-analysis.md](code-analysis.md) — 코드 내부 구조, 알고리즘 구현, 보상 설계, 확인된 문제점 전체 목록
