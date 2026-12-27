# 인수인계: 조우 상황 · COLREGs · 항로 복귀

작성일 2026-12-27 · 브랜치 `feat/encounter-colregs` (`sub`의 `fd12b1e`에서 분기)

다른 컴퓨터(우분투)에서 이어서 작업하기 위한 문서다. **코드와 짧은 동작 확인까지 끝났고, 긴 학습은 아직 하지 않았다.**

## 1. 우분투에서 시작하기

```bash
git clone https://github.com/tkddus21/rl-asv-collision-avoidance.git   # 이미 있으면 git fetch origin
cd rl-asv-collision-avoidance
git switch feat/encounter-colregs

sudo apt install python3-venv python3-tk fonts-nanum   # tk는 GUI, nanum은 그림의 한글용
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

- 이 작업은 Python 3.11.9, torch 2.13.0, stable-baselines3 2.3.2, gymnasium 0.29.1, numpy 2.4.6에서 확인했다. 우분투에서는 아직 돌려 보지 않았다.
- 화면이 없는 서버에서는 GUI 테스트가 자동으로 건너뛰어진다.

**학습과 평가** (저장소 루트에서)

```bash
# 본 실험: 조우 배가 피하지 않음
python -m src.train    --config configs/dqn_ocean_calm_encounter_600k.yaml --seed 0
python -m src.evaluate --config configs/dqn_ocean_calm_encounter_600k.yaml --seed 0

# 비교용: 조우 배도 피함
python -m src.train    --config configs/dqn_ocean_calm_encounter_avoid_600k.yaml --seed 0
python -m src.evaluate --config configs/dqn_ocean_calm_encounter_avoid_600k.yaml --seed 0
```

`--seed N`을 주면 파일 이름에 `_sN`이 붙어 시드끼리 덮어쓰지 않는다. 300k 시점의 모델도 저장되며 `evaluate`에 `--at-step 300000`을 주면 평가한다. 모델(`results/models/`), 로그(`results/logs/`), `results/metrics.csv`는 git에 올라가지 않으므로 필요하면 직접 복사한다.

## 2. 한 일

| 파일 | 내용 |
|---|---|
| `src/envs/ocean/encounter.py` (신규) | 조우 배 생성. 정지 상태부터의 가속을 계산해 같은 시각에 만나도록 시작 위치를 거꾸로 정한다. 조우 배의 회피 동작도 여기 있다 |
| `src/envs/ocean/colregs.py` (신규) | 상황 판정 함수와 충돌 위험 추적(판정 고정) |
| `src/envs/ocean/rewards.py` | 좌회전 벌점, 항로 이탈 거리와 벌점 함수 추가 |
| `src/envs/asv_ocean_env.py`, `traffic.py` | 위 기능 연결. 기존 보상 식은 그대로 |
| `src/viz/record.py` | GUI 기록에 새 벌점 2개 추가. 예전 기록도 열린다 |
| `configs/dqn_ocean_calm_encounter_600k.yaml` (신규) | 본 실험용, `avoid: false` |
| `configs/dqn_ocean_calm_encounter_avoid_600k.yaml` (신규) | 비교용, `avoid: true`. 이 값과 저장 이름만 다르다 |
| `tests/test_encounter_colregs.py` (신규) | 단위·통합 테스트 |
| `docs/make_encounter_figures.py` (신규) | 아래 직진 시험 표와 궤적 그림을 다시 만든다 |

**동작 규칙**

- 매 판마다 마주침, 오른쪽 횡단, 왼쪽 횡단, 추월(우리가 추월) 중 하나를 무작위로 고른다. 놓을 자리가 없으면 다른 상황으로 바꾼다.
- 같은 시드면 같은 상황이 나온다. 조우 배를 켜도 초기 맵과 무작위 배 4척은 켜기 전과 같다.
- 벌점은 **우리 배만** 받는다. 조우 배뿐 아니라 충돌 위험이 생긴 모든 배를 상대로 따진다. 관측값으로는 어느 배가 조우 배인지 구별할 수 없기 때문이다.
- 마주침이나 오른쪽 횡단 위험 중에 좌회전하면 벌점이다. 추월과 왼쪽 횡단에서는 좌우 모두 벌점이 없다.
- `avoid: true`이면 마주침과 왼쪽 횡단에서만 조우 배가 우현으로 피하고, 지나가면 원래 침로로 돌아온다. 오른쪽 횡단과 추월에서는 규칙상 침로를 유지한다.

## 3. 확인 결과

- **테스트:** 전체 251개 중 247개 통과, 4개 건너뜀(원래부터 해당 없는 항목). Windows에서 여러 묶음을 동시에 돌리면 GUI 테스트 1개가 Tk 창을 못 만들어 가끔 건너뛰는데, 따로 돌리면 통과한다.
- **기존 결과 유지:** 세 기능을 모두 끄고 약 5,500스텝을 비교했더니 수정 전과 관측·보상이 완전히 같았다.
- **짧은 학습:** 6,000스텝 학습, 저장, 평가, GUI 기록까지 `avoid`가 `true`일 때와 `false`일 때 모두 오류 없이 동작했다. 성능을 보려는 실행이 아니다.

**직진 시험** — 우리 배가 전속 직진만 할 때, 상황별 50판(시드 0~49)

| 조우 배 회피 | 상황 | 유효 판 | 최근접 중앙값 | 최근접 90% | 100 m 이내 | 충돌 | 시각 오차 중앙값 |
|---|---|---|---|---|---|---|---|
| 끔 | 마주침 | 48 | 29 m | 48 m | 100% | 31 | 0.7초 |
| 끔 | 오른쪽 횡단 | 48 | 28 m | 41 m | 100% | 36 | 2.0초 |
| 끔 | 왼쪽 횡단 | 48 | 28 m | 39 m | 100% | 38 | 1.9초 |
| 끔 | 추월 | 48 | 29 m | 49 m | 100% | 32 | 2.6초 |
| 켬 | 마주침 | 48 | 121 m | 178 m | 27% | 0 | 1.0초 |
| 켬 | 오른쪽 횡단 | 48 | 28 m | 41 m | 100% | 36 | 2.0초 |
| 켬 | 왼쪽 횡단 | 50 | 77 m | 119 m | 78% | 4 | 9.8초 |
| 켬 | 추월 | 48 | 29 m | 49 m | 100% | 32 | 2.6초 |

- 충돌은 두 배가 30 m 안으로 들어온 경우다. 그 순간 판이 끝나므로 최근접 거리가 30 m 근처에 몰린다.
- 유효 판에서 빠진 판은 만나기 전에 다른 배나 위험물 때문에 끝난 경우다.
- 유효 판에서는 상황 판정이 모두 의도한 상황과 같았다.
- 본 설정을 `avoid: false`로 정한 이유: `true`이면 마주침에서 직진만 해도 충돌이 0이라 우리 배의 회피 능력을 평가할 수 없다.

궤적 그림: [마주침](images/figE1_head_on.png), [오른쪽 횡단](images/figE2_crossing_starboard.png), [왼쪽 횡단](images/figE3_crossing_port.png), [추월](images/figE4_overtaking.png). 학습된 정책이 아니라 간단한 규칙으로 움직인 시연이며, 조우 배 회피를 켠 상태다.

표와 그림 재생성: `python docs/make_encounter_figures.py` (`--figures-only`면 그림만)

## 4. 설정값의 뜻

세 기능은 각각 `enabled`로 켜고 끈다. 기본은 모두 꺼짐이다.

**`env.traffic.encounter` — 조우 배**

| 설정 | 값 | 뜻 |
|---|---|---|
| `types` | 4가지 모두 | 무작위로 고를 상황. 하나만 적으면 그 상황만 나온다 |
| `avoid` | 본 실험 `false`, 비교용 `true` | 조우 배가 규칙에 따라 피할지. 생략하면 `true`이니 주의 |
| `avoid_tcpa_s` | 60 | 최근접까지 이 시간 이내로 남으면 피하기 시작 [초] |
| `avoid_turn_deg` | 30 | 우현으로 도는 최대 각도 |

만날 지점(항로의 35~65%)과 상대 속도 등 나머지 기본값은 `encounter.py`의 `DEFAULT_ENCOUNTER`에 있고, yaml에 적으면 바뀐다.

**`env.reward.colregs` — 좌회전 벌점**

| 설정 | 값 | 뜻 |
|---|---|---|
| `penalty_scale` | 1.0 | 최대 각속도로 좌회전할 때의 스텝당 벌점. 30° 좌회전하면 합계가 약 -6점 |
| `deadband` | 0.1 | 최대 각속도의 10% 이하인 미세 조타는 봐준다 |

**`env.reward.cross_track` — 항로 이탈 벌점**

| 설정 | 값 | 뜻 |
|---|---|---|
| `max_penalty` | 0.02 | 스텝당 벌점 상한 |
| `saturation_m` | 200 | 이 거리에서 상한에 닿는다. 관측값 정규화에도 쓴다 |
| `risk_weight` | 0.0 | 충돌 위험 중의 벌점 비율. 0이면 면제, 1이면 똑같이 |

**충돌 위험의 시작과 끝**

- 시작: DCPA 100 m 미만이고 TCPA 120초 이내(`cpa_safety_domain_m`, `cpa_time_horizon_s`). 이 두 값은 기존 근접 벌점도 함께 쓴다.
- 끝: 상대가 5초 연속 멀어지거나, DCPA 150 m 초과가 10초 이어질 때. `env.reward.collision_risk`의 `passed_time_s`, `exit_dcpa_m`, `clear_time_s`로 바꾼다.
- 지나가기 전에 위험이 다시 생기면 처음 판정을 그대로 쓴다.

## 5. 알아둘 점

- **heading 증가가 좌현(왼쪽) 회전이다.** 러더 +도 좌현이다. x가 동쪽, y가 북쪽이고 각도는 반시계로 커진다.
- **기존 `reactive` 배는 주석과 반대로 움직인다.** `traffic.py`에는 "우현 변경"이라고 적혀 있지만 실제로는 좌현으로 돈다. 고치면 기존 실험 결과와 달라지므로 그대로 두었다.
- **기존 DQN 모델을 이어 쓸 수 없다.** 이탈 벌점을 켜면 관측값이 72개에서 73개로 늘어난다.
- **일찍 복귀해도 벌점을 받는다.** 오른쪽으로 피한 뒤 위험이 남아 있을 때 왼쪽으로 돌아오면 좌회전 벌점이 붙는다. 시연 그림에서도 마주침 -2.84점, 오른쪽 횡단 -3.18점이 나왔다.
- **AI는 고정된 판정을 직접 보지 못한다.** 상대의 거리·방위·속도 등은 보지만 현재 판정이나 위험 여부는 관측값에 없다.
- **두 실험의 충돌률을 그대로 비교하면 안 된다.** 각자 자기 환경에서 평가되므로 비교용은 상대가 피해 준 덕을 본다. 같은 조건에서 보려면 본 설정으로 비교용 모델을 평가한다. 이때 `metrics.csv`에는 본 실험과 같은 이름으로 적히니 구분해 둔다.

  ```bash
  python -m src.evaluate --config configs/dqn_ocean_calm_encounter_600k.yaml --seed 0 \
      --model-path results/models/dqn_ocean_calm_encounter_avoid_600k_s0.zip
  ```

- **`origin/sub`가 이 브랜치보다 앞서 있다.** `c89cd3e`(연구 최종본)가 아직 합쳐지지 않았다. 정지 방지, 행동 반복, dueling 설정 등이 들어 있고 `src/viz/record.py`, `docs/simulator.md`처럼 이번에 고친 파일도 겹친다. 미리 계산해 보니 git 충돌 없이 합쳐지지만, 합친 코드로 테스트를 돌려 보지는 않았다.

## 6. 남은 일

1. 우분투에서 환경을 만들고 전체 테스트를 통과시킨다.
2. 본 실험을 시드 0으로 600k 학습해 학습 곡선과 충돌률을 본다. 문제가 없으면 다른 시드로 늘린다.
3. 비교용 설정도 같은 시드로 학습하고, 두 모델을 본 설정 환경에서 함께 평가한다.
4. 상황별 평가를 만든다. 지금 `evaluate.py`는 전체 성공률·충돌률만 낸다. 상황별 충돌률, 우현 회피 비율, 피한 뒤 항로 복귀 여부를 재야 목표를 달성했는지 알 수 있다. 상황 이름은 `info["encounter"]["type"]`, 판정은 `info["collision_risk_roles"]`에 있다.
5. 결과를 보고 벌점 크기(`penalty_scale`, `max_penalty`)와 `risk_weight`를 조정한다.
6. `origin/sub`의 `c89cd3e`를 합칠지 정한다. 학습을 시작한 뒤 합치면 조건이 달라질 수 있으니 먼저 정하는 편이 낫다.
7. DQN 결과가 괜찮으면 다른 알고리즘용 설정을 만든다.
