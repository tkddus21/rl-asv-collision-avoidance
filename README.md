# 강화학습 기반 자율운항선박 충돌회피

> RL-based Collision Avoidance for Autonomous Surface Vessels

DQN, PPO, SAC 등 강화학습 알고리즘을 시뮬레이션 환경에 적용하여 자율운항선박의
동적 충돌회피·기상회피 성능을 비교·검증하는 프로젝트.

환경은 두 종류다.

- **`ASVGridEnv`** — 2D 그리드월드 (이산 좌표·이산 행동). 충돌회피 기본 과제.
- **`ASVOceanEnv`** — 기후·해양 데이터 결합 연속제어 시뮬레이터 (연속 좌표, 러더/스로틀
  연속 행동, 노모토 운동학). 해류·파고·바람이 절차적으로 합성되며, 에피소드 단위 기후
  레짐(평온/보통/폭풍)이 필드 통계를 결정한다. 충돌회피에 더해 기상 회피·에너지 효율
  항로 학습을 다룬다.

## 프로젝트 구조

```text
── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── environment.yml
│
├── configs/
│   ├── dqn_easy.yaml          # ASVGridEnv + DQN
│   ├── ppo_medium.yaml        # ASVGridEnv + PPO
│   └── sac_ocean_calm.yaml    # ASVOceanEnv + SAC (평온 레짐)
│
├── src/
│   ├── envs/
│   │   ├── __init__.py        # ASVGrid-v0 / ASVOcean-v0 등록
│   │   ├── asv_grid_env.py    # 그리드월드 환경
│   │   ├── asv_ocean_env.py   # 기후·해양 결합 연속제어 환경
│   │   └── ocean/             # 물리 엔진 (필드 생성기·선박 동역학·트래픽·보상·렌더러)
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── examples/                  # 과거 팀 결과보고서 코드 (Tkinter + TensorFlow)
│   ├── gridworld_env_demo.py  #   김은서팀: 20×20 Tkinter 시뮬레이터
│   └── rl_agents_demo.py      #   손선아팀: SARSA/DQN/A2C/PPO 직접 구현
│
├── tests/                     # 물리 엔진·환경 단위테스트 (pytest)
│
├── watch_policy.py            # ASVGridEnv 정책 항적 관찰 (터미널 ASCII)
├── watch_ocean_policy.py      # ASVOceanEnv 정책 항적 저장 (matplotlib PNG)
│
├── notebooks/
│   └── run_colab.ipynb
│
├── results/
│   ├── figures/
│   └── metrics.csv
│
└── docs/
    ├── run-guide.md           # 코드별 실행 가이드 (실측 검증 포함)
    ├── code-analysis.md       # 코드 분석 + ASVOceanEnv 설계 기록
    └── paper/
```

## 설치

```bash
# option A: pip
pip install -r requirements.txt

# option B: conda
conda env create -f environment.yml
conda activate rl-asv
```

## 사용법

> ⚠️ 반드시 저장소 루트에서 `-m` 모듈 형태로 실행해야 한다.
> `python src/train.py`는 `ModuleNotFoundError`로 실패한다
> ([docs/run-guide.md](docs/run-guide.md) 참고).

### 학습

```bash
# 그리드월드 (이산 행동 — DQN/PPO)
python -m src.train --config configs/dqn_easy.yaml
python -m src.train --config configs/ppo_medium.yaml

# 기후·해양 결합 시뮬레이터 (연속 행동 — PPO/SAC)
python -m src.train --config configs/sac_ocean_calm.yaml
```

### 평가

```bash
python -m src.evaluate --config configs/dqn_easy.yaml
python -m src.evaluate --config configs/sac_ocean_calm.yaml
```

학습된 정책을 여러 에피소드에 대해 굴려 성공률/충돌률/평균 경로 효율 등을 계산하고
`results/metrics.csv`에 기록, `results/figures/`에 시각화 결과를 저장합니다.

### 항적 시각화

```bash
python watch_policy.py --config configs/dqn_easy.yaml              # 그리드: 터미널 ASCII
python watch_ocean_policy.py --config configs/sac_ocean_calm.yaml  # 오션: PNG 프레임 저장
```

### 테스트

```bash
python -m pytest tests/ -v
```

## 환경 개요

### ASVGridEnv (`src/envs/asv_grid_env.py`)

Gymnasium 인터페이스를 따르는 2D 그리드월드로, 자율운항선박(ASV)이 정적/동적 장애물
(타 선박)을 회피하며 목표 지점까지 도달하는 과제를 다룹니다. 난이도(장애물 수, 동적 여부,
그리드 크기 등)는 YAML 설정 파일로 제어합니다.

### ASVOceanEnv (`src/envs/asv_ocean_env.py`)

기후·해양 데이터를 결합한 연속제어 환경입니다.

- **기후 레짐** (`calm`/`moderate`/`storm`) — 에피소드 단위로 샘플링되며 해류·풍속·파고의
  통계를 결정. 관측에 one-hot으로 포함되어 정책이 레짐에 조건화됩니다.
- **해양 필드** — numpy FFT 스펙트럴 합성으로 생성되는 매끄러운 해류/바람 벡터장과 파고
  스칼라장. 에피소드 중 Ornstein-Uhlenbeck 과정으로 서서히 변화 (외부 데이터·의존성 없음).
- **선박 동역학** — 1차 노모토 회두 모델 + 관성 지연 + 해류 표류 + 풍랑 저항.
  파고가 안전운항한계(`hs_limit_m`)를 넘으면 저항이 급증합니다.
- **보상** — 목표 접근 셰이핑, CPA(최근접점) 기반 근접위험, 내항성 한계 초과, 연료비용,
  충돌/좌초/도달 종료 항으로 구성. 기상 회피 + 에너지 효율 항로(weather routing)를
  학습하도록 설계되어 있습니다.

## 문서

- [docs/ocean-simulator.md](docs/ocean-simulator.md) — **ASVOceanEnv 전용 기술 문서.**
  기후·해양 데이터 모델, 선박 동역학과 캘리브레이션, MDP 명세, YAML 전체 레퍼런스,
  구현 검토 결과(수정된 문제·알려진 한계), 보상 튜닝 가이드, 확장 로드맵.
- [docs/run-guide.md](docs/run-guide.md) — **코드별 실행 가이드.** 시뮬레이터 실행, 학습,
  GUI 시각화를 코드 4종별로 정리. 의존성 설치, VS Code 설정, 자주 겪는 문제, 실행 검증 기록 포함.
- [docs/code-analysis.md](docs/code-analysis.md) — 저장소 전체 코드 분석. 환경/보상/관측 설계,
  학습·평가 파이프라인, `examples/`의 과거 팀 코드(김은서팀·손선아팀) 분석, 확인된 문제점,
  ASVOceanEnv 설계 기록.
