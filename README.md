# 강화학습 기반 자율운항선박 충돌회피
> RL-based Collision Avoidance for Autonomous Surface Vessels

DQN, PPO 등 강화학습 알고리즘을 그리드월드 시뮬레이션 환경에 적용하여
자율운항선박의 동적 충돌회피 성능을 비교·검증하는 프로젝트.

## 프로젝트 구조

```
── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── configs/
│   ├── dqn_easy.yaml
│   ├── ppo_medium.yaml
│   └── ...
│
├── src/
│   ├── envs/
│   │   ├── __init__.py
│   │   └── asv_grid_env.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── notebooks/
│   └── run_colab.ipynb
│
├── results/
│   ├── figures/
│   └── metrics.csv
│
└── docs/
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

### 학습

```bash
python src/train.py --config configs/dqn_easy.yaml
python src/train.py --config configs/ppo_medium.yaml
```

### 평가

```bash
python src/evaluate.py --config configs/dqn_easy.yaml --model-path results/models/dqn_easy.zip
```

학습된 정책을 여러 에피소드에 대해 굴려 성공률/충돌률/평균 경로 효율 등을 계산하고
`results/metrics.csv`에 기록, `results/figures/`에 시각화 결과를 저장합니다.

## 환경 개요

`src/envs/asv_grid_env.py`의 `ASVGridEnv`는 Gymnasium 인터페이스를 따르는 2D 그리드월드로,
자율운항선박(ASV)이 정적/동적 장애물(타 선박)을 회피하며 목표 지점까지 도달하는 과제를 다룹니다.
난이도(장애물 수, 동적 여부, 그리드 크기 등)는 YAML 설정 파일로 제어합니다.
