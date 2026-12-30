# 논문지 확장 실험 실행 방법

학술대회 논문의 과제는 장애물을 무시하고 목표로 직진하는 제어기도 거의 성공한다. 그래서 회피 능력을
비교하기 어렵다. 이 실험은 자선의 경로를 실제로 가로지르는 **조우 선박**을 넣어 6개 설정을 다시 비교하고,
DQN과 Expected SARSA의 정지 문제를 줄이는 처방을 비교한다.

## 실행

학습과 평가는 **한 컴퓨터에서 끝까지** 돌린다. 가치 기반 정책은 컴퓨터가 바뀌면 같은 가중치라도
에피소드 결과가 달라진다. Mac에서는 `caffeinate -i`를 붙여 잠자기를 막는다.

```bash
# 1. 시간 벌점 값 고르기 (18회)
caffeinate -i python -m src.run_journal pilot --parallel 6
python -m src.summarize_journal --condition encounter

# 2. 고른 값을 configs/enc_dqn_time.yaml, configs/enc_sarsa_time.yaml의 time_penalty에 적는다
#    (지금 들어 있는 0.03은 임시값이다)

# 3. 본 실험 (90회 + 120회)
caffeinate -i python -m src.run_journal main --parallel 6
caffeinate -i python -m src.run_journal remedy --parallel 6

# 4. 기준선 제어기
python -m src.eval_matrix --baseline straight
python -m src.eval_matrix --baseline avoid

# 5. 집계
python -m src.summarize_journal --condition encounter --compare enc_dqn enc_dqn_time enc_dqn_nostop enc_dqn_rep5 enc_dqn_rep5g
```

중간에 끊기면 같은 명령을 다시 실행한다. 끝난 학습과 평가는 건너뛴다. 학습 도중 끊긴 실행은 처음부터
다시 학습한다. 설정을 바꾼 뒤 다시 돌리려면 `results/run_logs/journal/`의 해당 `.trained` 파일과
`results/journal/eval/`의 해당 결과를 먼저 지운다.

## 설정

| 이름 | 내용 |
| --- | --- |
| `enc_{a2c_c,a2c_d,ppo_c,ppo_d,dqn,sarsa}` | 논문의 6개 설정. 바뀐 점은 선박 4척 중 1~3척을 조우 선박으로 만든 것뿐이다 |
| `enc_{dqn,sarsa}_time` | 매 스텝 시간 벌점 |
| `enc_{dqn,sarsa}_nostop` | 스로틀 0 행동 제거 |
| `enc_{dqn,sarsa}_rep5` | 한 행동을 5스텝 유지. 환경 스텝 60만과 갱신 횟수는 같다 |
| `enc_{dqn,sarsa}_rep5g` | `rep5`에서 할인율을 0.99^5 = 0.951로 낮춘 대조군. 행동 유지의 효과와 할인 지평이 길어진 효과를 나눈다 |

## 평가 조건

조건마다 200 에피소드이고, 에피소드 시드는 10000번부터라 학습 시드와 겹치지 않는다.

| 조건 | 내용 |
| --- | --- |
| `encounter` | 학습 분포와 같은 조우 1~3척 |
| `encounter4` | 4척 모두 조우 |
| `ships8`, `ships16` | 선박 수 증가 |
| `moderate` | 해상 상태 악화 |
| `original` | 학술대회 논문의 과제 |

통계 단위는 학습 시드다. 신뢰구간은 시드 부트스트랩, 검정은 짝지은 부호 뒤집기 순열 검정에 Holm 보정을 쓴다.
