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
| `enc_{a2c_c,a2c_d,ppo_c,ppo_d,dqn,sarsa}` | 논문의 6개 설정. 바뀐 점은 조우 선박 1~3척과 아래 시뮬레이터 수정뿐이다 |
| `enc_{dqn,sarsa}_time` | 매 스텝 시간 벌점 |
| `enc_{dqn,sarsa}_nostop` | 스로틀 0 행동 제거 |
| `enc_{dqn,sarsa}_rep5` | 한 행동을 5스텝 유지. 환경 스텝 60만과 갱신 횟수는 같다 |
| `enc_{dqn,sarsa}_rep5g` | `rep5`에서 할인율을 0.99^5 = 0.951로 낮춘 대조군. 행동 유지의 효과와 할인 지평이 길어진 효과를 나눈다 |

## 시뮬레이터 수정

`enc_*`, `pilot_enc_*` 설정에는 아래 여섯 옵션이 켜져 있다. 기본값은 모두 학술대회 논문 때의 동작이라
기존 설정과 모델의 결과는 그대로다. 옵션이 다른 설정끼리는 수치를 직접 비교하지 않는다.

| 옵션 | 값 | 고친 문제 |
| --- | --- | --- |
| `traffic.encounter_weather` | `true` | 잔잔한 바다의 속력으로 만날 지점을 정해, 날씨가 나쁠수록 조우가 빗나가고 쉬워졌다. 이제 그 에피소드의 실제 날씨로 예측한다 |
| `observation.cpa_includes_current` | `true` | 관측의 상대속도·DCPA·TCPA에 해류가 빠져, 보상이 벌하는 위험과 다른 값을 보았다 |
| `observation.yaw_rate_by_max` | `true` | 회두각속도 관측이 전타에서도 0.015에 그쳤다. 이제 이 배의 최대 회두각속도로 나눠 -1~1을 쓴다 |
| `ship.nomoto_ref_speed_mps` | `5.83` | 멈춘 배도 초당 5.2도로 제자리에서 돌았다. 이제 회전 속도가 속력에 비례한다. 크기는 아래 자료에 맞춰 `nomoto_K`를 0.15에서 0.204로 올렸다 |
| `traffic.boundary` | `respawn` | 타선이 해역 경계에 붙어 멈추는데 속도는 남아 있었다. 이제 나간 배 대신 자선에서 500 m 이상 떨어진 경계에서 새 배가 들어온다 |
| `traffic.reaction_turn` | `starboard` | 반응형 타선이 COLREGs와 반대인 좌현으로 피했다 |

### 선회 성능의 근거

타각 35도로 돌 때의 선회권을 배 길이(L)의 배수로 비교했다.

| 배 | 속력 | 선회종거 | 전술직경 |
| --- | --- | --- | --- |
| [어업실습선 85 m, 실선 시운전](https://www.mdpi.com/2077-1312/9/6/569) | 약 14노트 | 2.7L | 2.8L |
| [9.77톤 어선 13.6 m, 모형시험 기반 시뮬레이션](https://koreascience.kr/article/JAKO202308243373207.pdf) | 2~8노트 | 2.86~3.29L | 3.75~3.36L |
| IMO 기준 상한 (길이 100 m 이상에 적용, 참고용) | - | 4.5L | 5L |
| 수정 전 시뮬레이터 30 m, 전속 / 반속 | 11.3 / 6.1노트 | 3.5L / 1.9L | 4.7L / 2.5L |
| 수정 후 시뮬레이터 30 m, 전속 / 반속 | 11.3 / 6.1노트 | 2.8L / 2.8L | 3.6L / 3.6L |

어선 자료에서 속력이 4배가 되어도 전술직경은 약 10%만 변한다. 그래서 `K = K_ref * u / u_ref`,
`T = T_ref * u_ref / u`로 두었다. `K_ref` 0.204는 어선의 8노트 선회(프루드 수 0.356, 우리 배 전속은
0.34)에 타 회전 속도 4도/초를 넣어 맞춘 무차원 게인 1.05를 30 m, 5.83 m/s로 환산한 값이고,
`T_ref`는 기존 8초를 유지했다. 전속·전타의 회전 속도는 초당 약 7.1도다.

한계: 30 m급 실선의 회전 속도 실측값은 찾지 못했다. 이 모델에는 선회 중의 감속이 없어, 실제 배는 같은
크기의 원을 더 천천히 돈다. 타가 돌아가는 시간도 따로 두지 않고 `T`에 포함해 보았다.

수정 전후의 기준선 성공률 (조우 1~3척, 평가 시드 10000번부터, 직진 200판, 회피 규칙 60판):

| 날씨 | 직진: 수정 전 | 직진: 수정 후 | 회피 규칙: 수정 전 | 회피 규칙: 수정 후 |
| --- | --- | --- | --- | --- |
| 평온 | 14% | 8% | 88% | 98% |
| 보통 | 41% | 7% | 88% | 92% |
| 폭풍 | 67% | 9% | 85% | 58% |

좌표계는 x=동, y=북이고 heading과 러더 모두 **양수가 좌현**이다.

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
