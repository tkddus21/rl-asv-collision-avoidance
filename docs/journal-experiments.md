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
| `enc_{a2c_c,a2c_d,ppo_c,ppo_d,dqn,sarsa}` | 논문의 6개 설정. 바뀐 점은 조우 선박 1~3척, 학습 날씨, 아래 시뮬레이터 수정뿐이다 |
| `enc_{dqn,sarsa}_time` | 매 스텝 시간 벌점 |
| `enc_{dqn,sarsa}_nostop` | 스로틀 0 행동 제거 |
| `enc_{dqn,sarsa}_rep5` | 한 행동을 5스텝 유지. 환경 스텝 60만과 갱신 횟수는 같다 |
| `enc_{dqn,sarsa}_rep5g` | `rep5`에서 할인율을 0.99^5 = 0.951로 낮춘 대조군. 행동 유지의 효과와 할인 지평이 길어진 효과를 나눈다 |

학습 날씨는 에피소드마다 평온과 보통을 반반으로 뽑는다. 폭풍은 파도 벌점이 도착 보상보다 훨씬 커서 뺐다.

## 시뮬레이터 수정

`enc_*`, `pilot_enc_*` 설정에는 아래 일곱 옵션이 켜져 있다. 기본값은 모두 학술대회 논문 때의 동작이라
기존 설정과 모델의 결과는 그대로다. 옵션이 다른 설정끼리는 수치를 직접 비교하지 않는다.

| 옵션 | 값 | 고친 문제 |
| --- | --- | --- |
| `traffic.encounter_weather` | `true` | 잔잔한 바다의 속력으로 만날 지점을 정해, 날씨가 나쁠수록 조우가 빗나가고 쉬워졌다. 이제 그 에피소드의 실제 날씨로 예측한다 |
| `observation.cpa_includes_current` | `true` | 관측의 상대속도·DCPA·TCPA에 해류가 빠져, 보상이 벌하는 위험과 다른 값을 보았다 |
| `observation.yaw_rate_by_max` | `true` | 회두각속도 관측이 전타에서도 0.015에 그쳤다. 이제 이 배의 최대 회두각속도로 나눠 -1~1을 쓴다 |
| `ship.nomoto_ref_speed_mps` | `5.83` | 멈춘 배도 초당 5.2도로 제자리에서 돌았다. 이제 회전 속도가 속력에 비례한다. 크기는 아래 자료에 맞춰 `nomoto_K`를 0.15에서 0.233으로, `nomoto_T`를 8초에서 12초로 바꿨다 |
| `ship.turn_drag_coef` | `0.11` | 급하게 돌아도 느려지지 않았다. 이제 실제 배처럼 돌 때 속력이 준다 |
| `traffic.boundary` | `respawn` | 타선이 해역 경계에 붙어 멈추는데 속도는 남아 있었다. 이제 나간 배 대신 자선에서 500 m 이상 떨어진 경계에서 새 배가 들어온다 |
| `traffic.reaction_turn` | `starboard` | 반응형 타선이 COLREGs와 반대인 좌현으로 피했다 |

### 선회 성능의 근거

기준은 길이 28.9 m인 노르웨이 조사선 Gunnerus의 실선 선회시험이다
([Tjøswold 2012, NTNU 석사논문](https://hdl.handle.net/11250/238163), 표 5.3~5.6, 그림 5.7, 5.8, 5.13, 5.15).
거리는 배 길이(L)의 배수다. 참고한 문헌 전체는 [docs/paper/reference.md](paper/reference.md)에 있다.

| 항목 | 실선 28.9 m | 수정 전 시뮬레이터 | 지금 시뮬레이터 |
| --- | --- | --- | --- |
| 전속 접근 속력 | 11.6~12.3노트 | 11.3노트 | 11.3노트 |
| 선회종거 (35도) | 2.55~3.09L | 3.5L | 2.9L |
| 전술직경 (35도) | 2.73~3.08L | 4.7L | 3.1L |
| 720도 도는 시간 (전속, 35도) | 약 150초 | 145초 | 149초 |
| 계속 돌 때의 회전 속도 (전속, 35도) | 초당 약 4.8도 | 초당 5.2도 | 초당 4.9도 |
| 선회 중 감속 (전속, 35도) | 약 50% (계산값) | 없음 | 40% |
| 회전 속도 / 감속 (전속, 20도) | 초당 4.9도 / 29% | 초당 3.0도 / 없음 | 초당 3.9도 / 18% |
| 전술직경 (20도) | 3.8~4.5L | 7.6L | 5.2L |

실선의 거리는 논문 표의 값이다. 시간, 회전 속도, 20도의 감속은 논문 그림에서 읽은 값이라 오차가 있다. 35도의
감속은 그림 5.15의 원 지름 약 76 m와 회전 속도로 계산했고, 그림 5.13의 타각 기록이 그림 5.15와 같은 시험이라고 보았다.
2월 27일 시험은 표시상 35도였지만 실제 타각이 36~43도였다. 35도 범위에는 이 값도 들어 있다.

다른 배도 비슷하다. 실습선 새바다호의 실선시험은 35도에서 선회종거 3.0L, 전술직경 3.5L, 감속 45~48%다
([안영수 외 2005](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART000976985)).
[9.77톤 어선 13.6 m의 시뮬레이션](https://koreascience.kr/article/JAKO202308243373207.pdf)에서는 속력이 2노트에서
8노트로 변해도 전술직경이 약 10%만 변한다. 그래서 `K = K_ref * u / u_ref`, `T = T_ref * u_ref / u`로 두었다.
선회 중 감속은 `turn_drag_coef * (L * r)^2 / u`로 넣었다. `K_ref` 0.233, `T_ref` 12초, `turn_drag_coef` 0.11은
위 실선 값에 맞춘 것이다.

한계: 회전 속도가 타각에 정비례하는 모델이라 35도에 맞추면 20도에서는 실선보다 덜 돈다. Gunnerus는 폭이 넓고
(9.6 m) 타가 두 개라 30 m급 배 전체를 대표하지는 않는다. 타가 돌아가는 시간은 따로 두지 않고 `T`에 포함해 보았다.

수정 전후의 기준선 성공률 (조우 1~3척, 평가 시드 10000번부터, 직진 200판, 회피 규칙 60판):

| 날씨 | 직진: 수정 전 | 직진: 수정 후 | 회피 규칙: 수정 전 | 회피 규칙: 수정 후 |
| --- | --- | --- | --- | --- |
| 평온 | 14% | 8% | 88% | 97% |
| 보통 | 41% | 7% | 88% | 93% |
| 폭풍 | 67% | 8% | 85% | 53% |

좌표계는 x=동, y=북이고 heading과 러더 모두 **양수가 좌현**이다.

## 평가 조건

조건마다 200 에피소드이고, 에피소드 시드는 10000번부터라 학습 시드와 겹치지 않는다.

| 조건 | 내용 |
| --- | --- |
| `encounter` | 학습 분포와 같은 조우 1~3척, 평온과 보통 반반 |
| `calm`, `moderate` | 조우는 같고 날씨를 하나로 고정 |
| `encounter4` | 4척 모두 조우 (날씨는 반반) |
| `ships8`, `ships16` | 선박 수 증가 (날씨는 반반) |
| `original` | 학술대회 논문의 타선과 날씨(평온) |

통계 단위는 학습 시드다. 신뢰구간은 시드 부트스트랩, 검정은 짝지은 부호 뒤집기 순열 검정에 Holm 보정을 쓴다.
