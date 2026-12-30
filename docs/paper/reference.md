# 참고문헌

연구에 참고한 문헌을 모으는 문서다. 새 문헌은 해당하는 절에 아래 양식으로 추가한다.

```
### [번호] 저자 (연도). 제목
- 출처: 학술지, 권(호), 쪽. DOI 또는 링크
- 내용: 이 문헌에서 확인한 것
- 쓴 곳: 우리 연구의 어디에 썼는지
- 확인: 원문 / 초록만 / 서지만 (확인한 날짜)
```

번호는 이 문서 안에서만 쓰고, 한 번 붙인 번호는 바꾸지 않는다. 논문에 인용하기 전에 "초록만", "서지만"인
문헌은 원문을 확인한다.

## 1. 배의 회전 성능

### [1] Tjøswold, S. (2012). Verifying and Validation of a Manoeuvring Model for NTNU's Research Vessel R/V Gunnerus
- 출처: 석사논문, Norwegian University of Science and Technology (NTNU). <https://hdl.handle.net/11250/238163>
- 내용: 길이 28.9 m, 폭 9.6 m 조사선의 실선 선회시험. 타각 35도, 9.3~12.3노트에서 전술직경 78.9~89.0 m, 선회종거
  73.7~89.3 m (표 5.3~5.6). 720도를 도는 데 약 150초 (그림 5.13에서 읽음).
- 쓴 곳: `enc_*` 설정의 `nomoto_K`, `nomoto_T`, `turn_drag_coef`를 정한 **기준 자료**
- 확인: 원문 5장의 선회시험 부분 (2026-12-30)

### [2] 안영수, 강일권, 조효제, 김형석, 김정창, 김민석, 이춘기 (2005). 실선시험에 의한 새바다호의 조종 성능에 관한 고찰
- 영문 제목: A study on the manoeuvrability of T/S SAEBADA by real sea trials
- 출처: 수산해양기술연구, 41(4), 289-295.
  [KCI](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART000976985)
- 내용: 타각 35도에서 선회종거 2.97~3.00L, 전술직경 3.50~3.52L, 선회 중 감속 45~48%. K = 0.11 /s, T = 4.7 s.
- 쓴 곳: 선회 중에 속력이 절반 가까이 준다는 근거
- 확인: 초록만 (2026-12-30). 배의 길이는 초록에 없다.

### [3] 김동진, 안해성, 조경희, 여동진 (2023). 9.77톤급 소형어선의 3자유도 구속모형시험을 통한 선속 별 운항성능 추정
- 영문 제목: Estimation of a 9.77 G/T Small Fishing Vessel's Operating Performance Depending on Forward Speed Based on
  3-DoF Captive Model Tests
- 출처: 한국항해항만학회지, 47(6), 305-314. <https://doi.org/10.5394/KINPR.2023.47.6.305>
- 내용: 길이 13.6 m 어선의 모형시험 기반 시뮬레이션. 속력 2~8노트에서 선회종거 2.86~3.29L, 전술직경 3.75~3.36L.
- 쓴 곳: 선회권의 크기가 속력과 거의 무관하므로 회전 속도를 속력에 비례하게 둔 근거
- 확인: 원문 그림 13 (2026-12-30)

### [4] Kim, S.-H., Lee, C.-K., & Lee, S.-M. (2021). Estimation of Maneuverability of Fishing Vessel Considering Hull-Form Characteristics
- 출처: Journal of Marine Science and Engineering, 9(6), 569. <https://doi.org/10.3390/jmse9060569>
- 내용: 수선간장 85 m 어업실습선의 해상 시운전. 약 14노트에서 선회종거 227 m (2.7L), 전술직경 235 m (2.8L).
- 쓴 곳: 처음 값을 정할 때의 비교 자료. 지금은 [1]이 기준이다.
- 확인: 웹 원문의 자동 요약으로 수치만 확인 (2026-12-30). 표 5와 타각은 원문에서 다시 확인해야 한다.

### [5] International Maritime Organization (2002). Standards for Ship Manoeuvrability, Resolution MSC.137(76)
- 출처: 2002년 12월 4일 채택.
  [IMO 원문](https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.137(76).pdf)
- 내용: 선회종거와 전술직경의 정의. 길이 100 m 이상인 배에 적용하며 상한은 선회종거 4.5L, 전술직경 5L.
- 쓴 곳: 선회시험 용어와 측정 방법. 우리 배는 30 m라 상한은 참고만 했다.
- 확인: 원문의 적용 범위와 정의 (2026-12-30)

### [6] 김기윤 (1999). 선속이 선회권에 미치는 영향에 관한 연구
- 영문 제목: The Effect of the Speed of a Ship on Her Turning Circle
- 출처: 수산해양기술연구, 35(3). [KoreaScience](https://www.koreascience.or.kr/article/JAKO199910102442600.page)
- 내용: 실선 실험에서 속력을 약 3배로 올리면 전술직경이 평균 21% 커졌다.
- 쓴 곳: 값을 정하는 데는 쓰지 않았다. [3]과 함께 속력의 영향이 크지 않다는 참고 자료다.
- 확인: 초록만 (2026-12-30). 쪽 번호는 원문에서 확인해야 한다.

## 2. 배의 운동 모델

### [7] Nomoto, K., Taguchi, T., Honda, K., & Hirano, S. (1957). On the steering qualities of ships
- 출처: International Shipbuilding Progress, 4(35), 354-370. <https://doi.org/10.3233/ISP-1957-43504>
- 내용: 노모토 모델의 원 논문
- 쓴 곳: 시뮬레이터의 회전 모델 `T·ṙ + r = K·δ` (`src/envs/ocean/ship_dynamics.py`)
- 확인: 서지만 (2026-12-30)

## 3. 강화학습

기존 코드와 문서에 이름이 적혀 있던 문헌이다.

### [8] van Seijen, H., van Hasselt, H., Whiteson, S., & Wiering, M. (2009). A Theoretical and Empirical Analysis of Expected Sarsa
- 출처: IEEE Symposium on Adaptive Dynamic Programming and Reinforcement Learning (ADPRL), 177-184.
  <https://doi.org/10.1109/ADPRL.2009.4927542>
- 쓴 곳: `src/algos/expected_sarsa.py`
- 확인: 서지만 (2026-12-30)

### [9] Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., & de Freitas, N. (2016). Dueling Network Architectures for Deep Reinforcement Learning
- 출처: Proceedings of the 33rd International Conference on Machine Learning, PMLR 48, 1995-2003.
  <https://proceedings.mlr.press/v48/wangf16.html>
- 쓴 곳: `src/algos/dueling.py`
- 확인: 서지만 (2026-12-30)

### [10] Ng, A. Y., Harada, D., & Russell, S. J. (1999). Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping
- 출처: Proceedings of the 16th International Conference on Machine Learning, 278-287.
  <https://mlanthology.org/icml/1999/ng1999icml-policy/>
- 쓴 곳: 목표에 가까워질 때 주는 보상 (`src/envs/ocean/rewards.py`)
- 확인: 서지만 (2026-12-30)
