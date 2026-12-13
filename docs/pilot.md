# Pilot: dev 200장

- teacher: Qwen3.8-27B-INT4, 스키마 없음, greedy. student: Qwen3.5-2B zero-shot, 스키마 강제, greedy.
- 프롬프트 `configs/prompts.yaml`, 실행 설정 `configs/runtime.yaml`, 원본 결과 `outputs/pilot/`
- 표의 T = teacher, S = student. 예측은 모델이 출력한 true/false, AP는 p(true)/(p(true)+p(false)) 점수로 계산.
- precision의 `-`는 양성 예측이 하나도 없다는 뜻이며, 평균에서는 0으로 계산.
- teacher 파싱 실패 1장은 precision/recall/F1에서 모두 false로 계산. AP에는 출력 안의 값 위치 점수를 사용.
- dev는 희귀 flag를 일부러 더 넣은 분할이라 precision과 AP는 실제 주행 분포의 값이 아님.

## flag별 성능

| flag | 양성 | T P | S P | T R | S R | T F1 | S F1 | T AP | S AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain | 15 | 0.867 | 0.625 | 0.867 | 1.000 | 0.867 | 0.769 | 0.955 | 0.970 |
| snow | 5 | 0.800 | 0.500 | 0.800 | 1.000 | 0.800 | 0.667 | 0.927 | 0.967 |
| fog | 5 | 0.714 | 0.312 | 1.000 | 1.000 | 0.833 | 0.476 | 1.000 | 0.943 |
| slushy_or_snowy_road | 5 | 0.500 | 0.333 | 1.000 | 1.000 | 0.667 | 0.500 | 1.000 | 1.000 |
| dark | 5 | 0.143 | 0.111 | 1.000 | 1.000 | 0.250 | 0.200 | 0.358 | 0.341 |
| tunnel | 5 | 0.500 | 0.417 | 1.000 | 1.000 | 0.667 | 0.588 | 0.481 | 0.563 |
| sun_glare | 12 | 0.500 | 1.000 | 0.583 | 0.417 | 0.538 | 0.588 | 0.704 | 0.498 |
| tunnel_exposure | 6 | 0.333 | 0.500 | 0.167 | 1.000 | 0.222 | 0.667 | 0.524 | 0.783 |
| windshield_contamination | 33 | 0.300 | 0.243 | 0.091 | 0.273 | 0.140 | 0.257 | 0.263 | 0.239 |
| construction_zone | 13 | 0.611 | 0.480 | 0.846 | 0.923 | 0.710 | 0.632 | 0.852 | 0.858 |
| **평균** |  | **0.527** | **0.452** | **0.735** | **0.861** | **0.569** | **0.534** | **0.706** | **0.716** |

### 맞은 수와 틀린 수

| flag | 양성 | T 정탐 | T 오탐 | T 미탐 | S 정탐 | S 오탐 | S 미탐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain | 15 | 13 | 2 | 2 | 15 | 9 | 0 |
| snow | 5 | 4 | 1 | 1 | 5 | 5 | 0 |
| fog | 5 | 5 | 2 | 0 | 5 | 11 | 0 |
| slushy_or_snowy_road | 5 | 5 | 5 | 0 | 5 | 10 | 0 |
| dark | 5 | 5 | 30 | 0 | 5 | 40 | 0 |
| tunnel | 5 | 5 | 5 | 0 | 5 | 7 | 0 |
| sun_glare | 12 | 7 | 7 | 5 | 5 | 0 | 7 |
| tunnel_exposure | 6 | 1 | 2 | 5 | 6 | 6 | 0 |
| windshield_contamination | 33 | 3 | 7 | 30 | 9 | 28 | 24 |
| construction_zone | 13 | 11 | 7 | 2 | 12 | 13 | 1 |

## 대분류별 성능

| 대분류 | 양성 | T P | S P | T R | S R | T F1 | S F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| environmental_shift | 37 | 0.467 | 0.430 | 0.946 | 1.000 | 0.625 | 0.602 |
| exposure_anomaly | 18 | 0.500 | 0.647 | 0.444 | 0.611 | 0.471 | 0.629 |
| windshield_contamination | 33 | 0.300 | 0.243 | 0.091 | 0.273 | 0.140 | 0.257 |
| construction_zone | 13 | 0.611 | 0.480 | 0.846 | 0.923 | 0.710 | 0.632 |
| **평균 F1** |  |  |  |  |  | **0.486** | **0.530** |

## teacher JSON 파싱

- 코드블록(```` ```json ````)을 벗긴 뒤 파싱 실패: **1 / 200 (0.5%)**
- 코드블록으로 감싼 출력: 199 / 200. 출력 전체를 그대로 JSON으로 읽으면 200 / 200장이 실패하므로 코드블록 제거가 필요함.

실패 예시 `22722330-a184135b.jpg` (JSON 오류: Expecting value: line 1 column 1 (char 0)):

~~~text
It is not possible to determine the exact truth values for some conditions with 100% certainty from a single static image without additional context, but based on visual evidence:

```json
{
  "rain": false,
  "snow": false,
  "fog": false,
  "slushy_or_snowy_road": false,
  "dark": false,
  "tunnel": false,
  "sun_glare": false,
  "tunnel_exposure": false,
  "windshield_contamination": false,
  "construction_zone": false
}
```
~~~

## 처리 속도

| 모델 | 장/초 | 200장 추론 | 모델 로드 |
| --- | ---: | ---: | ---: |
| teacher | 0.89 | 225초 | 58초 |
| student | 8.47 | 24초 | 21초 |

teacher 라벨링 예상 시간 (로드 포함, 이번 속도가 유지된다고 가정):

| N | 예상 시간 |
| --- | ---: |
| 3,000 | 57분 (1.0시간) |
| 5,000 | 95분 (1.6시간) |
| 10,000 | 189분 (3.1시간) |

## teacher 오답 예시

teacher 오류가 많은 flag 5개에서, 가장 확신하며 틀린 이미지를 하나씩 골랐음.

| 이미지 | 기준 flag | GT 양성 | teacher 양성 | teacher 점수 |
| --- | ---: | ---: | ---: | ---: |
| 133b4f4b-673a19c2.jpg | windshield_contamination | sun_glare, windshield_contamination | (모두 false) | 0.001 |
| 0e301b25-126847f0.jpg | dark | (모두 false) | dark | 0.971 |
| 62b5d77b-6e053bb6.jpg | sun_glare | rain, sun_glare | rain | 0.000 |
| a9e9f579-61427abd.jpg | construction_zone | rain | rain, construction_zone | 0.988 |
| 3b3f0c0f-4b03e567.jpg | tunnel_exposure | tunnel_exposure, construction_zone | tunnel | 0.016 |

## 해석 (오답 이미지를 직접 확인)

- 대분류 평균 F1 차이(teacher - student)는 -0.044, 95% 부트스트랩 구간은 [-0.128, 0.036] (이미지 재표본 2,000회).
- dark: teacher 오탐 30장은 모두 GT가 night이면서 illumination == artificial인 이미지. 확인한 4장에는 가로등, 신호등, 다른 차의 불빛이 보임. teacher가 "불빛이 전혀 없음"이 아니라 "밤"으로 판단한 것으로 보임.
- tunnel / tunnel_exposure: 둘을 합치면 두 모델 모두 터널 11장을 전부 찾고 오탐은 1장. 틀리는 것은 빛 노출 구분뿐임.
- windshield_contamination: teacher 미탐 30장 중 6장을 보니 오염이 흐릿하거나 축소한 이미지에서는 거의 보이지 않음. GT 기준이 프롬프트의 "시야를 가림"보다 느슨한 것으로 보임.
- construction_zone 오탐 예시 a9e9f579-61427abd.jpg에는 주황색 콘과 차단대가 보여 GT 누락일 가능성이 있음.
