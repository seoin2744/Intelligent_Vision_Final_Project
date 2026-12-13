# 데이터 통계

- 라벨이 있는 이미지: train 69,863장, val 10,000장
- 규칙: `configs/edge_cases.yaml`, 생성: `src/experiments/data_stats.py`

## flag별 양성

| flag | train 양성 | train 비율 | val 양성 | val 비율 |
| --- | ---: | ---: | ---: | ---: |
| rain | 2,579 | 3.69% | 341 | 3.41% |
| snow | 42 | 0.06% | 2 | 0.02% |
| fog | 90 | 0.13% | 14 | 0.14% |
| slushy_or_snowy_road | 306 | 0.44% | 42 | 0.42% |
| dark | 64 | 0.09% | 7 | 0.07% |
| sun_glare | 1,446 | 2.07% | 217 | 2.17% |
| tunnel | 30 | 0.04% | 6 | 0.06% |
| tunnel_exposure | 118 | 0.17% | 22 | 0.22% |
| windshield_contamination | 13,570 | 19.42% | 2,053 | 20.53% |
| construction_zone | 1,398 | 2.00% | 220 | 2.20% |

## 대분류별 양성

| 대분류 | train 양성 | train 비율 | val 양성 | val 비율 |
| --- | ---: | ---: | ---: | ---: |
| environmental_shift | 3,071 | 4.40% | 408 | 4.08% |
| exposure_anomaly | 1,543 | 2.21% | 239 | 2.39% |
| windshield_contamination | 13,570 | 19.42% | 2,053 | 20.53% |
| construction_zone | 1,398 | 2.00% | 220 | 2.20% |

## 이미지당 양성 flag 수

| 구분 | train 장수 | train 비율 | val 장수 | val 비율 |
| --- | ---: | ---: | ---: | ---: |
| flag 0개 | 51,379 | 73.54% | 7,251 | 72.51% |
| flag 1개 | 17,357 | 24.84% | 2,578 | 25.78% |
| flag 2개 이상 | 1,127 | 1.61% | 171 | 1.71% |

## flag 쌍별 동시 양성 수 (train)

대각선은 해당 flag의 전체 양성 수입니다.

| flag | rain | snow | fog | slushy_or_snowy_road | dark | sun_glare | tunnel | tunnel_exposure | windshield_contamination | construction_zone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain | 2,579 | 0 | 18 | 2 | 0 | 66 | 0 | 1 | 0 | 52 |
| snow | 0 | 42 | 0 | 17 | 0 | 1 | 0 | 0 | 0 | 0 |
| fog | 18 | 0 | 90 | 4 | 0 | 3 | 0 | 0 | 33 | 1 |
| slushy_or_snowy_road | 2 | 17 | 4 | 306 | 0 | 6 | 0 | 0 | 159 | 7 |
| dark | 0 | 0 | 0 | 0 | 64 | 0 | 0 | 0 | 4 | 0 |
| sun_glare | 66 | 1 | 3 | 6 | 0 | 1,446 | 0 | 21 | 523 | 28 |
| tunnel | 0 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | 4 | 1 |
| tunnel_exposure | 1 | 0 | 0 | 0 | 0 | 21 | 0 | 118 | 31 | 4 |
| windshield_contamination | 0 | 0 | 33 | 159 | 4 | 523 | 4 | 31 | 13,570 | 205 |
| construction_zone | 52 | 0 | 1 | 7 | 0 | 28 | 1 | 4 | 205 | 1,398 |

## flag 쌍별 동시 양성 수 (val)

대각선은 해당 flag의 전체 양성 수입니다.

| flag | rain | snow | fog | slushy_or_snowy_road | dark | sun_glare | tunnel | tunnel_exposure | windshield_contamination | construction_zone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain | 341 | 0 | 3 | 0 | 0 | 7 | 0 | 0 | 0 | 6 |
| snow | 0 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| fog | 3 | 0 | 14 | 0 | 0 | 0 | 0 | 0 | 7 | 0 |
| slushy_or_snowy_road | 0 | 1 | 0 | 42 | 0 | 2 | 0 | 0 | 18 | 1 |
| dark | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| sun_glare | 7 | 0 | 0 | 2 | 0 | 217 | 0 | 0 | 84 | 7 |
| tunnel | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| tunnel_exposure | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 22 | 10 | 0 |
| windshield_contamination | 0 | 0 | 7 | 18 | 0 | 84 | 0 | 10 | 2,053 | 33 |
| construction_zone | 6 | 0 | 0 | 1 | 0 | 7 | 0 | 0 | 33 | 220 |

## flag별 양성 중 night 비율

Context 라벨의 `time_of_day == night` 기준입니다.

| flag | train night / 양성 | train 비율 | val night / 양성 | val 비율 |
| --- | ---: | ---: | ---: | ---: |
| rain | 1,031 / 2,579 | 39.98% | 116 / 341 | 34.02% |
| snow | 3 / 42 | 7.14% | 1 / 2 | 50.00% |
| fog | 0 / 90 | 0.00% | 0 / 14 | 0.00% |
| slushy_or_snowy_road | 81 / 306 | 26.47% | 16 / 42 | 38.10% |
| dark | 64 / 64 | 100.00% | 7 / 7 | 100.00% |
| sun_glare | 0 / 1,446 | 0.00% | 0 / 217 | 0.00% |
| tunnel | 0 / 30 | 0.00% | 0 / 6 | 0.00% |
| tunnel_exposure | 22 / 118 | 18.64% | 2 / 22 | 9.09% |
| windshield_contamination | 8,023 / 13,570 | 59.12% | 1,165 / 2,053 | 56.75% |
| construction_zone | 389 / 1,398 | 27.83% | 58 / 220 | 26.36% |
| (전체 이미지) | 27,629 / 69,863 | 39.55% | 3,899 / 10,000 | 38.99% |
