# 데이터 분할 보고서

- seed 42, 설정: `configs/splits.yaml`, 목록: `data/splits/*.txt`
- `test_rare` = rare_holdout 315장 + val의 희귀 flag 양성 92장. 이 val 이미지는 `test`에도 들어 있습니다.
- 학습 목록은 `train_pool_ordered.txt` 하나이며 앞에서부터 N장을 잘라 씁니다.

## 장수와 flag별 양성 수

|  | test | test_rare | rare_holdout | dev | pool 앞 3,000 | pool 앞 5,000 | pool 앞 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **장수** | **10,000** | **407** | **315** | **200** | **3,000** | **5,000** | **10,000** |
| rain | 341 | 16 | 13 | 15 | 151 | 251 | 501 |
| snow | 2 | 23 | 21 | 5 | 16 | 16 | 16 |
| fog | 14 | 59 | 45 | 5 | 40 | 40 | 40 |
| slushy_or_snowy_road | 42 | 195 | 153 | 5 | 148 | 148 | 148 |
| dark | 7 | 39 | 32 | 5 | 27 | 27 | 27 |
| sun_glare | 217 | 20 | 18 | 12 | 151 | 251 | 501 |
| tunnel | 6 | 21 | 15 | 5 | 10 | 10 | 10 |
| tunnel_exposure | 22 | 81 | 59 | 6 | 53 | 53 | 53 |
| windshield_contamination | 2,053 | 153 | 118 | 33 | 636 | 1,012 | 2,003 |
| construction_zone | 220 | 9 | 8 | 13 | 151 | 251 | 501 |
| flag 없음 | 7,251 | 0 | 0 | 109 | 1,833 | 3,218 | 6,630 |

## 대분류별 양성 수

|  | test | test_rare | rare_holdout | dev | pool 앞 3,000 | pool 앞 5,000 | pool 앞 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| environmental_shift | 408 | 326 | 256 | 37 | 378 | 478 | 728 |
| exposure_anomaly | 239 | 90 | 66 | 18 | 194 | 294 | 544 |
| windshield_contamination | 2,053 | 153 | 118 | 33 | 636 | 1,012 | 2,003 |
| construction_zone | 220 | 9 | 8 | 13 | 151 | 251 | 501 |

## 학습 목록 앞 3,000장의 최소 양성 수

필요 = min(남은 양성 수, 150). 남은 양성 = train 전체 - rare_holdout - dev.

| flag | train 전체 | rare_holdout | dev | 남은 양성 | 필요 | 실제 | 결과 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rain | 2,579 | 13 | 15 | 2,551 | 150 | 151 | 통과 |
| snow | 42 | 21 | 5 | 16 | 16 | 16 | 통과 |
| fog | 90 | 45 | 5 | 40 | 40 | 40 | 통과 |
| slushy_or_snowy_road | 306 | 153 | 5 | 148 | 148 | 148 | 통과 |
| dark | 64 | 32 | 5 | 27 | 27 | 27 | 통과 |
| sun_glare | 1,446 | 18 | 12 | 1,416 | 150 | 151 | 통과 |
| tunnel | 30 | 15 | 5 | 10 | 10 | 10 | 통과 |
| tunnel_exposure | 118 | 59 | 6 | 53 | 53 | 53 | 통과 |
| windshield_contamination | 13,570 | 118 | 33 | 13,419 | 150 | 636 | 통과 |
| construction_zone | 1,398 | 8 | 13 | 1,377 | 150 | 151 | 통과 |

## 겹침 검사 (겹치는 이미지 수)

| 분할 쌍 | 겹침 |
| --- | ---: |
| train_pool_ordered / dev | 0 |
| train_pool_ordered / rare_holdout | 0 |
| dev / rare_holdout | 0 |
| train_pool_ordered / val 전체 | 0 |
| dev / val 전체 | 0 |
| rare_holdout / val 전체 | 0 |
| test_rare / train_pool_ordered | 0 |
| test_rare / dev | 0 |

## 이미지 파일

| 분할 | 누락 |
| --- | ---: |
| test | 0 |
| test_rare | 0 |
| rare_holdout | 0 |
| dev | 0 |
| train_pool_ordered | 0 |

- `data/images/` 복사: 10,515 / 10,515장, 615 MB, 목록에 없는 파일 0개
- val 이미지는 복사하지 않고 원래 위치에서 읽습니다.

## 루트 디스크 (복사 후)

```
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p2  1.8T  1.7T   86G  96% /
```
