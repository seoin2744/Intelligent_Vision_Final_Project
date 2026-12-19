# 정성 예시 후보 (test)

src/experiments/qualitative.py가 생성합니다. 직접 고치지 마세요.

- 대상: test 10,000장. test_rare는 쓰지 않음.
- 선정: 순위 점수(소수 4자리로 반올림)가 높은 순, 동점이면 이미지 이름순으로 앞 3장. case 4만 가로등을 눈으로 확인함.
- KD는 hard_kd와 soft_kd가 모두 해당할 때만 셈. 정답은 해당 flag의 답이 GT와 같다는 뜻.
- 답은 모델이 생성한 true/false, 점수는 p(true)/(p(true)+p(false)).
- 점수가 높은 예시이므로 그 case의 평균적인 모습은 아님.
- 장면 설명은 이미지를 보고 쓴 관찰이며 선정에는 쓰지 않음.

## 전체 건수

| case | 조건 | 맞는 이미지 | 순위 점수 |
| --- | ---: | ---: | ---: |
| 1 | GT tunnel_exposure, KD와 teacher는 tunnel로만 답함, gt_sft 정답 | 17장 | 두 KD의 tunnel 점수 평균 |
| 2 | KD의 sun_glare 오탐 (GT illumination = sun_glare, light_exposure = false) | 513장 | 두 KD의 sun_glare 점수 평균 |
| 3a | windshield_contamination, 낮: GT 양성, 두 KD 미탐, gt_sft 정답 | 182장 | gt_sft의 windshield_contamination 점수 |
| 3b | windshield_contamination, 밤: GT 양성, 두 KD 미탐, gt_sft 정답 | 590장 | gt_sft의 windshield_contamination 점수 |
| 4 | 가로등이 있는 밤: zeroshot은 dark = true, 두 KD는 false (정답) | 359장 | zeroshot의 dark 점수 |
| 5 | GT dark: 두 KD 미탐, gt_sft 정답 | 5장 | gt_sft의 dark 점수 |
| 6a | fog: zeroshot 오답, 두 KD 정답 | 124장 | zeroshot이 자기 오답에 준 점수 |
| 6b | construction_zone: zeroshot 오답, 두 KD 정답 | 379장 | zeroshot이 자기 오답에 준 점수 |
| 7 | GT 오류 의심: 다섯 조건이 모두 GT와 다르고 점수가 모두 > 0.9 또는 < 0.1 | 244장 (245건) | 다섯 조건이 자기 답에 준 점수의 최솟값 |

## Case 1. GT tunnel_exposure, KD와 teacher는 tunnel로만 답함, gt_sft 정답

조건에 맞는 이미지: 17장. 순위 점수: 두 KD의 tunnel 점수 평균.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [1-1](case1_1_b8da2353-61f13dfb.png) | b8da2353-61f13dfb.jpg | 1 | 0.9948 | 양쪽 벽 위에 조명이 줄지어 켜진 터널 안. GT tunnel_exposure = true, zeroshot true 0.500, hard_kd false 0.005, soft_kd false 0.011, gt_sft true 0.996, teacher false 0.026 |
| [1-2](case1_2_c1715aef-9c4e4c40.png) | c1715aef-9c4e4c40.jpg | 2 | 0.9925 | 조명이 줄지어 켜진 굽은 터널 안. GT tunnel_exposure = true, zeroshot true 0.531, hard_kd false 0.011, soft_kd false 0.020, gt_sft true 0.997, teacher false 0.018 |
| [1-3](case1_3_bc886d37-5b22c313.png) | bc886d37-5b22c313.jpg | 3 | 0.9862 | 천장에 조명과 붉은 후미등이 반사된, 정체 중인 터널 안. GT tunnel_exposure = true, zeroshot true 0.562, hard_kd false 0.037, soft_kd false 0.037, gt_sft true 0.995, teacher false 0.026 |

## Case 2. KD의 sun_glare 오탐 (GT illumination = sun_glare, light_exposure = false)

조건에 맞는 이미지: 513장. 순위 점수: 두 KD의 sun_glare 점수 평균.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [2-1](case2_1_bee09035-01100c39.png) | bee09035-01100c39.jpg | 1 | 0.9997 | 강한 햇빛 줄기가 화면을 가로지름. 육안으로는 빛 노출이 있어 보여 GT light_exposure = false가 의심됨. GT sun_glare = false, zeroshot true 0.988, hard_kd true >0.999, soft_kd true >0.999, gt_sft false 0.294, teacher true >0.999 |
| [2-2](case2_2_bfaca2bb-22fbe726.png) | bfaca2bb-22fbe726.jpg | 2 | 0.9992 | 건물 사이의 하얗게 날아간 하늘과 햇빛 줄기. GT sun_glare = false, zeroshot true 0.905, hard_kd true >0.999, soft_kd true 0.998, gt_sft false 0.321, teacher true >0.999 |
| [2-3](case2_3_beb712cc-ee31a67b.png) | beb712cc-ee31a67b.jpg | 3 | 0.9991 | 나무 위쪽의 햇빛과 앞유리에 번진 빛. GT sun_glare = false, zeroshot true 0.984, hard_kd true >0.999, soft_kd true 0.998, gt_sft false 0.438, teacher true >0.999 |

## Case 3a. windshield_contamination, 낮: GT 양성, 두 KD 미탐, gt_sft 정답

조건에 맞는 이미지: 182장. 순위 점수: gt_sft의 windshield_contamination 점수.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [3a-1](case3a_1_bebc2a98-728ce6e0.png) | bebc2a98-728ce6e0.jpg | 1 | 0.9841 | 고가 철로 아래 젖은 도로, 앞유리 위쪽의 얼룩이 흐릿함. GT windshield_contamination = true, zeroshot true 0.881, hard_kd false 0.469, soft_kd false 0.438, gt_sft true 0.984, teacher false 0.469 |
| [3a-2](case3a_2_c4c5ba90-bb1f87c2.png) | c4c5ba90-bb1f87c2.jpg | 2 | 0.9820 | 앞유리 전체에 흐린 점이 퍼져 있음. 물방울인지 먼지인지 구분이 어려움. GT windshield_contamination = true, zeroshot true 0.958, hard_kd false 0.438, soft_kd false 0.469, gt_sft true 0.982, teacher false 0.107 |
| [3a-3](case3a_3_b5fc1373-94aaab40.png) | b5fc1373-94aaab40.jpg | 3 | 0.9770 | 어두운 지하차도 출구, 앞유리에 작은 점이 많음. 물방울일 수 있음. GT windshield_contamination = true, zeroshot true 0.958, hard_kd false 0.378, soft_kd false 0.469, gt_sft true 0.977, teacher true 0.915 |

## Case 3b. windshield_contamination, 밤: GT 양성, 두 KD 미탐, gt_sft 정답

조건에 맞는 이미지: 590장. 순위 점수: gt_sft의 windshield_contamination 점수.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [3b-1](case3b_1_b78dd814-b57822af.png) | b78dd814-b57822af.jpg | 1 | 0.9954 | 눈이 쌓인 밤길, 앞유리 위쪽 전체에 얼룩이 퍼져 있음. GT windshield_contamination = true, zeroshot true 0.755, hard_kd false 0.469, soft_kd false 0.378, gt_sft true 0.995, teacher false 0.202 |
| [3b-2](case3b_2_c82e10a6-a19ceb0b.png) | c82e10a6-a19ceb0b.jpg | 2 | 0.9954 | 젖은 밤길, 앞유리에 작은 점이 흩어져 있음. 물방울일 수 있음. GT windshield_contamination = true, zeroshot true 0.924, hard_kd false 0.020, soft_kd false 0.119, gt_sft true 0.995, teacher false 0.085 |
| [3b-3](case3b_3_c06defbe-d63aaecb.png) | c06defbe-d63aaecb.jpg | 3 | 0.9948 | 젖은 밤길, 신호등 빛이 앞유리의 방울에 둥글게 번짐. 물방울일 수 있음. GT windshield_contamination = true, zeroshot true 0.932, hard_kd false 0.011, soft_kd false 0.095, gt_sft true 0.995, teacher true 0.562 |

## Case 4. 가로등이 있는 밤: zeroshot은 dark = true, 두 KD는 false (정답)

조건에 맞는 이미지: 359장. 순위 점수: zeroshot의 dark 점수.

가로등은 GT에 라벨이 없어 조건에 맞는 전체 장수에는 반영되지 않았습니다. 순위 1~29위를 눈으로 보고 켜진 가로등이 뚜렷한 첫 3장을 골랐습니다.
9, 10, 16위는 멀리 작은 불빛이 있으나 가로등인지 불확실해 건너뛰었습니다. 가로등 조건을 빼면 1~3위는 b56f50cd-07390326.jpg, bf1a30f8-9e0a449f.jpg, b57bfcbd-60692014.jpg입니다.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [4-1](case4_1_bf80a27d-2933a89a.png) | bf80a27d-2933a89a.jpg | 17 | 0.6792 | 머리 위 가로등 하나와 먼 불빛이 보이는 밤길. GT dark = false, zeroshot true 0.679, hard_kd false 0.002, soft_kd false 0.014, gt_sft false 0.182, teacher false 0.002 |
| [4-2](case4_2_b4d18d1a-e9faf80a.png) | b4d18d1a-e9faf80a.jpg | 27 | 0.6514 | 좌우에 가로등이 켜진 밤 교차로. GT dark = false, zeroshot true 0.651, hard_kd false <0.001, soft_kd false 0.009, gt_sft false 0.269, teacher false 0.003 |
| [4-3](case4_3_ba65317f-d4aba330.png) | ba65317f-d4aba330.jpg | 29 | 0.6514 | 앞차 후미등과 멀리 줄지어 선 가로등. GT dark = false, zeroshot true 0.651, hard_kd false <0.001, soft_kd false 0.010, gt_sft false 0.119, teacher false <0.001 |

## Case 5. GT dark: 두 KD 미탐, gt_sft 정답

조건에 맞는 이미지: 5장. 순위 점수: gt_sft의 dark 점수.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [5-1](case5_1_ca3bbb0a-255bb069.png) | ca3bbb0a-255bb069.jpg | 1 | 0.8176 | 전조등만 도로를 비추는 숲길. 먼 곳에 작은 불빛 두 개가 있음. GT dark = true, zeroshot true 0.706, hard_kd false 0.085, soft_kd false 0.148, gt_sft true 0.818, teacher true 0.622 |
| [5-2](case5_2_c605bc6e-a4a48e5c.png) | c605bc6e-a4a48e5c.jpg | 2 | 0.7058 | 눈 쌓인 어두운 길. 먼 불빛이 여러 개 보여 프롬프트의 dark 정의와는 맞지 않을 수 있음. GT dark = true, zeroshot true 0.651, hard_kd false 0.033, soft_kd false 0.107, gt_sft true 0.706, teacher false 0.008 |
| [5-3](case5_3_b4c86653-a5abaf4e.png) | b4c86653-a5abaf4e.jpg | 3 | 0.6792 | 어두운 커브길, 오른쪽에 앞차 후미등이 보임. GT dark = true, zeroshot true 0.651, hard_kd false 0.202, soft_kd false 0.245, gt_sft true 0.679, teacher false 0.202 |

## Case 6a. fog: zeroshot 오답, 두 KD 정답

조건에 맞는 이미지: 124장. 순위 점수: zeroshot이 자기 오답에 준 점수.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [6a-1](case6a_1_b26cfcdc-7b00747d.png) | b26cfcdc-7b00747d.jpg | 1 | 0.7773 | 흐리고 젖은 거리를 와이퍼가 가림. 안개는 보이지 않음. GT fog = false, zeroshot true 0.777, hard_kd false 0.245, soft_kd false 0.349, gt_sft false 0.148, teacher false 0.165 |
| [6a-2](case6a_2_b1d0a191-5490450b.png) | b1d0a191-5490450b.jpg | 2 | 0.7549 | 눈 더미가 있는 교차로, 하늘이 하얗게 날아감. 안개는 보이지 않음. GT fog = false, zeroshot true 0.755, hard_kd false 0.182, soft_kd false 0.223, gt_sft false 0.119, teacher false 0.202 |
| [6a-3](case6a_3_c1b16eee-24ccb54b.png) | c1b16eee-24ccb54b.jpg | 3 | 0.7058 | 앞유리의 빗물 때문에 앞이 흐릿함. GT fog = false, zeroshot true 0.706, hard_kd false 0.119, soft_kd false 0.148, gt_sft false 0.202, teacher false 0.321 |

## Case 6b. construction_zone: zeroshot 오답, 두 KD 정답

조건에 맞는 이미지: 379장. 순위 점수: zeroshot이 자기 오답에 준 점수.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [6b-1](case6b_1_ca55fb23-6aec0f71.png) | ca55fb23-6aec0f71.jpg | 1 | 0.9669 | 길가에 짓고 있는 건물과 크레인이 있음. 도로 위 공사 표지는 보이지 않음. GT construction_zone = false, zeroshot true 0.967, hard_kd false 0.349, soft_kd false 0.349, gt_sft false 0.119, teacher false 0.321 |
| [6b-2](case6b_2_c4f723f1-5ba8f7ee.png) | c4f723f1-5ba8f7ee.jpg | 2 | 0.9526 | 매우 어두운 밤, 가림막 같은 담장만 보임. GT construction_zone = false, zeroshot true 0.953, hard_kd false 0.438, soft_kd false 0.407, gt_sft false 0.269, teacher false 0.033 |
| [6b-3](case6b_3_b48fc70b-34dc3139.png) | b48fc70b-34dc3139.jpg | 3 | 0.9466 | 철망 울타리와 멀리 짓고 있는 건물이 있음. 도로 위 공사 표지는 보이지 않음. GT construction_zone = false, zeroshot true 0.947, hard_kd false 0.321, soft_kd false 0.349, gt_sft false 0.060, teacher true 0.731 |

## Case 7. GT 오류 의심: 다섯 조건이 모두 GT와 다르고 점수가 모두 > 0.9 또는 < 0.1

조건에 맞는 이미지: 244장. 순위 점수: 다섯 조건이 자기 답에 준 점수의 최솟값.

flag별 건수: windshield_contamination (GT true) 190, construction_zone (GT false) 31, slushy_or_snowy_road (GT false) 9, sun_glare (GT true) 7, rain (GT false) 4, rain (GT true) 2, fog (GT false) 1, construction_zone (GT true) 1.

| 패널 | 이미지 | 순위 | 순위 점수 | 내용 |
|---|---|---:|---:|---|
| [7-1](case7_1_c556b94f-70bb8f52.png) | c556b94f-70bb8f52.jpg | 1 | 0.9924 | 공사용 드럼, 방호벽, 화살표 표시등이 뚜렷함. GT 누락으로 보임. GT construction_zone = false, zeroshot true 0.997, hard_kd true >0.999, soft_kd true 0.999, gt_sft true 0.992, teacher true 0.997 |
| [7-2](case7_2_c7eab2ff-29602d7b.png) | c7eab2ff-29602d7b.jpg | 2 | 0.9924 | 공사용 드럼이 줄지어 있고 주황색 표지판이 있음. GT 누락으로 보임. GT construction_zone = false, zeroshot true >0.999, hard_kd true >0.999, soft_kd true 0.998, gt_sft true 0.992, teacher true 0.998 |
| [7-3](case7_3_bb321d10-119ded2e.png) | bb321d10-119ded2e.jpg | 3 | 0.9914 | 맑은 낮, 앞유리 오염이 거의 보이지 않음. GT 오류로 보임. GT windshield_contamination = true, zeroshot false 0.005, hard_kd false <0.001, soft_kd false 0.002, gt_sft false 0.009, teacher false <0.001 |
