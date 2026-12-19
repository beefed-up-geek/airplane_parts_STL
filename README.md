# 볼트 조립 시뮬레이션 에셋: 복엽기 · 로드스터 · 드릴

부품을 겹쳐 놓고 **볼트 3개를 드릴로 조이면 완성되는** 조립 과제 두 가지를 로봇 시뮬레이션용으로 정리했습니다.
부품은 처음부터 서로 떨어져 있고, 볼트와 드릴은 두 과제가 함께 씁니다.

```
airplane/        복엽기: 몸통 · 아랫날개(+바퀴 베이스) · 윗날개
roadster/        로드스터: 차대(+구르는 바퀴 4개) · 차체 · 좌석 · 트렁크 덮개
common_parts/    공용: 볼트, 드릴
   └ 각 폴더마다
       STL/            부품 외형 (mm, 닫힌 매니폴드)
       MuJoCo_asset/   MJCF + 런타임 + 검증 스크립트
       README.md       조립 단계와 영상
```

## 바로 실행

MuJoCo 3.3 이상(검증 4.1.0), Python 3.10 이상, `numpy`, `scipy`.

```bash
cd common_parts/MuJoCo_asset
python view.py ../../airplane/MuJoCo_asset/scene.xml              # 흩어진 부품 + 볼트 + 드릴
python view.py ../../roadster/MuJoCo_asset/scene.xml --assembled  # 조립된 상태로 시작
```

뷰어에서 드릴의 노란 트리거를 더블클릭한 뒤 Ctrl + 오른쪽 드래그로 누르면 척이 돕니다.

## 어떻게 동작하나

| 요소 | 모델 | 쓰는 법 |
|---|---|---|
| **볼트 구멍** | 똑바로 넣은 볼트만 잡습니다(기울기 2–3.5°, 어긋남 2 mm 이내. 벗어나면 구멍 위에 걸림). 잡은 볼트는 나사 관계(1바퀴 = 4.5 mm)로 묶습니다. 조일수록 마찰이 커지고, 다 조이면 잠깁니다. 풀어서 빼면 다시 자유 부품이 됩니다. | 매 스텝 `Sockets.update(d)` |
| **드릴** | 트리거를 60 % 누르면 1 rev/s로 돌고, 0.08 N·m에서 클러치가 미끄러집니다. 비트는 볼트 머리의 십자 홈에만 걸립니다. 손잡이 스펀지는 눌리는 셀 18개입니다. | 매 스텝 `DrillController.apply(d)` |
| **부품끼리** | 조립 자세에서 마주 보는 면에만 접촉 타일을 깔았습니다. 얹으면 제자리로 안내되고, 볼트 없이는 그냥 떨어집니다. | 추가 코드 없음 |
| **손·지그** | 부품과 볼트마다 mocap 손이 있습니다(`hold_<이름>` weld, 기본 꺼짐). | `Hand(m, 이름).grab(d)` |

`Sockets`와 `Hand`는 `airplane_lib.py` / `roadster_lib.py`에, `DrillController`는 `common_parts/MuJoCo_asset/drill_lib.py`에 있습니다.

## 조립 순서

| | 순서 | 볼트 |
|---|---|---|
| **복엽기** | 몸통에 아랫날개를 아래에서, 윗날개를 위에서 맞춤 | 아래 가운데 1개, 위 2개 |
| **로드스터** | 차대 → 차체 → 트렁크 덮개 → 좌석 | 뒤 기둥(트렁크 덮개), 가운데 기둥(좌석), 앞 기둥 |

## 폴더별 내용

단계별 조립 설명과 영상은 각 폴더의 README에 있습니다: [복엽기](airplane/README.md) · [로드스터](roadster/README.md) · [볼트와 드릴](common_parts/README.md)

### `airplane/`
- `STL/`: `body`, `upper_wing`, `lower_wing`, `landing_gear_base`, `wheel_left`, `wheel_right`, `propeller`
- `MuJoCo_asset/`: `airplane.xml`(부품 3개 + 볼트 3개, 프로펠러와 바퀴는 회전), `scene.xml`(바닥 + 드릴 포함), `airplane_lib.py`, `mass_properties.json`(실측 질량·무게중심)
- 좌표계: +X 기수, +Y 왼쪽, +Z 위

### `roadster/`
- `STL/`: `chassis`, `body`, `seat`, `trunk_lid`, `wheel`(4개 공통) — 모두 조립된 자세 그대로. `assembly.json`에 기둥·나사·차축 치수
- `MuJoCo_asset/`: `roadster.xml`(부품 4개 + 볼트 3개, 바퀴 관절 `wheel_fl/fr/rl/rr_axle`), `scene.xml`, `roadster_lib.py`
- 좌표계: +X 앞, +Y 왼쪽, +Z 위, 원점은 가운데 기둥 아래 바닥
- 질량은 실측값입니다: 트렁크 덮개 13 g, 좌석 54 g, 차체 140 g, 바퀴 달린 차대 250 g. 무게중심과 관성은 부품마다 균일 밀도로 메쉬 부피에서 계산했습니다.
  - 바퀴 하나는 22 g(실측)이므로 차대만은 250 − 4 × 22 = 162 g입니다.
- 앞유리는 넣지 않았습니다.

### `common_parts/`
- `STL/`: `bolt`(피치 4.5 mm 오른나사, 바깥지름 12.26 mm, 머리에 십자 홈), `drill`
- `MuJoCo_asset/`: `drill.xml`, `drill_lib.py`, `view.py`, 볼트·드릴 메쉬

## 검증

각 `MuJoCo_asset/tests/`에서 실행합니다. `--video`를 붙이면 `tests/videos/`에 영상이 남습니다. 결과는 `tests/results/*.json`.

| 시험 | 내용 | 결과 |
|---|---|---|
| `airplane/…/test_airplane.py` | 흩어진 부품 → 드릴 조립 → 뒤집기·흔들기(2.2 g) → 프로펠러 → 낙하 | 12/12 통과. 조임력 24–38 N, 볼트 풀림 ≤ 0.17°, 부품 이동 ≤ 0.35 mm |
| `roadster/…/test_roadster.py` | 바닥의 부품 → 드릴 조립 → 뒤집기·흔들기(2.2 g) → 낙하 → 밀어서 굴리기 | 12/12 통과. 조임력 35–38 N, 볼트 풀림 0°, 부품 이동 ≤ 0.56 mm, 1.58 m 주행에 바퀴 미끄럼 0.4 % |
| `roadster/…/test_mass_and_rolling.py` | STL을 직접 적분한 균일 밀도 솔리드와 모델의 질량·무게중심·관성 대조, 5° 경사와 평지에서 구름 | 5/5 통과. 무게중심 차이 0.000 mm, 관성 차이 ≤ 4e-6, 경사 가속도 0.662 m/s²(이론 0.665), 이동 거리 = 반지름 × 바퀴 회전각(오차 0.5 %) |
| `common_parts/…/test_bolt_insertion.py` | 구멍 6곳에 볼트를 기울이거나 어긋나게 밀어 넣기 | 48/48 통과. 허용 범위 안은 들어가고, 밖(기울기 +2.5°, 10°, 20°, 어긋남 5 mm)은 구멍 위에 걸려 통과하지 않음 |
| `common_parts/…/test_fast_grasp.py` | 평행 그리퍼로 드릴 스펀지를 빠르게 집고 흔들기 | 14/14 통과. 3 m/s 충돌, 100 N, dt 2 ms에서도 발산 없음 |

## 볼트를 넣을 수 있는 범위

볼트 STL과 구멍 주변 부품 STL의 충돌 계산으로 구했습니다(`tests/results/bolt_fit_analysis.json`). 볼트를 기울인 채 나사산에 반 바퀴 물릴 수 있는 최대 각도를 허용 기울기로 썼습니다.

| 구멍 | 끝이 암나사에 닿는 최대 기울기 | 반 바퀴 물리는 최대 기울기(= 허용값) | 똑바른 볼트의 옆 틈 |
|---|---|---|---|
| 복엽기 위 앞 `socket_upper_wing` | 3.5° | 2.5° | 0.3 mm |
| 복엽기 위 두 번째 `socket_top_rear` | 5° | 2.0° | – |
| 복엽기 아래 `socket_lower_wing` | 5° | 3.5° | 0.8 mm |
| 로드스터 뒤 `socket_rear` | 4° | 2.5° | 0.3 mm |
| 로드스터 가운데 `socket_middle` | 3.5° | 3.5° | 0.4 mm |
| 로드스터 앞 `socket_front` | 5° | 3.5° | 0.4 mm |

- 옆으로 어긋난 정도는 2 mm까지 허용합니다. 볼트 끝이 반지름 4.0 mm로 좁아져 있어(구멍 반지름 6.45 mm) 그만큼은 끝이 구멍에 걸려 미끄러져 들어간다고 본 값입니다.
- 허용 범위 안에서 잡힌 볼트는 축에 맞춰 바로 세워집니다. 범위 밖의 볼트는 구멍을 덮은 충돌 형상에 막힙니다.
- 값은 `*_threads.json`의 `sockets[*].max_tilt_deg`, `max_tip_offset_m`에서 바꿀 수 있습니다.

## 한계

- 나사는 해석 모델입니다(시뮬레이션 중에는 나사산 형상끼리 접촉하지 않음). 비스듬히 물려 끼는 현상(cross-threading)은 없고, 허용 범위 밖이면 아예 들어가지 않는 것으로 처리합니다. 마찰은 드릴 클러치에서 조임력이 20–40 N이 되도록 맞췄습니다.
- 부품끼리의 접촉은 조립 자세 근처에서만 작동합니다. 멀리 어긋나게 겹치면 서로 통과합니다.
- 볼트를 구멍에 넣는 동작은 mocap 손으로 검증했습니다. 로봇 그리퍼로 부품·볼트를 다루는 것과 볼트를 풀어 분해하는 것은 검증하지 않았습니다.
- 스펀지 강성은 실측값이 아닙니다. 로드스터 차대와 바퀴의 메쉬는 실물보다 속이 차 있어(밀도 0.93, 0.37 g/cm³로 나옴) 무게중심·관성이 실물과 조금 다를 수 있습니다.
- 시간 간격 1 ms 기준입니다. 장면을 불러올 때 나오는 `impratio` 경고는 정상입니다(드릴 50, 부품 10).

## 라이선스

메쉬와 에셋은 저장소 소유자의 것입니다. `common_parts/MuJoCo_asset/tests/assets/`의 시험용 그리퍼 메쉬는 외부 출처이며 같은 폴더의 `LICENSE`(MIT)를 따릅니다.
