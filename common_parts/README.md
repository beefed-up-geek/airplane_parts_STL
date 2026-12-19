# 공용 부품: 볼트와 드릴

복엽기(2개)와 로드스터(3개)가 같은 볼트를 쓰고, 같은 드릴로 조입니다. 영상: [`demo/drill_tighten.mp4`](demo/drill_tighten.mp4)

<img src="demo/drill_tighten.gif" width="440">

## 볼트 하나를 조이는 순서

1. **볼트를 구멍에 넣습니다.** 볼트 끝이 구멍 축에서 2 mm 안, 기울기가 구멍별 허용 각도(2–3.5°) 안이면 구멍이 볼트를 잡습니다. 그보다 비스듬하거나 어긋나면 볼트는 구멍 위에 걸려 들어가지 않습니다.
2. **드릴 비트를 볼트 머리의 십자 홈에 댑니다.** 비트는 홈에만 걸리고 다른 곳은 통과합니다.
3. **누른 채 트리거를 당깁니다.** 트리거가 60 % 눌리면 척이 약 2.4 rev/s로 돕니다(실물 영상에서 잰 값). 나사가 물릴 때까지는 약 40 N, 그 뒤로는 약 10 N으로 누르면 됩니다.
4. **클러치가 미끄러지면 끝입니다.** 볼트가 다 들어가면 0.133 N·m에서 클러치가 돌아 더 조이지 않습니다(실물 드릴의 비트 홀더 링에 실을 감아 잰 8 N에서 구함). 조임력은 28–46 N입니다. 볼트 하나를 조이는 데 0.8–2.2초 걸리고, 실물에서는 그 뒤 0.5–0.8초 더 쥐고 있다가 뗍니다.
5. **드릴을 뗍니다.** 볼트는 마찰로 잠겨 흔들어도 풀리지 않습니다.

## 코드에서

```python
from drill_lib import DrillController          # common_parts/MuJoCo_asset
from roadster_lib import Sockets               # 또는 airplane_lib

sockets, drill = Sockets(m, d), DrillController(m, prefix="drill/")
while running:
    sockets.update(d)      # 볼트 잡기, 나사 물림, 마찰 잠금
    drill.apply(d)         # 트리거 스위치, 모터, 클러치
    mujoco.mj_step(m, d)
```

- 볼트: 피치 4.5 mm 오른나사, 바깥지름 12.26 mm, 플랜지 아래 길이 29.3 mm, 5 g.
- 드릴: 트리거(경첩 관절 `drill_trigger`), 스핀들(`drill_spindle`), 손잡이 스펀지 18셀. 그리퍼로 스펀지를 쥐면 트리거가 함께 눌립니다.
