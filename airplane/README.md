# 복엽기 조립

몸통에 아랫날개와 윗날개를 볼트 3개로 고정합니다. 전체 영상: [`assembly/assembly.mp4`](assembly/assembly.mp4) (48초)

<img src="assembly/assembly.gif" width="440">

## 순서

<table>
<tr>
<td width="50%" valign="top"><img src="assembly/step_01.jpg" width="100%"><br><b>1. 부품 준비</b><br>몸통, 아랫날개(바퀴 베이스가 붙어 있음), 윗날개, 볼트 3개가 따로 놓여 있습니다.</td>
<td width="50%" valign="top"><img src="assembly/step_02.jpg" width="100%"><br><b>2. 아랫날개 맞추기</b><br>몸통을 잡고 아랫날개를 몸통 아래에 맞춥니다. 바퀴 베이스의 기둥이 몸통 안으로 올라옵니다.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_03.jpg" width="100%"><br><b>3. 볼트 ①: 아래 가운데 구멍</b><br>아래에서 위로 볼트를 넣습니다(<code>socket_lower_wing</code>).</td>
<td width="50%" valign="top"><img src="assembly/step_04.jpg" width="100%"><br><b>4. 드릴로 조이기</b><br>드릴을 아래에서 대고 조입니다. 아랫날개가 몸통에 고정됩니다.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_05.jpg" width="100%"><br><b>5. 윗날개 얹기</b><br>윗날개를 몸통 위에 내려놓습니다.</td>
<td width="50%" valign="top"><img src="assembly/step_06.jpg" width="100%"><br><b>6. 볼트 ②: 위 앞 구멍</b><br>윗날개 구멍을 아래 바퀴 베이스 기둥과 일직선으로 맞춰 잡은 채 위에서 볼트를 넣습니다(<code>socket_upper_wing</code>). 구멍과 볼트 사이 틈이 0.45 mm뿐이라 맞추지 않으면 볼트가 걸립니다.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_07.jpg" width="100%"><br><b>7. 드릴로 조이기</b><br>볼트가 윗날개와 몸통을 지나 바퀴 베이스 기둥의 나사에 물립니다. 세 부품이 한 번에 묶입니다.</td>
<td width="50%" valign="top"><img src="assembly/step_08.jpg" width="100%"><br><b>8. 볼트 ③: 위 두 번째 구멍</b><br>위에서 볼트를 넣습니다(<code>socket_top_rear</code>).</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_09.jpg" width="100%"><br><b>9. 드릴로 조이기</b><br>볼트가 몸통의 나사에 물립니다.</td>
<td width="50%" valign="top"><img src="assembly/step_10.jpg" width="100%"><br><b>10. 완성</b><br>손을 모두 떼도 볼트 3개만으로 붙어 있습니다.</td>
</tr>
</table>

## 한 단계가 뜻하는 것

| 동작 | 시뮬레이션에서 일어나는 일 |
|---|---|
| **부품 얹기** | 조립 자세 근처(수 mm)에 내려놓으면 접촉면이 제자리로 안내합니다. 볼트를 조이기 전에는 다시 들어 올릴 수 있습니다. |
| **볼트 넣기** | 볼트 끝이 구멍 축에서 2 mm 안, 기울기가 구멍별 허용 각도(2–3.5°) 안이면 구멍이 볼트를 잡습니다. 그보다 비스듬하거나 어긋나면 볼트는 구멍 위에 걸려 들어가지 않습니다. 잡힌 뒤에는 축 방향 이동과 회전만 합니다. |
| **드릴로 조이기** | 비트를 볼트 머리의 십자 홈에 대고 누른 채(약 10–40 N) 트리거를 당깁니다. 시계 방향으로 초당 약 2.4바퀴 돌며 1바퀴에 4.5 mm씩 들어갑니다(볼트 하나에 0.8–2.7초). 다 조이면 클러치가 딸깍이며 헛돕니다. |

검증 영상에서는 부품과 볼트를 mocap 손으로 옮겼고, 드릴은 자세만 잡아 준 채 실제 트리거·모터·클러치 모델로 조였습니다.

직접 돌려 보기: `python MuJoCo_asset/tests/test_airplane.py --video` (조립 뒤 뒤집기·흔들기·프로펠러·낙하까지 이어집니다)
