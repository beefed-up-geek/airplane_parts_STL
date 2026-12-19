# 로드스터 조립

차대 위에 차체, 트렁크 덮개, 좌석을 차례로 얹고 볼트 3개로 고정합니다. 전체 영상: [`assembly/assembly.mp4`](assembly/assembly.mp4) (51초)

<img src="assembly/assembly.gif" width="440">

## 순서

<table>
<tr>
<td width="50%" valign="top"><img src="assembly/step_01.jpg" width="100%"><br><b>1. 부품 준비</b><br>바퀴 달린 차대, 차체, 좌석, 트렁크 덮개, 볼트 3개가 따로 놓여 있습니다.</td>
<td width="50%" valign="top"><img src="assembly/step_02.jpg" width="100%"><br><b>2. 차체 얹기</b><br>차대가 구르지 않게 잡고, 차체를 기둥 3개에 끼워 내려놓습니다.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_03.jpg" width="100%"><br><b>3. 트렁크 덮개 얹기</b><br>트렁크 덮개를 뒤 기둥 위에 올립니다.</td>
<td width="50%" valign="top"><img src="assembly/step_04.jpg" width="100%"><br><b>4. 볼트 ①: 뒤 기둥</b><br>트렁크 덮개의 구멍으로 볼트를 넣습니다(<code>socket_rear</code>).</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_05.jpg" width="100%"><br><b>5. 드릴로 조이기</b><br>트렁크 덮개와 차체 뒤쪽이 차대에 고정됩니다.</td>
<td width="50%" valign="top"><img src="assembly/step_06.jpg" width="100%"><br><b>6. 좌석 얹기</b><br>좌석을 가운데 기둥 위에 올립니다. 운전대가 앞을 향합니다.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_07.jpg" width="100%"><br><b>7. 볼트 ②: 가운데 기둥</b><br>좌석 사이의 구멍으로 볼트를 넣습니다(<code>socket_middle</code>).</td>
<td width="50%" valign="top"><img src="assembly/step_08.jpg" width="100%"><br><b>8. 드릴로 조이기</b><br>좌석과 차체 가운데가 차대에 고정됩니다.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_09.jpg" width="100%"><br><b>9. 볼트 ③: 앞 기둥</b><br>운전대 앞의 기둥에 볼트를 넣습니다(<code>socket_front</code>).</td>
<td width="50%" valign="top"><img src="assembly/step_10.jpg" width="100%"><br><b>10. 드릴로 조이기</b><br>볼트가 기둥 윗면에 앉습니다.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assembly/step_11.jpg" width="100%"><br><b>11. 완성</b><br>손을 모두 떼도 볼트 3개만으로 붙어 있고, 네 바퀴로 굴러갑니다.</td>
<td></td>
</tr>
</table>

## 한 단계가 뜻하는 것

| 동작 | 시뮬레이션에서 일어나는 일 |
|---|---|
| **부품 얹기** | 조립 자세 근처(수 mm)에 내려놓으면 접촉면이 제자리로 안내합니다. 볼트를 조이기 전에는 다시 들어 올릴 수 있습니다. |
| **볼트 넣기** | 볼트 끝이 구멍 축에서 2 mm 안, 기울기가 구멍별 허용 각도(2–3.5°) 안이면 구멍이 볼트를 잡습니다. 그보다 비스듬하거나 어긋나면 볼트는 구멍 위에 걸려 들어가지 않습니다. 잡힌 뒤에는 축 방향 이동과 회전만 합니다. |
| **드릴로 조이기** | 비트를 볼트 머리의 십자 홈에 대고 누른 채(약 10–40 N) 트리거를 당깁니다. 시계 방향으로 초당 약 2.4바퀴 돌며 1바퀴에 4.5 mm씩 들어갑니다(볼트 하나에 0.8–2.7초). 다 조이면 클러치가 딸깍이며 헛돕니다. |

검증 영상에서는 부품과 볼트를 mocap 손으로 옮겼고, 드릴은 자세만 잡아 준 채 실제 트리거·모터·클러치 모델로 조였습니다.

직접 돌려 보기: `python MuJoCo_asset/tests/test_roadster.py --video` (조립 뒤 뒤집기·흔들기·낙하·주행까지 이어집니다)
