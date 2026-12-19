"""Does a badly aligned bolt stay out of the hole?   usage: python test_bolt_insertion.py airplane|roadster

A hand (mocap weld) pushes a bolt at each threaded hole along the bolt's own axis, with a tilt and a sideways error, until
the tip would be 2 mm past the mouth of the hole.
  - inside the limits of the hole (sockets[*].max_tilt_deg / max_tip_offset_m) the hole must take the bolt
  - outside them the bolt must stay on top: not captured, tip no deeper than 3.5 mm, no solver warnings
The limits themselves come from a collision analysis of the bolt and hole shapes (results/bolt_fit_analysis.json).
-> <model>/MuJoCo_asset/tests/results/bolt_insertion.json
"""
import os, sys, json
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot

name = sys.argv[1] if len(sys.argv) > 1 else "roadster"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), name, "MuJoCo_asset")
sys.path.insert(0, ROOT)
lib = __import__(name + "_lib")
m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "scene.xml"))
BOLTS = ["bolt_1", "bolt_2", "bolt_3"]; TIP = lib.INFO["bolt_length_below_flange_m"]
UNITS = ["chassis", "body", "seat", "trunk_lid"] if name == "roadster" else ["fuselage", "lower_wing", "upper_wing"]


def trial(sock, tilt, off):
    d = mujoco.MjData(m); S = lib.Sockets(m, d); S.assemble(d, tight=True)
    for so in S:
        so.release(d); so.cooldown = 0
    mujoco.mj_forward(m, d)
    hands = [lib.Hand(m, u) for u in UNITS]; [h.grab(d) for h in hands]; p0 = [d.mocap_pos[h.mid].copy() for h in hands]
    for i, b in enumerate(BOLTS):
        lib.hold(m, d, b, [0.6 + 0.05 * i, 0.5, 0.6], [1, 0, 0, 0])
    mujoco.mj_forward(m, d); hb = [lib.Hand(m, b) for b in BOLTS]; [h.grab(d) for h in hb]
    for k in range(600):                                   # lift the assembled parts 0.4 m so every hole can be reached
        f = min(1, k / 500) * 0.4
        for h, p in zip(hands, p0): h.move(d, p + [0, 0, f], d.mocap_quat[h.mid])
        S.update(d); mujoco.mj_step(m, d)
    so = S[sock]; o, R = so.frame(d); b = BOLTS[0]; h = hb[0]
    Rt = R @ Rot.from_euler("y", tilt, degrees=True).as_matrix(); z = Rt[:, 2]; q = np.zeros(4); mujoco.mju_mat2Quat(q, Rt.flatten())
    aim = o + R[:, 0] * off
    pos = lambda st: aim + z * (st + TIP)                  # tip `st` above the mouth, moving along the bolt's own axis
    lib.hold(m, d, b, pos(0.03), q); mujoco.mj_forward(m, d); h.grab(d)
    for k in range(2500):
        h.move(d, pos(0.03 + (-0.002 - 0.03) * min(1, k / 2000)), q); S.update(d); mujoco.mj_step(m, d)
    s, _, tl, _, _ = so.bolt_coords(d, b); cap = so.bolt == b
    return bool(cap), float(((d.qpos[so.qs] if cap else s) - TIP) * 1000), float(tl), int(sum(w.number for w in d.warning))


out = {"holes": {}}; ok = True
for sock, info in lib.INFO["sockets"].items():
    lim, offlim = info["max_tilt_deg"], info["max_tip_offset_m"]
    inside = [(0.0, 0.0), (0.0, 0.0015), (lim - 0.5, 0.0)]
    outside = [(lim + 2.5, 0.0), (10.0, 0.0), (20.0, 0.0), (0.0, 0.005), (10.0, 0.005)]
    rows = []
    for kind, cases in (("inside", inside), ("outside", outside)):
        for tilt, off in cases:
            cap, tip, tl, warn = trial(sock, tilt, off)
            good = (cap if kind == "inside" else (not cap and tip > -3.5)) and warn == 0
            ok &= good
            rows.append({"tilt_deg": tilt, "offset_mm": off * 1000, "expected": "goes in" if kind == "inside" else "stays out",
                         "captured": cap, "tip_below_mouth_mm": round(-tip, 2), "ok": bool(good)})
            print(sock, rows[-1], flush=True)
    out["holes"][sock] = {"max_tilt_deg": lim, "max_tip_offset_mm": offlim * 1000, "trials": rows}
out["pass"] = bool(ok)
os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "tests", "results", "bolt_insertion.json"), "w"), indent=1)
print("PASS" if ok else "FAIL")
