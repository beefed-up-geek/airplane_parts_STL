"""Airplane asset test: assemble the three units with the two bolts, flip and shake, spin the propeller, drop on a table.

  1. fuselage (with propeller) held on a jig; the lower wing + landing gear unit comes up from below and the lower-wing
     bolt is screwed in; the upper wing comes down and the upper-wing bolt (upper wing -> fuselage -> landing-gear post)
     is screwed in.  Hands are mocap welds; the screwdriver is an ideal 1 rev/s driver with a 0.08 N m slip clutch.
  2. all hands released, the jig flips the airplane (upside down, nose down, nose up, wing down) and shakes it
     (0.8 g and 2.2 g with 12-20 deg wobble).
  3. propeller: spun up to ~5 rev/s by a torque pulse, then left to coast; it must turn freely and stay on its axis.
  4. the jig lets go 3 cm above a table: the airplane lands on its wheels and tail and must stay in one piece.

Pass: bolts back off < 5 deg and creep < 0.1 mm, parts stay within 2 mm / 2 deg of their assembled pose (and settle back
within 1 mm), the propeller coasts > 1 s with its axis tilting < 1 deg, no MuJoCo warnings.

usage: python test_airplane.py [--video]     -> results/airplane.json (+ videos/airplane.mp4)
"""
import os, sys, json, time
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from airplane_lib import Thread, Driver, Hand, rel_pose

VIDEO = "--video" in sys.argv
UNITS = ["fuselage", "lower_wing", "upper_wing"]
BOLTS = ["bolt_lower_wing", "bolt_upper_wing"]


def build():
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "airplane.xml"))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], pos=[0, 0, -0.75], rgba=[0.78, 0.78, 0.78, 1])
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.35, 0.3, 0.02], pos=[0, 0, -0.02],
                rgba=[0.62, 0.5, 0.38, 1], friction=[0.6, 0.01, 0.0005])
    wb.add_light(pos=[0.6, -0.8, 1.4], dir=[-0.4, 0.6, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    tool = wb.add_body(name="tool", mocap=True, pos=[0, 0, -2])      # visual-only screwdriver
    for e in (0.5236, 2.0944):
        tool.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0078, 0.0018, 0.006], pos=[0, 0, 0.006], euler=[0, 0, e],
                      contype=0, conaffinity=0, rgba=[0.72, 0.74, 0.76, 1])
    tool.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0035, 0.03, 0], pos=[0, 0, 0.04], contype=0, conaffinity=0, rgba=[0.72, 0.74, 0.76, 1])
    tool.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.013, 0.045, 0], pos=[0, 0, 0.115], contype=0, conaffinity=0, rgba=[0.95, 0.65, 0.1, 1])
    return spec.compile()


m = build()
d = mujoco.MjData(m)
DT = m.opt.timestep
TH = {b: Thread(m, d, b) for b in BOLTS}
DR = {b: Driver(m, f"{b}_drive", tau_max=0.08) for b in BOLTS}
PUSH = {b: m.actuator(f"{b}_push").id for b in BOLTS}
H = {u: Hand(m, u) for u in UNITS}
tool = m.body_mocapid[m.body("tool").id]
PROP = m.joint("propeller_spin"); PV = m.jnt_dofadr[PROP.id]

mujoco.mj_forward(m, d)
REL = {u: rel_pose(m, d, "fuselage", u) for u in UNITS}
P0 = np.array([0.0, 0.0, 0.30])
def qadr(body):
    return m.jnt_qposadr[m.body(body).jntadr[0]]
lift0 = P0 - d.xpos[m.body("fuselage").id]
for u in UNITS:
    a = qadr(u); d.qpos[a:a + 3] += lift0
for b in BOLTS:
    TH[b].set_state(d, 0.09, 0.0, engaged=False)
bolt_vis = {b: [i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body(b).id and m.geom_group[i] == 2] for b in BOLTS}
def show_bolt(b, on):
    for i in bolt_vis[b]:
        m.geom_rgba[i, 3] = 1.0 if on else 0.0
for b in BOLTS:
    show_bolt(b, False)
mujoco.mj_forward(m, d)
FUS = [P0.copy(), np.array([1.0, 0, 0, 0])]

def world_target(u):
    Rf = Rot.from_quat(np.r_[FUS[1][1:], FUS[1][0]]); r, R = REL[u]
    q = (Rf * Rot.from_matrix(R)).as_quat()
    return FUS[0] + Rf.apply(r), np.r_[q[3], q[:3]]

STAGE = {"lower_wing": [(0, 0.30, -0.12), (0, 0, -0.12), (0, 0, 0)],
         "upper_wing": [(0, 0.30, 0.13), (0, 0, 0.13), (0, 0, 0)]}
for u, wp in STAGE.items():
    pos, quat = world_target(u); a = qadr(u)
    d.qpos[a:a + 3] = pos + np.array(wp[0]); d.qpos[a + 3:a + 7] = quat
mujoco.mj_forward(m, d)
for u in UNITS:
    H[u].grab(d)

# ---------------- logging / video ----------------
T = [0.0]; log = []; state = {"phase": "", "caption": ""}; baseline = {}
if VIDEO:
    from render_util import VideoWriter, Overlay, CamRig
    frames = VideoWriter(os.path.join(HERE, "videos", "airplane.mp4"), fps=30)
    renderer = mujoco.Renderer(m, 720, 1280); cam = CamRig(lookat=P0, distance=0.75, azimuth=135, elevation=-22); ov = Overlay()

def minjerk(s):
    s = np.clip(s, 0, 1); return s ** 3 * (10 - 15 * s + 6 * s * s)

def part_dev(ref):
    out = {}
    for u in ("lower_wing", "upper_wing"):
        r, R = rel_pose(m, d, "fuselage", u); r0, R0 = ref[u]
        out[u] = (float(np.linalg.norm(r - r0) * 1000), float(np.degrees(np.linalg.norm(Rot.from_matrix(R0.T @ R).as_rotvec()))))
    return out

def prop_axis_tilt():
    jid = PROP.id; b = m.jnt_bodyid[jid]
    ax_w = d.xmat[b].reshape(3, 3) @ m.jnt_axis[jid]
    ax_f = d.xmat[m.body("fuselage").id].reshape(3, 3).T @ ax_w
    return float(np.degrees(np.arccos(np.clip(ax_f @ baseline["prop_axis"], -1, 1))))

def record():
    row = {"t": round(T[0], 3), "phase": state["phase"], "prop_rev_s": round(float(d.qvel[PV] / (2 * np.pi)), 3),
           "bolt_turns": {b: round(-d.qpos[TH[b].qh] / (2 * np.pi), 3) for b in BOLTS}}
    if baseline:
        row["dev"] = {u: [round(v[0], 4), round(v[1], 4)] for u, v in part_dev(baseline["rel"]).items()}
        row["bolt_backoff_deg"] = {b: round(float(np.degrees(d.qpos[TH[b].qh] - baseline["hinge"][b])), 4) for b in BOLTS}
        row["prop_tilt_deg"] = round(prop_axis_tilt(), 4)
    log.append(row)
    if VIDEO:
        cam.update(); renderer.update_scene(d, cam.cam); img = renderer.render()
        lines = [state["caption"]]
        if "dev" in row:
            lines.append(f"max part shift {max(v[0] for v in row['dev'].values()):.3f} mm   "
                         f"max bolt back-off {max(abs(v) for v in row['bolt_backoff_deg'].values()):.2f} deg   "
                         f"propeller {row['prop_rev_s']:+.2f} rev/s")
        frames.add(ov.draw(img, state["phase"], lines, T[0]))

def step(n=1, ctrl=None):
    for _ in range(n):
        if ctrl: ctrl(T[0])
        for b in BOLTS:
            DR[b].apply(d); TH[b].update(d)
        mujoco.mj_step(m, d); T[0] += DT
        if not np.all(np.isfinite(d.qacc)):
            raise FloatingPointError(f"non-finite at t={T[0]:.3f}")
        if int(round(T[0] / DT)) % 33 == 0:
            record()

def move_unit(u, dur, k0, k1):
    w0, w1 = np.array(STAGE[u][k0]), np.array(STAGE[u][k1]); t0 = T[0]
    def c(t):
        s = minjerk((t - t0) / dur); pos, quat = world_target(u)
        H[u].move(d, pos + w0 + (w1 - w0) * s, quat)
    step(int(dur / DT), c)

def place_tool(b, lift=0.0):
    bid = m.body(b).id; R = d.xmat[bid].reshape(3, 3)
    q = Rot.from_matrix(R).as_quat()
    d.mocap_pos[tool], d.mocap_quat[tool] = d.xpos[bid] + R @ np.array([0, 0, 0.0017 + lift]), np.r_[q[3], q[:3]]

def drive_bolt(b, caption):
    state["caption"] = caption; th = TH[b]; show_bolt(b, True)
    s0, s1 = th.s_eng + 0.035, th.s_eng; t0 = T[0]; dur = 0.8
    def approach(t):
        s = minjerk((t - t0) / dur); v = (minjerk((t + DT - t0) / dur) - s) / DT
        d.qpos[th.qs] = s0 + (s1 - s0) * s; d.qvel[th.qs] = (s1 - s0) * v
        d.qpos[th.qh] = 0.0; d.qvel[th.vh] = 0.0; place_tool(b)
    step(int(dur / DT), approach)
    DR[b].on, DR[b].w_ref = True, -2 * np.pi; d.ctrl[PUSH[b]] = -1.0
    slip_t = None; t0 = T[0]
    while True:
        step(10, lambda t: place_tool(b))
        if DR[b].slipping and T[0] - t0 > 0.3:
            slip_t = slip_t or T[0]
        elif not DR[b].slipping:
            slip_t = None
        if slip_t and T[0] - slip_t > 0.8:
            break
        if T[0] - t0 > 12:
            raise RuntimeError(f"{b} did not seat")
    DR[b].on = False; d.ctrl[PUSH[b]] = 0.0
    turns = -d.qpos[th.qh] / (2 * np.pi); t_l = T[0]
    step(int(0.5 / DT), lambda t: place_tool(b, lift=0.06 * minjerk((t - t_l) / 0.5)))
    d.mocap_pos[tool] = [0, 0, -2]
    return {"turns_total": round(float(turns), 2), "time_s": round(T[0] - t0 - 0.5, 2), "clamp_force_N": round(TH[b].axial, 2)}

def hold_fus(t):
    H["fuselage"].move(d, *FUS)

summary = {"bolts": {}}; wall = time.time()
# ---------------- 1. assembly ----------------
state.update(phase="1. 조립 / Assembly", caption="fuselage (with propeller) on the jig; lower wing + landing gear comes up")
if VIDEO: cam.target(lookat=P0, distance=0.85, azimuth=135, elevation=-20, snap=True)
step(int(0.5 / DT), hold_fus)
move_unit("lower_wing", 1.0, 0, 1); move_unit("lower_wing", 0.9, 1, 2); step(int(0.2 / DT), hold_fus)
if VIDEO: cam.target(lookat=P0 + [0, 0, -0.04], distance=0.55, azimuth=120, elevation=12)
summary["bolts"]["bolt_lower_wing"] = drive_bolt("bolt_lower_wing", "lower-wing bolt: from below, through the lower wing into the fuselage")
H["lower_wing"].release(d)
if VIDEO: cam.target(lookat=P0, distance=0.85, azimuth=150, elevation=-15)
state["caption"] = "upper wing comes down"
move_unit("upper_wing", 1.0, 0, 1); move_unit("upper_wing", 0.9, 1, 2); step(int(0.2 / DT), hold_fus)
if VIDEO: cam.target(lookat=P0 + [0, 0, 0.04], distance=0.5, azimuth=150, elevation=-40)
summary["bolts"]["bolt_upper_wing"] = drive_bolt("bolt_upper_wing", "upper-wing bolt: upper wing -> fuselage -> landing-gear post")
H["upper_wing"].release(d)
state["caption"] = "hands released: only the two bolts hold the three units"
if VIDEO: cam.target(lookat=P0, distance=0.8, azimuth=135, elevation=-20)
step(int(1.0 / DT), hold_fus)
baseline["rel"] = {u: rel_pose(m, d, "fuselage", u) for u in UNITS}
baseline["hinge"] = {b: float(d.qpos[TH[b].qh]) for b in BOLTS}
baseline["slide"] = {b: float(d.qpos[TH[b].qs]) for b in BOLTS}
jb = m.jnt_bodyid[PROP.id]
baseline["prop_axis"] = d.xmat[m.body("fuselage").id].reshape(3, 3).T @ (d.xmat[jb].reshape(3, 3) @ m.jnt_axis[PROP.id])
summary["assembled_vs_reference_pose"] = {u: {"shift_mm": round(v[0], 3), "rot_deg": round(v[1], 3)} for u, v in part_dev(REL).items()}

# ---------------- 2. flip and shake ----------------
def rot_seq(keys, dur):
    t0 = T[0]
    def c(t):
        s = (t - t0) / dur
        for (s0, R0), (s1, R1) in zip(keys[:-1], keys[1:]):
            if s <= s1:
                R = Slerp([0, 1], Rot.concatenate([R0, R1]))(minjerk((s - s0) / (s1 - s0))); break
        else:
            R = keys[-1][1]
        q = R.as_quat(); FUS[1] = np.r_[q[3], q[:3]]; H["fuselage"].move(d, *FUS)
    step(int(dur / DT), c)
I = Rot.identity(); E = lambda ax, a: Rot.from_euler(ax, a, degrees=True)
state.update(phase="2. 뒤집기 / Flip", caption="upside down")
if VIDEO: cam.target(lookat=P0, distance=0.9, azimuth=135, elevation=-15)
rot_seq([(0, I), (1, E("x", 180))], 1.5); step(int(1.2 / DT), hold_fus)
state["caption"] = "nose down"; rot_seq([(0, E("x", 180)), (1, E("y", 90))], 1.5); step(int(0.8 / DT), hold_fus)
state["caption"] = "nose up, then wing down"
rot_seq([(0, E("y", 90)), (0.5, E("y", -90)), (1, E("x", 90))], 2.5); step(int(0.8 / DT), hold_fus)
rot_seq([(0, E("x", 90)), (1, I)], 1.2); step(int(0.5 / DT), hold_fus)

def shake(dur, amp, freq, rot_deg, rot_freq, label):
    t0 = T[0]; ph = np.array([0.0, 1.3, 2.6])
    def c(t):
        u = t - t0; env = minjerk(u / 0.4) * minjerk((dur - u) / 0.4)
        off = env * amp * np.sin(2 * np.pi * freq * u + ph) * np.array([1.0, 1.0, 0.8])
        q = Rot.from_euler("xyz", env * np.radians(rot_deg) * np.sin(2 * np.pi * rot_freq * u + ph)).as_quat()
        H["fuselage"].move(d, P0 + off, np.r_[q[3], q[:3]])
    state["caption"] = label; step(int(dur / DT), c)
    FUS[0], FUS[1] = P0.copy(), np.array([1.0, 0, 0, 0]); step(int(0.4 / DT), hold_fus)
state["phase"] = "3. 흔들기 / Shake"
if VIDEO: cam.target(lookat=P0, distance=0.9, azimuth=120, elevation=-18)
a1 = 0.012 * (2 * np.pi * 4) ** 2 / 9.81; a2 = 0.015 * (2 * np.pi * 6) ** 2 / 9.81
shake(3.0, 0.012, 4.0, 12, 2.5, f"hand shake: 12 mm @ 4 Hz (peak {a1:.1f} g) + 12 deg wobble")
shake(3.0, 0.015, 6.0, 20, 3.0, f"vigorous: 15 mm @ 6 Hz (peak {a2:.1f} g) + 20 deg wobble")
step(int(1.0 / DT), hold_fus)
shake_rows = [r for r in log if r["phase"].startswith(("2", "3"))]
fs = {"max_part_shift_mm": {u: round(max(r["dev"][u][0] for r in shake_rows), 3) for u in ("lower_wing", "upper_wing")},
      "max_part_rotation_deg": {u: round(max(r["dev"][u][1] for r in shake_rows), 3) for u in ("lower_wing", "upper_wing")},
      "final_part_shift_mm": {u: round(v[0], 3) for u, v in part_dev(baseline["rel"]).items()},
      "max_bolt_backoff_deg": {b: round(max(abs(r["bolt_backoff_deg"][b]) for r in shake_rows), 3) for b in BOLTS},
      "final_bolt_slide_change_mm": {b: round(float((d.qpos[TH[b].qs] - baseline["slide"][b]) * 1000), 4) for b in BOLTS},
      "max_propeller_axis_tilt_deg": round(max(r["prop_tilt_deg"] for r in shake_rows), 4),
      "shake_peak_accel_g": [round(a1, 2), round(a2, 2)], "clamp_force_N_after": {b: round(TH[b].axial, 2) for b in BOLTS}}
summary["flip_shake"] = fs

# ---------------- 3. propeller spin ----------------
state.update(phase="4. 프로펠러 / Propeller", caption="torque pulse spins the propeller, then it coasts")
if VIDEO: cam.target(lookat=P0 + [0.05, 0, 0], distance=0.45, azimuth=200, elevation=-12)
t0 = T[0]
def pulse(t):
    d.qfrc_applied[PV] = 0.004 if t - t0 < 0.15 else 0.0
    hold_fus(t)
step(int(0.15 / DT), pulse); d.qfrc_applied[PV] = 0.0
w_peak = float(d.qvel[PV] / (2 * np.pi)); t_spin = T[0]; tilt = 0.0; coast_s = None
while T[0] - t_spin < 6.0:
    step(20, hold_fus); tilt = max(tilt, prop_axis_tilt())
    if coast_s is None and abs(d.qvel[PV]) < 0.05 * 2 * np.pi:
        coast_s = T[0] - t_spin; break
summary["propeller"] = {"peak_rev_s": round(w_peak, 2), "coast_time_s_to_0.05rev_s": round(coast_s if coast_s else T[0] - t_spin, 2),
                        "turns_coasting": round(float(abs(d.qpos[m.jnt_qposadr[PROP.id]]) / (2 * np.pi)), 1),
                        "max_axis_tilt_deg": round(tilt, 4), "final_rev_s": round(float(d.qvel[PV] / (2 * np.pi)), 3)}

# ---------------- 4. drop on the table ----------------
state.update(phase="5. 낙하 / Drop", caption="the jig lets go 3 cm above the table")
if VIDEO: cam.target(lookat=[0, 0, 0.10], distance=0.7, azimuth=140, elevation=-15)
fz = d.xpos[m.body("fuselage").id][2]; t0 = T[0]; target = np.array([0, 0, 0.112 + 0.03])
start = FUS[0].copy()
def lower(t):
    s = minjerk((t - t0) / 1.5); FUS[0] = start + (target - start) * s; hold_fus(t)
step(int(1.6 / DT), lower)
pre_drop = {u: rel_pose(m, d, "fuselage", u) for u in UNITS}
H["fuselage"].release(d)
step(int(2.0 / DT))
dd = part_dev(pre_drop)
summary["drop"] = {"part_shift_after_drop_mm": {u: round(v[0], 3) for u, v in dd.items()},
                   "part_rot_after_drop_deg": {u: round(v[1], 3) for u, v in dd.items()},
                   "fuselage_pitch_on_table_deg": round(float(np.degrees(np.arcsin(-d.xmat[m.body('fuselage').id].reshape(3, 3)[2, 0]))), 2),
                   "fuselage_height_m": round(float(d.xpos[m.body("fuselage").id][2]), 4)}

warn = int(sum(w.number for w in d.warning))
summary["sim"] = {"timestep_s": DT, "sim_time_s": round(T[0], 2), "wall_time_s": round(time.time() - wall, 1), "warnings": warn,
                  "mujoco": mujoco.__version__}
checks = {"bolts_backoff_under_5deg": all(v < 5 for v in fs["max_bolt_backoff_deg"].values()),
          "bolts_creep_under_0.1mm": all(abs(v) < 0.1 for v in fs["final_bolt_slide_change_mm"].values()),
          "parts_within_2mm_2deg": all(v < 2 for v in fs["max_part_shift_mm"].values()) and all(v < 2 for v in fs["max_part_rotation_deg"].values()),
          "parts_settle_within_1mm": all(v < 1 for v in fs["final_part_shift_mm"].values()),
          "propeller_spins_freely": summary["propeller"]["peak_rev_s"] > 2 and summary["propeller"]["coast_time_s_to_0.05rev_s"] > 1.0,
          "propeller_axis_tilt_under_1deg": summary["propeller"]["max_axis_tilt_deg"] < 1 and fs["max_propeller_axis_tilt_deg"] < 1,
          "intact_after_drop": all(v < 1 for v in summary["drop"]["part_shift_after_drop_mm"].values()),
          "no_warnings": warn == 0}
summary["checks"] = checks; summary["pass"] = bool(all(checks.values()))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(summary, open(os.path.join(HERE, "results", "airplane.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
if VIDEO:
    frames.close()
