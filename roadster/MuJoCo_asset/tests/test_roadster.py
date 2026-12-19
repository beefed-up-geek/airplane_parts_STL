"""Roadster asset test: everything starts loose on the floor; assemble with three bolts and the drill; flip, shake,
roll, drop.

  0. the chassis (on its four wheels), the body shell, the seat, the trunk lid and three bolts lie apart on the floor.
     The body shell is lifted: nothing else may move (the parts are not attached to each other).
  1. assembly.  Hands are mocap welds (hold_<body>); bolts are tightened by the drill model (drill.xml): it is held on the
     bolt head, its trigger is pressed, the motor turns the bit (about 2.4 rev/s) until the clutch ratchets.
       - a hand keeps the chassis from rolling away; the body shell comes down over the three posts
       - the seat goes onto the middle post, then the trunk lid onto the rear post (both only resting)
       - then the three bolts: bolt_1 through the trunk lid into the rear post, bolt_2 through the seat into the middle
         post, bolt_3 into the front post (nothing is stacked there)
  2. all hands released except the one on the chassis: flip (upside down, nose down, nose up, on its side) and shake
     (0.8 g and 2.2 g with 12-20 deg wobble).
  3. wheels: back on the floor, hands off, the car is pushed for 1 s and coasts; then lifted, one wheel is spun.
  4. the hand lets go 3 cm above the floor.

Pass: parts separate before assembly; every bolt is captured, threads in and seats under the drill; bolts back off
< 5 deg and creep < 0.1 mm; parts stay within 2 mm / 2 deg of their assembled pose (and settle back within 1 mm); the car
rolls without slipping on its four wheels and coasts; no MuJoCo warnings.

usage: python test_roadster.py [--video]     -> results/roadster.json (+ videos/roadster.mp4)
"""
import os, sys, json, time
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COMMON = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common_parts", "MuJoCo_asset")
sys.path.insert(0, ROOT); sys.path.insert(0, COMMON); sys.path.insert(0, os.path.join(COMMON, "tests"))
from roadster_lib import Sockets, Hand, rel_pose, INFO
from drill_lib import DrillController

VIDEO = "--video" in sys.argv
UNITS = ["chassis", "body", "seat", "trunk_lid"]
PLAN = [("bolt_1", "socket_rear"), ("bolt_2", "socket_middle"), ("bolt_3", "socket_front")]
BOLTS = [b for b, _ in PLAN]
SOCK_OF = dict(PLAN)
WHEELS = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
DRILL_HOME = [0.40, 0.02, 0.05]


def build():
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "roadster.xml"))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.74, 0.72, 0.68, 1], friction=[0.6, 0.01, 0.0005])
    wb.add_light(pos=[0.6, -0.8, 1.4], dir=[-0.4, 0.6, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    dspec = mujoco.MjSpec.from_file(os.path.join(COMMON, "drill.xml"))
    fr = wb.add_frame(pos=DRILL_HOME, quat=[0.5, 0.5, 0.5, 0.5])
    fr.attach_body(dspec.body("drill"), "drill/", "")
    wb.add_body(name="drill_hand", mocap=True, pos=DRILL_HOME, quat=[0.5, 0.5, 0.5, 0.5])
    e = spec.add_equality(name="hold_drill", type=mujoco.mjtEq.mjEQ_WELD, name1="drill_hand", name2="drill/drill",
                          objtype=mujoco.mjtObj.mjOBJ_BODY, active=False)
    e.data = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1.0, 0]
    e.solref = [0.005, 1]
    return spec.compile()


m = build()
d = mujoco.MjData(m)
DT = m.opt.timestep
S = Sockets(m, d)
DC = DrillController(m, prefix="drill/")
H = {u: Hand(m, u) for u in UNITS + BOLTS}
DRILL = m.body("drill/drill").id; DH = m.body_mocapid[m.body("drill_hand").id]; DEQ = m.equality("hold_drill").id
TIP = m.site("drill/drill_bit_tip").id
TRIG = m.jnt_dofadr[m.joint("drill/drill_trigger").id]
BID = {b: m.body(b).id for b in UNITS + BOLTS}
WQ = {w: m.jnt_qposadr[m.joint(w + "_axle").id] for w in WHEELS}; WV = {w: m.jnt_dofadr[m.joint(w + "_axle").id] for w in WHEELS}
RW = INFO["wheel_radius_m"]
mujoco.mj_forward(m, d)
TIP_LOCAL = d.xmat[DRILL].reshape(3, 3).T @ (d.site_xpos[TIP] - d.xpos[DRILL])
REL = {u: (np.array(p), Rot.from_quat(np.r_[q[1:], q[0]]).as_matrix()) for u, (p, q) in INFO["assembled_pose_in_chassis_frame"].items()}
REL["chassis"] = (np.zeros(3), np.eye(3))
CH = [np.zeros(3), np.array([1.0, 0, 0, 0])]          # pose of the hand on the chassis
HOLD = [False]
P_UP = np.array([0.0, 0.0, 0.36])

# ---------------- logging / video ----------------
T = [0.0]; log = []; state = {"phase": "", "caption": ""}; baseline = {}; trigger = [False]
if VIDEO:
    from render_util import VideoWriter, Overlay, CamRig
    frames = VideoWriter(os.path.join(HERE, "videos", "roadster.mp4"), fps=30)
    renderer = mujoco.Renderer(m, 720, 1280); cam = CamRig(lookat=[0.08, 0, 0.04], distance=1.0, azimuth=140, elevation=-30); ov = Overlay()

def minjerk(s):
    s = np.clip(s, 0, 1); return s ** 3 * (10 - 15 * s + 6 * s * s)

def wxyz(R):
    q = Rot.from_matrix(R).as_quat(); return np.r_[q[3], q[:3]]

def part_dev(ref):
    out = {}
    for u in UNITS[1:]:
        r, R = rel_pose(m, d, "chassis", u); r0, R0 = ref[u]
        out[u] = (float(np.linalg.norm(r - r0) * 1000), float(np.degrees(np.linalg.norm(Rot.from_matrix(R0.T @ R).as_rotvec()))))
    return out

timeline = []          # [time, phase, caption] whenever the caption changes
def record():
    if not timeline or timeline[-1][1:] != [state["phase"], state["caption"]]:
        timeline.append([round(T[0], 2), state["phase"], state["caption"]])
    row = {"t": round(T[0], 3), "phase": state["phase"], "chassis_x": round(float(d.xpos[BID["chassis"]][0]), 4)}
    if baseline:
        row["dev"] = {u: [round(v[0], 4), round(v[1], 4)] for u, v in part_dev(baseline["rel"]).items()}
        row["bolt_backoff_deg"] = {b: round(float(np.degrees(d.qpos[S[SOCK_OF[b]].qh] - baseline["hinge"][b])), 4) for b in BOLTS}
    log.append(row)
    if VIDEO:
        cam.update(); renderer.update_scene(d, cam.cam); img = renderer.render()
        lines = [state["caption"]]
        if "dev" in row:
            lines.append(f"max part shift {max(v[0] for v in row['dev'].values()):.3f} mm   "
                         f"max bolt back-off {max(abs(v) for v in row['bolt_backoff_deg'].values()):.2f} deg")
        frames.add(ov.draw(img, state["phase"], lines, T[0]))

def step(n=1, ctrl=None):
    for _ in range(n):
        if ctrl: ctrl(T[0])
        d.qfrc_applied[TRIG] = 0.06 if trigger[0] else 0.0       # a finger on the trigger
        S.update(d); DC.apply(d)
        mujoco.mj_step(m, d); T[0] += DT
        if not np.all(np.isfinite(d.qacc)):
            raise FloatingPointError(f"non-finite at t={T[0]:.3f}")
        if int(round(T[0] / DT)) % 33 == 0:
            record()

def hold_ch(t=None):
    if HOLD[0]: H["chassis"].move(d, *CH)

def target(u):
    """World pose of unit u in its assembled place on the chassis."""
    Rc = d.xmat[BID["chassis"]].reshape(3, 3); r, R = REL[u]
    return d.xpos[BID["chassis"]] + Rc @ r, Rc @ R

def move(name, waypoints):
    """Move the hand of `name` through [(pos, R, duration)] from its current mocap pose."""
    h = H[name]
    for pos, R, dur in waypoints:
        p0, q0 = d.mocap_pos[h.mid].copy(), d.mocap_quat[h.mid].copy(); t0 = T[0]
        sl = Slerp([0, 1], Rot.from_quat([np.r_[q0[1:], q0[0]], Rot.from_matrix(R).as_quat()]))
        def c(t):
            s = minjerk((t - t0) / dur); q = sl(s).as_quat()
            h.move(d, p0 + (np.asarray(pos) - p0) * s, np.r_[q[3], q[:3]])
            if name != "chassis": hold_ch()
        step(int(dur / DT), c)

# ---------------- drill handling ----------------
def drill_pose(tip, bit_dir, handle_dir):
    x = bit_dir / np.linalg.norm(bit_dir); z = -np.asarray(handle_dir, float); z = z - (z @ x) * x; z /= np.linalg.norm(z)
    R = np.stack([x, np.cross(z, x), z], axis=1)
    return tip - R @ TIP_LOCAL, R

def drill_to(tip, bit_dir, handle_dir, dur):
    pos, R = drill_pose(np.asarray(tip, float), np.asarray(bit_dir, float), handle_dir)
    p0, q0 = d.mocap_pos[DH].copy(), d.mocap_quat[DH].copy(); t0 = T[0]
    sl = Slerp([0, 1], Rot.from_quat([np.r_[q0[1:], q0[0]], Rot.from_matrix(R).as_quat()]))
    def c(t):
        s = minjerk((t - t0) / dur); q = sl(s).as_quat()
        d.mocap_pos[DH], d.mocap_quat[DH] = p0 + (pos - p0) * s, np.r_[q[3], q[:3]]; hold_ch()
    step(int(dur / DT), c)

def grab_drill():
    d.mocap_pos[DH], d.mocap_quat[DH] = d.xpos[DRILL], d.xquat[DRILL]; d.eq_active[DEQ] = 1

FIRM = [True]
def press(bolt, handle_dir, lead=None):
    """Keep the bit on the bolt axis, pressing `lead` ahead of where the tip is (compliant push)."""
    b = BID[bolt]; Rb = d.xmat[b].reshape(3, 3); z = Rb[:, 2]
    floor = d.xpos[b] + z * 0.0017
    depth = float((d.site_xpos[TIP] - floor) @ z)                 # tip height above the recess floor
    if lead is None:                                              # push firmly until the bit has dropped into the cross
        if S[SOCK_OF[bolt]].engaged: FIRM[0] = False              # recess and the thread has caught (~40 N), then lightly (~10 N)
        lead = 0.0006 if FIRM[0] else 0.00015
    tip = floor + z * max(depth - lead, -0.0004)
    pos, R = drill_pose(tip, -z, handle_dir)
    d.mocap_pos[DH], d.mocap_quat[DH] = pos, wxyz(R)
    return depth

def drive(bolt, handle_dir, caption):
    """Bring the drill to the bolt head, press, pull the trigger until the clutch ratchets on the seated bolt."""
    so = S[SOCK_OF[bolt]]; state["caption"] = caption
    b = BID[bolt]; z = d.xmat[b].reshape(3, 3)[:, 2].copy(); head = d.xpos[b] + z * 0.0152
    drill_to(head + z * 0.20, -z, handle_dir, 1.2)
    drill_to(d.xpos[b] + d.xmat[b].reshape(3, 3)[:, 2] * 0.019, -z, handle_dir, 0.8)
    FIRM[0] = True
    t0 = T[0]; trigger[0] = True; slip_t = None; s_start = float(d.qpos[so.qs]); th0 = float(d.qpos[so.qh])
    log = []
    while True:
        step(10, lambda t: (press(bolt, handle_dir), hold_ch()))
        log.append((T[0], float(d.qpos[so.qs]), float(d.qpos[so.qh]), bool(so.engaged), bool(DC.slipping), DC.motor_phase, DC.speed(d)))
        depth = float((d.site_xpos[TIP] - (d.xpos[b] + d.xmat[b].reshape(3, 3)[:, 2] * 0.0017)) @ d.xmat[b].reshape(3, 3)[:, 2])
        if DC.slipping and so.engaged and d.qpos[so.qs] < 0.0006:
            slip_t = slip_t or T[0]
        else:
            slip_t = None
        if slip_t and T[0] - slip_t > 0.65:      # the real drill is held about 0.5-0.8 s after the bolt seats
            break
        if T[0] - t0 > 20:
            raise RuntimeError(f"{bolt} did not seat: s={d.qpos[so.qs]*1000:.2f} mm engaged={so.engaged} bolt={so.bolt} depth={depth*1000:.2f} mm")
    trigger[0] = False
    res = {"socket": so.name, "turns_total": round((th0 - float(d.qpos[so.qh])) / (2 * np.pi), 2), "time_s": round(T[0] - t0, 2),
           "travel_mm": round((s_start - float(d.qpos[so.qs])) * 1000, 2), "seat_gap_mm": round(float(d.qpos[so.qs]) * 1000, 3)}
    L = np.array(log, float); eng = L[L[:, 3] > 0]; s0 = eng[0, 1]
    mid = eng[(eng[:, 1] < 0.85 * s0) & (eng[:, 1] > 0.15 * s0)]
    sl = L[L[:, 4] > 0]; sl = sl[sl[:, 0] >= slip_t - 1e-9]
    res["time_trigger_to_seated_s"] = round(float(slip_t - t0), 2)
    res["time_thread_caught_to_seated_s"] = round(float(slip_t - eng[0, 0]), 2)
    res["spindle_rev_s_while_driving"] = round(float(-(mid[-1, 2] - mid[0, 2]) / (mid[-1, 0] - mid[0, 0]) / (2 * np.pi)), 3)
    res["bolt_travel_speed_mm_s"] = round(float(-(mid[-1, 1] - mid[0, 1]) / (mid[-1, 0] - mid[0, 0]) * 1000), 2)
    res["mm_per_turn"] = round(float((mid[-1, 1] - mid[0, 1]) / (mid[-1, 2] - mid[0, 2]) * 2 * np.pi * 1000), 3)
    res["clutch_clicks_per_s"] = round(float((sl[-1, 5] - sl[0, 5]) / (2 * np.pi) * DC.n_teeth / (sl[-1, 0] - sl[0, 0])), 1)
    res["spindle_rev_s_when_seated"] = round(float(np.abs(sl[len(sl) // 2:, 6]).mean() / (2 * np.pi)), 3)
    res["time_held_after_seated_s"] = round(float(T[0] - slip_t), 2)
    step(int(0.3 / DT), lambda t: (press(bolt, handle_dir, lead=0.0), hold_ch()))
    b_pos = d.xpos[b].copy(); zz = d.xmat[b].reshape(3, 3)[:, 2].copy()
    drill_to(b_pos + zz * 0.12, -zz, handle_dir, 0.8)
    res["clamp_force_N"] = round(so.axial, 2)             # with the drill gone: what the thread keeps
    return res

def insert_bolt(bolt):
    """Pick the bolt from the floor and push it into its post until the socket captures it."""
    so = S[SOCK_OF[bolt]]; h = H[bolt]; h.grab(d)
    o, R = so.frame(d); p = d.xpos[BID[bolt]].copy()
    move(bolt, [(p + [0, 0, 0.12], d.xmat[BID[bolt]].reshape(3, 3), 0.6), ([p[0], p[1], o[2] + 0.12], R, 0.6), (o + R[:, 2] * 0.12, R, 0.9),
                (o + R[:, 2] * 0.060, R, 0.7), (o + R[:, 2] * (so.s_cap - 0.002), R, 0.7)])
    step(int(0.15 / DT), hold_ch)
    ok = so.bolt == bolt
    h.release(d); step(int(0.4 / DT), hold_ch)
    return ok

def place(u, lift, caption):
    state["caption"] = caption
    H[u].grab(d); p, R = target(u)
    move(u, [(d.xpos[BID[u]] + [0, 0, lift], d.xmat[BID[u]].reshape(3, 3), 0.8), (p + [0, 0, 0.12], R, 1.2), (p + [0, 0, 0.004], R, 1.0)])
    H[u].release(d); step(int(0.5 / DT), hold_ch)
    r, Rr = rel_pose(m, d, "chassis", u)
    return {"shift_mm": round(float(np.linalg.norm(r) * 1000), 3), "rot_deg": round(float(np.degrees(np.linalg.norm(Rot.from_matrix(Rr).as_rotvec()))), 3)}

summary = {"bolts": {}}; wall = time.time()
# ---------------- 0. loose parts on the floor ----------------
state.update(phase="0. 바닥 위 부품 / Loose parts", caption="chassis on its wheels, body shell, seat, trunk lid and three bolts lie apart")
step(int(1.0 / DT))
rest = {b: d.xpos[i].copy() for b, i in BID.items()}
settle_speed = float(np.abs(d.qvel).max())
H["body"].grab(d)
state["caption"] = "lifting the body shell: nothing else moves"
move("body", [(d.xpos[BID["body"]] + [0, 0, 0.15], np.eye(3), 1.2)])
moved = {b: round(float(np.linalg.norm(d.xpos[i] - rest[b]) * 1000), 3) for b, i in BID.items() if b != "body"}
summary["loose_parts"] = {"moved_mm_when_body_lifted": moved, "max_speed_at_rest": round(settle_speed, 5),
                          "sockets_empty": all(s.bolt is None for s in S)}

# ---------------- 1. assembly ----------------
state.update(phase="1. 조립 / Assembly", caption="a hand steadies the chassis; the body shell comes down over the three posts")
if VIDEO: cam.target(lookat=[0.04, 0, 0.06], distance=0.85, azimuth=150, elevation=-25)
H["chassis"].grab(d); CH[0], CH[1] = d.xpos[BID["chassis"]].copy(), d.xquat[BID["chassis"]].copy(); HOLD[0] = True
grab_drill(); drill_to([0.40, 0.02, 0.30], [0, 0, -1], [0, 1, 0], 1.0)
placed = {}
p, R = target("body")
move("body", [(p + [0, 0, 0.15], R, 1.2), (p + [0, 0, 0.004], R, 1.0)])
H["body"].release(d); step(int(0.5 / DT), hold_ch)
r, Rr = rel_pose(m, d, "chassis", "body")
placed["body"] = {"shift_mm": round(float(np.linalg.norm(r) * 1000), 3), "rot_deg": round(float(np.degrees(np.linalg.norm(Rot.from_matrix(Rr).as_rotvec()))), 3)}
cap = {}
if VIDEO: cam.target(lookat=[0.01, 0, 0.09], distance=0.5, azimuth=150, elevation=-32)
placed["seat"] = place("seat", 0.18, "seat onto the middle post")
if VIDEO: cam.target(lookat=[-0.04, 0, 0.08], distance=0.45, azimuth=165, elevation=-30)
placed["trunk_lid"] = place("trunk_lid", 0.15, "trunk lid onto the rear post")
if VIDEO: cam.target(lookat=[-0.03, 0, 0.07], distance=0.6, azimuth=160, elevation=-30)
state["caption"] = "bolt_1 into the rear post"
cap["bolt_1"] = insert_bolt("bolt_1")
summary["bolts"]["bolt_1"] = drive("bolt_1", [0, 1, 0], "drill: bolt_1 clamps the trunk lid and the body shell to the rear post")
if VIDEO: cam.target(lookat=[0.02, 0, 0.08], distance=0.6, azimuth=150, elevation=-32)
state["caption"] = "bolt_2 into the middle post"
cap["bolt_2"] = insert_bolt("bolt_2")
summary["bolts"]["bolt_2"] = drive("bolt_2", [0, 1, 0], "drill: bolt_2 clamps the seat to the middle post")
state["caption"] = "bolt_3 into the front post"
cap["bolt_3"] = insert_bolt("bolt_3")
summary["bolts"]["bolt_3"] = drive("bolt_3", [0, 1, 0], "drill: bolt_3 threads into the front post")
summary["captured_on_insertion"] = cap; summary["parts_resting_before_bolting"] = placed
drill_to([0.40, 0.02, 0.30], [0, 0, -1], [0, 1, 0], 1.2)
state["caption"] = "hands off the parts: only the three bolts hold them on the chassis"
if VIDEO: cam.target(lookat=[0.04, 0, 0.10], distance=0.85, azimuth=135, elevation=-20)
step(int(1.0 / DT), hold_ch)
baseline["rel"] = {u: rel_pose(m, d, "chassis", u) for u in UNITS}
baseline["hinge"] = {b: float(d.qpos[S[SOCK_OF[b]].qh]) for b in BOLTS}
baseline["slide"] = {b: float(d.qpos[S[SOCK_OF[b]].qs]) for b in BOLTS}
summary["assembled_vs_reference_pose"] = {u: {"shift_mm": round(v[0], 3), "rot_deg": round(v[1], 3)} for u, v in part_dev(REL).items()}

# ---------------- 2. flip and shake ----------------
state.update(phase="2. 뒤집기 / Flip", caption="lifted by the chassis")
move("chassis", [(P_UP, np.eye(3), 1.5)]); CH[0], CH[1] = P_UP.copy(), np.array([1.0, 0, 0, 0])
def rot_seq(keys, dur):
    t0 = T[0]
    def c(t):
        s = (t - t0) / dur
        for (s0, R0), (s1, R1) in zip(keys[:-1], keys[1:]):
            if s <= s1:
                R = Slerp([0, 1], Rot.concatenate([R0, R1]))(minjerk((s - s0) / (s1 - s0))); break
        else:
            R = keys[-1][1]
        q = R.as_quat(); CH[1] = np.r_[q[3], q[:3]]; hold_ch()
    step(int(dur / DT), c)
I = Rot.identity(); E = lambda ax, a: Rot.from_euler(ax, a, degrees=True)
if VIDEO: cam.target(lookat=P_UP + [0.04, 0, 0.03], distance=0.9, azimuth=135, elevation=-15)
state["caption"] = "upside down"
rot_seq([(0, I), (1, E("x", 180))], 1.5); step(int(1.2 / DT), hold_ch)
state["caption"] = "nose down"; rot_seq([(0, E("x", 180)), (1, E("y", 90))], 1.5); step(int(0.8 / DT), hold_ch)
state["caption"] = "nose up, then on its side"
rot_seq([(0, E("y", 90)), (0.5, E("y", -90)), (1, E("x", 90))], 2.5); step(int(0.8 / DT), hold_ch)
rot_seq([(0, E("x", 90)), (1, I)], 1.2); step(int(0.5 / DT), hold_ch)

def shake(dur, amp, freq, rot_deg, rot_freq, label):
    t0 = T[0]; ph = np.array([0.0, 1.3, 2.6])
    def c(t):
        u = t - t0; env = minjerk(u / 0.4) * minjerk((dur - u) / 0.4)
        off = env * amp * np.sin(2 * np.pi * freq * u + ph) * np.array([1.0, 1.0, 0.8])
        q = Rot.from_euler("xyz", env * np.radians(rot_deg) * np.sin(2 * np.pi * rot_freq * u + ph)).as_quat()
        H["chassis"].move(d, P_UP + off, np.r_[q[3], q[:3]])
    state["caption"] = label; step(int(dur / DT), c)
    CH[0], CH[1] = P_UP.copy(), np.array([1.0, 0, 0, 0]); step(int(0.4 / DT), hold_ch)
state["phase"] = "3. 흔들기 / Shake"
a1 = 0.012 * (2 * np.pi * 4) ** 2 / 9.81; a2 = 0.015 * (2 * np.pi * 6) ** 2 / 9.81
shake(3.0, 0.012, 4.0, 12, 2.5, f"hand shake: 12 mm @ 4 Hz (peak {a1:.1f} g) + 12 deg wobble")
shake(3.0, 0.015, 6.0, 20, 3.0, f"vigorous: 15 mm @ 6 Hz (peak {a2:.1f} g) + 20 deg wobble")
step(int(1.0 / DT), hold_ch)
shake_rows = [r for r in log if r["phase"].startswith(("2", "3")) and "dev" in r]
fs = {"max_part_shift_mm": {u: round(max(r["dev"][u][0] for r in shake_rows), 3) for u in UNITS[1:]},
      "max_part_rotation_deg": {u: round(max(r["dev"][u][1] for r in shake_rows), 3) for u in UNITS[1:]},
      "final_part_shift_mm": {u: round(v[0], 3) for u, v in part_dev(baseline["rel"]).items()},
      "max_bolt_backoff_deg": {b: round(max(abs(r["bolt_backoff_deg"][b]) for r in shake_rows), 3) for b in BOLTS},
      "final_bolt_slide_change_mm": {b: round(float((d.qpos[S[SOCK_OF[b]].qs] - baseline["slide"][b]) * 1000), 4) for b in BOLTS},
      "bolts_still_in_their_posts": all(S[SOCK_OF[b]].bolt == b and S[SOCK_OF[b]].engaged for b in BOLTS),
      "shake_peak_accel_g": [round(a1, 2), round(a2, 2)], "clamp_force_N_after": {b: round(S[SOCK_OF[b]].axial, 2) for b in BOLTS}}
summary["flip_shake"] = fs

# ---------------- 3. wheels ----------------
state.update(phase="4. 바퀴 / Wheels", caption="one wheel is spun by a torque pulse while the car is held up")
if VIDEO: cam.target(lookat=P_UP + [0.10, 0.05, 0], distance=0.5, azimuth=110, elevation=-10)
t0 = T[0]; wv = WV["wheel_fl"]
def pulse(t):
    d.qfrc_applied[wv] = 0.002 if t - t0 < 0.15 else 0.0; hold_ch()
step(int(0.15 / DT), pulse); d.qfrc_applied[wv] = 0.0
w_peak = float(d.qvel[wv] / (2 * np.pi)); t_spin = T[0]; coast = None
while T[0] - t_spin < 8.0:
    step(20, hold_ch)
    if abs(d.qvel[wv]) < 0.05 * 2 * np.pi:
        coast = T[0] - t_spin; break
summary["free_wheel"] = {"peak_rev_s": round(w_peak, 2), "coast_time_s_to_0.05rev_s": round(coast if coast else T[0] - t_spin, 2)}
state["caption"] = "back on the floor"
if VIDEO: cam.target(lookat=[0.25, 0, 0.05], distance=1.3, azimuth=110, elevation=-18)
start = np.array([0.0, 0.0, 0.03])
move("chassis", [(start, np.eye(3), 1.5)]); CH[0] = start.copy()
pre_drop = {u: rel_pose(m, d, "chassis", u) for u in UNITS}
state.update(phase="5. 낙하 / Drop", caption="the hand lets go 3 cm above the floor")
H["chassis"].release(d); HOLD[0] = False
step(int(1.5 / DT))
dd = part_dev(pre_drop)
summary["drop"] = {"part_shift_after_drop_mm": {u: round(v[0], 3) for u, v in dd.items()},
                   "part_rot_after_drop_deg": {u: round(v[1], 3) for u, v in dd.items()},
                   "chassis_height_m": round(float(d.xpos[BID["chassis"]][2]), 5),
                   "tilt_deg": round(float(np.degrees(np.arccos(np.clip(d.xmat[BID["chassis"]].reshape(3, 3)[2, 2], -1, 1)))), 3)}
state.update(phase="6. 주행 / Rolling", caption="pushed forward with 0.5 N for 1 s, then coasting")
x0 = float(d.xpos[BID["chassis"]][0]); q0 = {w: float(d.qpos[WQ[w]]) for w in WHEELS}; t0 = T[0]
def push(t):
    d.xfrc_applied[BID["chassis"]][:3] = [0.5, 0, 0] if t - t0 < 1.0 else [0, 0, 0]
step(int(1.0 / DT), push); d.xfrc_applied[BID["chassis"]][:] = 0
v_end = float(d.cvel[BID["chassis"]][3])
mujoco.mj_forward(m, d)
vx_push = float((d.xpos[BID["chassis"]][0] - x0))
step(int(1.5 / DT))
dx = float(d.xpos[BID["chassis"]][0] - x0); ang = {w: float(d.qpos[WQ[w]] - q0[w]) for w in WHEELS}
total_mass = float(sum(m.body_mass))
summary["rolling"] = {"distance_m_after_2.5s": round(dx, 4), "distance_m_during_push": round(vx_push, 4),
                      "wheel_turns": {w: round(a / (2 * np.pi), 3) for w, a in ang.items()},
                      "slip_ratio": {w: round(abs(a * RW - dx) / max(abs(dx), 1e-6), 4) for w, a in ang.items()},
                      "sideways_drift_mm": round(float(d.xpos[BID["chassis"]][1] * 1000), 2),
                      "still_moving_m_s": round(float(np.linalg.norm(d.cvel[BID["chassis"]][3:])), 4)}
summary["rolling"]["part_shift_mm"] = {u: round(v[0], 3) for u, v in part_dev(baseline["rel"]).items()}

warn = int(sum(w.number for w in d.warning))
summary["sim"] = {"timestep_s": DT, "sim_time_s": round(T[0], 2), "wall_time_s": round(time.time() - wall, 1), "warnings": warn,
                  "mujoco": mujoco.__version__}
lp = summary["loose_parts"]; ro = summary["rolling"]
checks = {"parts_not_attached_before_assembly": lp["sockets_empty"] and all(v < 1.0 for v in lp["moved_mm_when_body_lifted"].values()),
          "bolts_captured_on_insertion": all(cap.values()),
          "drill_seats_every_bolt": all(v["seat_gap_mm"] < 0.6 and v["turns_total"] > 0.5 for v in summary["bolts"].values()),
          "bolts_backoff_under_5deg": all(v < 5 for v in fs["max_bolt_backoff_deg"].values()),
          "bolts_creep_under_0.1mm": all(abs(v) < 0.1 for v in fs["final_bolt_slide_change_mm"].values()),
          "bolts_stay_in": fs["bolts_still_in_their_posts"],
          "parts_within_2mm_2deg": all(v < 2 for v in fs["max_part_shift_mm"].values()) and all(v < 2 for v in fs["max_part_rotation_deg"].values()),
          "parts_settle_within_1mm": all(v < 1 for v in fs["final_part_shift_mm"].values()),
          "wheel_spins_freely": summary["free_wheel"]["peak_rev_s"] > 2 and summary["free_wheel"]["coast_time_s_to_0.05rev_s"] > 1.0,
          "rolls_on_its_wheels": ro["distance_m_after_2.5s"] > 0.3 and all(v < 0.03 for v in ro["slip_ratio"].values()),
          "intact_after_drop_and_roll": all(v < 1 for v in summary["drop"]["part_shift_after_drop_mm"].values()) and all(v < 1 for v in ro["part_shift_mm"].values()),
          "no_warnings": warn == 0}
summary["timeline"] = timeline
summary["checks"] = checks; summary["pass"] = bool(all(checks.values()))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(summary, open(os.path.join(HERE, "results", "roadster.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
if VIDEO:
    frames.close()
