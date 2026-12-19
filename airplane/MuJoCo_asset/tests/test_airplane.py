"""Airplane asset test: everything starts loose on a table; assemble with two bolts and the drill in the order of the
real assembly; flip, shake, drop.

  0. the fuselage (with propeller), the lower wing + landing gear unit, the upper wing and two bolts lie apart on the
     table.  The fuselage is lifted: nothing else may move (the parts are not attached to each other).
  assembly.  Hands are mocap welds (hold_<body>); bolts are tightened by the drill model (drill.xml): it is held on the
  bolt head, its trigger is pressed, the motor turns the bit (about 2.4 rev/s) until the clutch ratchets.
  1. the fuselage is held upside down; the lower wing + landing gear unit goes onto its belly (the landing-gear post
     goes into the fuselage); bolt_1 goes into the rear hole of the belly, from above, and is driven
  2. the airplane is turned right side up (the lower wing unit is held by bolt_1 alone)
  3. the upper wing comes down; its hole is lined up with the landing-gear post; bolt_2 goes in from above (upper wing ->
     fuselage -> landing-gear post) and is driven.  The second hole on top, behind the wing, is not used.
  4-5. all hands released except the jig on the fuselage: flip (upside down, nose down, nose up, wing down) and shake
     (0.8 g and 2.2 g with 12-20 deg wobble).
  6. propeller: fixed by its bolt in a Y (two blades up, one straight down, as on the real model); a finger-like
     twist (0.02 N m for 0.5 s) must not turn it.
  7. the jig lets go 3 cm above the table.

Pass: parts separate before assembly; after step 1 the rear bolt alone keeps the lower wing unit within 1 mm / 1 deg
of its place (upside down and right side up); every bolt is captured, threads in and seats under the drill; bolts back off
< 5 deg and creep < 0.1 mm; parts stay within 2 mm / 2 deg of their assembled pose (and settle back within 1 mm); the
propeller sits within 1 deg of the Y and never turns by more than 0.5 deg; no MuJoCo warnings.

usage: python test_airplane.py [--video]     -> results/airplane.json (+ videos/airplane.mp4)
"""
import os, sys, json, time
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COMMON = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "common_parts", "MuJoCo_asset")
sys.path.insert(0, ROOT); sys.path.insert(0, COMMON); sys.path.insert(0, os.path.join(COMMON, "tests"))
from airplane_lib import Sockets, Hand, rel_pose, INFO
from drill_lib import DrillController

VIDEO = "--video" in sys.argv
UNITS = ["fuselage", "lower_wing", "upper_wing"]
PLAN = [("bolt_1", "socket_lower_wing"), ("bolt_2", "socket_upper_wing")]
BOLTS = [b for b, _ in PLAN]
SOCK_OF = dict(PLAN)


def build():
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "airplane.xml"))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], pos=[0, 0, -0.75], rgba=[0.78, 0.78, 0.78, 1])
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.45, 0.02], pos=[0.05, 0, -0.02],
                rgba=[0.62, 0.5, 0.38, 1], friction=[0.6, 0.01, 0.0005])
    wb.add_light(pos=[0.6, -0.8, 1.4], dir=[-0.4, 0.6, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    dspec = mujoco.MjSpec.from_file(os.path.join(COMMON, "drill.xml"))
    fr = wb.add_frame(pos=[0.36, 0.22, 0.05], quat=[0.5, 0.5, 0.5, 0.5])
    fr.attach_body(dspec.body("drill"), "drill/", "")
    wb.add_body(name="drill_hand", mocap=True, pos=[0.36, 0.22, 0.05], quat=[0.5, 0.5, 0.5, 0.5])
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
PROPB = m.body("propeller").id
Y_DEG = np.array(INFO["propeller"]["blade_angles_deg"])
BID = {b: m.body(b).id for b in UNITS + BOLTS}
mujoco.mj_forward(m, d)
TIP_LOCAL = d.xmat[DRILL].reshape(3, 3).T @ (d.site_xpos[TIP] - d.xpos[DRILL])
P0 = np.array([0.0, 0.0, 0.36])
REL = {u: (np.array(p), Rot.from_quat(np.r_[q[1:], q[0]]).as_matrix()) for u, (p, q) in INFO["assembled_pose_in_fuselage_frame"].items()}
REL["fuselage"] = (np.zeros(3), np.eye(3))
FUS = [P0.copy(), np.array([1.0, 0, 0, 0])]

# ---------------- logging / video ----------------
T = [0.0]; log = []; state = {"phase": "", "caption": ""}; baseline = {}; trigger = [False]
if VIDEO:
    from render_util import VideoWriter, Overlay, CamRig
    frames = VideoWriter(os.path.join(HERE, "videos", "airplane.mp4"), fps=30)
    renderer = mujoco.Renderer(m, 720, 1280); cam = CamRig(lookat=[0.05, 0, 0.05], distance=1.0, azimuth=140, elevation=-30); ov = Overlay()

def minjerk(s):
    s = np.clip(s, 0, 1); return s ** 3 * (10 - 15 * s + 6 * s * s)

def wxyz(R):
    q = Rot.from_matrix(R).as_quat(); return np.r_[q[3], q[:3]]

def part_dev(ref):
    out = {}
    for u in ("lower_wing", "upper_wing"):
        r, R = rel_pose(m, d, "fuselage", u); r0, R0 = ref[u]
        out[u] = (float(np.linalg.norm(r - r0) * 1000), float(np.degrees(np.linalg.norm(Rot.from_matrix(R0.T @ R).as_rotvec()))))
    return out

_pg = [g for g in range(m.ngeom) if m.geom_bodyid[g] == PROPB and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] != 3][0]
_pv = m.mesh_vert[m.mesh_vertadr[m.geom_dataid[_pg]]:m.mesh_vertadr[m.geom_dataid[_pg]] + m.mesh_vertnum[m.geom_dataid[_pg]]]
def prop_blades():
    """Blade directions seen from the front, around the nose axis, from fuselage +y towards +z (deg)."""
    Rf = d.xmat[BID["fuselage"]].reshape(3, 3); pf = d.xpos[BID["fuselage"]]
    L = ((d.geom_xpos[_pg] + _pv @ d.geom_xmat[_pg].reshape(3, 3).T) - pf) @ Rf
    c = (d.xpos[PROPB] - pf) @ Rf; yz = L[:, 1:] - c[1:]; r = np.linalg.norm(yz, axis=1)
    far = yz[r > 0.85 * r.max()]; ph = np.degrees(np.angle(np.exp(3j * np.arctan2(far[:, 1], far[:, 0])).mean())) / 3
    return np.array(sorted(((ph + k * 120 + 180) % 360 - 180 for k in range(3)), key=lambda a: (a - 30) % 360))

def prop_turn():
    """How far the propeller has turned from the Y (deg, smallest)."""
    b = prop_blades(); return float(np.max(np.abs((b - Y_DEG + 180) % 360 - 180)))

def turns(b):
    return float(-d.qpos[S[SOCK_OF[b]].qh] / (2 * np.pi))

timeline = []          # [time, phase, caption] whenever the caption changes
def record():
    if not timeline or timeline[-1][1:] != [state["phase"], state["caption"]]:
        timeline.append([round(T[0], 2), state["phase"], state["caption"]])
    row = {"t": round(T[0], 3), "phase": state["phase"], "prop_turn_deg": round(prop_turn(), 3)}
    if baseline:
        row["dev"] = {u: [round(v[0], 4), round(v[1], 4)] for u, v in part_dev(baseline["rel"]).items()}
        row["bolt_backoff_deg"] = {b: round(float(np.degrees(d.qpos[S[SOCK_OF[b]].qh] - baseline["hinge"][b])), 4) for b in BOLTS}
    log.append(row)
    if VIDEO:
        cam.update(); renderer.update_scene(d, cam.cam); img = renderer.render()
        lines = [state["caption"]]
        if "dev" in row:
            lines.append(f"max part shift {max(v[0] for v in row['dev'].values()):.3f} mm   "
                         f"max bolt back-off {max(abs(v) for v in row['bolt_backoff_deg'].values()):.2f} deg   "
                         f"propeller off its Y {row['prop_turn_deg']:.2f} deg")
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

def hold_fus(t=None):
    H["fuselage"].move(d, *FUS)

def target(u):
    """World pose of unit u in its assembled place on the fuselage jig pose."""
    Rf = Rot.from_quat(np.r_[FUS[1][1:], FUS[1][0]]).as_matrix(); r, R = REL[u]
    return FUS[0] + Rf @ r, Rf @ R

def move(name, waypoints, also=None):
    """Move the hand of `name` through [(pos, R, duration)] from its current mocap pose."""
    h = H[name]
    for pos, R, dur in waypoints:
        p0, q0 = d.mocap_pos[h.mid].copy(), d.mocap_quat[h.mid].copy(); t0 = T[0]
        sl = Slerp([0, 1], Rot.from_quat([np.r_[q0[1:], q0[0]], Rot.from_matrix(R).as_quat()]))
        def c(t):
            s = minjerk((t - t0) / dur); q = sl(s).as_quat()
            h.move(d, p0 + (np.asarray(pos) - p0) * s, np.r_[q[3], q[:3]]); hold_fus()
            if also: also(t)
        step(int(dur / DT), c)

# ---------------- drill handling ----------------
def drill_pose(tip, bit_dir, handle_dir):
    x = bit_dir / np.linalg.norm(bit_dir); z = -np.asarray(handle_dir, float); z = z - (z @ x) * x; z /= np.linalg.norm(z)
    R = np.stack([x, np.cross(z, x), z], axis=1)
    return tip - R @ TIP_LOCAL, R

def drill_to(tip, bit_dir, handle_dir, dur, also=None):
    pos, R = drill_pose(np.asarray(tip, float), np.asarray(bit_dir, float), handle_dir)
    p0, q0 = d.mocap_pos[DH].copy(), d.mocap_quat[DH].copy(); t0 = T[0]
    sl = Slerp([0, 1], Rot.from_quat([np.r_[q0[1:], q0[0]], Rot.from_matrix(R).as_quat()]))
    def c(t):
        s = minjerk((t - t0) / dur); q = sl(s).as_quat()
        d.mocap_pos[DH], d.mocap_quat[DH] = p0 + (pos - p0) * s, np.r_[q[3], q[:3]]; hold_fus()
        if also: also(t)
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

def drive(bolt, handle_dir, caption, bolt_hand_until_contact=False, let_go=None):
    """Bring the drill to the bolt head, press, pull the trigger until the clutch ratchets on the seated bolt."""
    so = S[SOCK_OF[bolt]]; state["caption"] = caption
    b = BID[bolt]; z = d.xmat[b].reshape(3, 3)[:, 2].copy(); head = d.xpos[b] + z * 0.0152
    keep = (lambda t: None)
    drill_to(head + z * 0.20 + np.asarray(handle_dir) * 0.0, -z, handle_dir, 1.2)
    drill_to(d.xpos[b] + d.xmat[b].reshape(3, 3)[:, 2] * 0.019, -z, handle_dir, 0.8)
    FIRM[0] = True
    t0 = T[0]; trigger[0] = True; slip_t = None; contact_t = None; s_start = float(d.qpos[so.qs]); th0 = float(d.qpos[so.qh])
    peak_push = 0.0
    log = []
    while True:
        def c(t):
            press(bolt, handle_dir); hold_fus()
        step(10, c)
        log.append((T[0], float(d.qpos[so.qs]), float(d.qpos[so.qh]), bool(so.engaged), bool(DC.slipping), DC.motor_phase, DC.speed(d)))
        depth = float((d.site_xpos[TIP] - (d.xpos[b] + d.xmat[b].reshape(3, 3)[:, 2] * 0.0017)) @ d.xmat[b].reshape(3, 3)[:, 2])
        if bolt_hand_until_contact and contact_t is None and depth < 0.0125:
            contact_t = T[0]; H[bolt].release(d)
        if let_go and so.engaged and d.qpos[so.qs] < 0.0015:     # the bolt head is about to touch: the hand lets the bolt pull the stack together
            for u in ([let_go] if isinstance(let_go, str) else let_go): H[u].release(d)
            let_go = None
        if DC.slipping and so.engaged and d.qpos[so.qs] < 0.0006:
            slip_t = slip_t or T[0]
        else:
            slip_t = None
        if slip_t and T[0] - slip_t > 0.65:      # the real drill is held about 0.5-0.8 s after the bolt seats
            break
        if T[0] - t0 > 16:
            raise RuntimeError(f"{bolt} did not seat: s={d.qpos[so.qs]*1000:.2f} mm engaged={so.engaged} bolt={so.bolt} depth={depth*1000:.2f} mm")
    trigger[0] = False
    res = {"socket": so.name, "turns_total": round((th0 - float(d.qpos[so.qh])) / (2 * np.pi), 2), "time_s": round(T[0] - t0, 2),
           "travel_mm": round((s_start - float(d.qpos[so.qs])) * 1000, 2), "seat_gap_mm": round(float(d.qpos[so.qs]) * 1000, 3),
           "clamp_force_N": round(so.axial, 2)}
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
    step(int(0.3 / DT), lambda t: (press(bolt, handle_dir, lead=0.0), hold_fus()))
    b_pos = d.xpos[b].copy(); zz = d.xmat[b].reshape(3, 3)[:, 2].copy()
    drill_to(b_pos + zz * 0.10, -zz, handle_dir, 0.8)
    res["clamp_force_N"] = round(so.axial, 2)             # with the drill gone: what the thread keeps
    return res

def insert_bolt(bolt, via, hold_after=False):
    """Pick the bolt from the table and push it into its hole until the socket captures it."""
    so = S[SOCK_OF[bolt]]; h = H[bolt]; h.grab(d)
    o, R = so.frame(d)
    Rb = R                                             # bolt z = hole axis (out of the hole)
    move(bolt, [(d.xpos[BID[bolt]] + [0, 0, 0.10], d.xmat[BID[bolt]].reshape(3, 3), 0.6)] + [(p, Rb, t_) for p, t_ in via] +
               [(o + R[:, 2] * 0.060, Rb, 0.9), (o + R[:, 2] * (so.s_cap - 0.002), Rb, 0.7)])
    step(int(0.15 / DT), hold_fus)
    ok = so.bolt == bolt
    if not hold_after:
        h.release(d); step(int(0.4 / DT), hold_fus)
    return ok

summary = {"bolts": {}}; wall = time.time()
# ---------------- 0. loose parts on the table ----------------
state.update(phase="0. 책상 위 부품 / Loose parts", caption="fuselage, lower wing + landing gear, upper wing and two bolts lie apart")
step(int(1.0 / DT))
rest = {b: d.xpos[i].copy() for b, i in BID.items()}
settle_speed = float(np.abs(d.qvel).max())
H["fuselage"].grab(d)
state["caption"] = "lifting the fuselage: nothing else moves"
move("fuselage", [(P0, np.eye(3), 1.5)])
moved = {b: round(float(np.linalg.norm(d.xpos[i] - rest[b]) * 1000), 3) for b, i in BID.items() if b != "fuselage"}
summary["loose_parts"] = {"moved_mm_when_fuselage_lifted": moved, "max_speed_at_rest": round(settle_speed, 5),
                          "sockets_empty": all(s.bolt is None for s in S)}

# ---------------- 1. upside down: lower wing unit and the rear bolt ----------------
I = Rot.identity(); E = lambda ax, a: Rot.from_euler(ax, a, degrees=True)
def rot_seq(keys, dur):
    t0 = T[0]
    def c(t):
        s = (t - t0) / dur
        for (s0, R0), (s1, R1) in zip(keys[:-1], keys[1:]):
            if s <= s1:
                R = Slerp([0, 1], Rot.concatenate([R0, R1]))(minjerk((s - s0) / (s1 - s0))); break
        else:
            R = keys[-1][1]
        q = R.as_quat(); FUS[1] = np.r_[q[3], q[:3]]; hold_fus()
    step(int(dur / DT), c)
UP = np.array([0.0, 0, 1])
state.update(phase="1. 뒤집어서 아래 바퀴 + 뒷 볼트 / Upside down: lower wing, rear bolt", caption="the fuselage is turned upside down")
if VIDEO: cam.target(lookat=P0, distance=0.8, azimuth=140, elevation=-20)
grab_drill(); drill_to([0.36, 0.22, 0.30], [0, 0, -1], [0, 1, 0], 1.0)
rot_seq([(0, I), (1, E("x", 180))], 1.5)
step(int(0.3 / DT), hold_fus)
state["caption"] = "the lower wing + landing gear goes onto the belly; its post goes into the fuselage"
if VIDEO: cam.target(lookat=P0 + [0, -0.03, 0.06], distance=0.85, azimuth=150, elevation=-25)
H["lower_wing"].grab(d)
p, R = target("lower_wing")
move("lower_wing", [(d.xpos[BID["lower_wing"]] + [0, 0, 0.12], R, 1.0), (p + UP * 0.15, R, 1.2), (p, R, 1.0)])
step(int(0.2 / DT), hold_fus)
if VIDEO: cam.target(lookat=P0 + [-0.04, 0, 0.06], distance=0.6, azimuth=150, elevation=-35)
state["caption"] = "bolt_1 from above into the rear hole of the belly"
cap = {}
cap["bolt_1"] = insert_bolt("bolt_1", [([0.16, -0.10, 0.62], 0.8), ([-0.05, 0.0, 0.62], 0.8)])
# the hand keeps the lower wing unit pressed into place until the bolt is tight: let go earlier, the unit (its landing
# gear sticks up off the bolt's axis) tips by a few degrees before the head seats and is clamped crooked
summary["bolts"]["bolt_1"] = drive("bolt_1", [0, 1, 0], "drill: bolt_1 clamps the lower wing unit to the fuselage")
drill_to([0.30, 0.25, 0.55], [0, 0, -1], [0, 1, 0], 1.0)
H["lower_wing"].release(d)
step(int(0.5 / DT), hold_fus)
def lw_dev():
    v = part_dev(REL)["lower_wing"]; return {"shift_mm": round(v[0], 3), "rot_deg": round(v[1], 3), "clamp_N": round(S["socket_lower_wing"].axial, 2)}
summary["lower_wing_on_bolt_1_alone"] = {"upside_down": lw_dev()}

# ---------------- 2. right side up ----------------
state.update(phase="2. 바로 세우기 / Right side up", caption="turned right side up: bolt_1 alone holds the lower wing unit")
if VIDEO: cam.target(lookat=P0 + [0, 0, -0.02], distance=0.55, azimuth=140, elevation=-12)
rot_seq([(0, E("x", 180)), (1, I)], 1.8)
step(int(0.8 / DT), hold_fus)
summary["lower_wing_on_bolt_1_alone"]["right_side_up"] = lw_dev()

# ---------------- 3. upper wing and the top bolt ----------------
state.update(phase="3. 윗날개 + 위 볼트 / Upper wing, top bolt", caption="upper wing comes down")
if VIDEO: cam.target(lookat=P0 + [0, 0.05, 0.04], distance=0.95, azimuth=150, elevation=-18)
H["upper_wing"].grab(d)
p, R = target("upper_wing")
move("upper_wing", [(d.xpos[BID["upper_wing"]] + [0, 0, 0.12], R, 1.0), (p + [0, 0, 0.15], R, 1.2), (p, R, 1.0)])
step(int(0.2 / DT), hold_fus)
H["upper_wing"].release(d); step(int(0.3 / DT), hold_fus)      # the upper wing rests in its saddle
if VIDEO: cam.target(lookat=P0 + [-0.03, 0, 0.05], distance=0.6, azimuth=150, elevation=-35)
state["caption"] = "bolt_2 from above: upper wing -> fuselage -> landing-gear post"
# as by hand: line the upper wing's hole up with the landing-gear post below and hold it there until bolt_2 has pulled
# the stack together.  The hole leaves only 0.45 mm around the shank; resting freely in its saddle (or placed by the
# fuselage alone) it sits 0.5-2 mm off the post's axis, and the shank would catch in it.
BORE_UW = [g for g in range(m.ngeom) if m.geom(g).name.startswith("bore_socket_upper_wing_")]
def bore_offset():
    """Centre of the upper wing's hole relative to the post's axis (socket frame x, y), m."""
    o, R = S["socket_upper_wing"].frame(d)
    return np.array([R.T @ (d.geom_xpos[g] - o) for g in BORE_UW])[:, :2].mean(0), R
H["upper_wing"].grab(d); p, R = target("upper_wing"); move("upper_wing", [(p, R, 0.5)])
for _ in range(3):
    c, Rs = bore_offset(); p = d.mocap_pos[H["upper_wing"].mid] - Rs[:, :2] @ c
    move("upper_wing", [(p, R, 0.3)])
summary["upper_wing_hole_off_post_axis_mm"] = round(float(np.linalg.norm(bore_offset()[0]) * 1000), 3)
cap["bolt_2"] = insert_bolt("bolt_2", [([0.16, -0.05, 0.62], 0.8), ([0.0, 0.0, 0.62], 0.8)])
summary["bolts"]["bolt_2"] = drive("bolt_2", [0, 1, 0], "drill: bolt_2 goes through the upper wing and fuselage into the landing-gear post", let_go="upper_wing")
summary["captured_on_insertion"] = cap
# drill back on the table side, let go of it
drill_to([0.36, 0.22, 0.30], [0, 0, -1], [0, 1, 0], 1.2)
state["caption"] = "hands released: only the two bolts hold the units together"
if VIDEO: cam.target(lookat=P0, distance=0.85, azimuth=135, elevation=-20)
step(int(1.0 / DT), hold_fus)
baseline["rel"] = {u: rel_pose(m, d, "fuselage", u) for u in UNITS}
baseline["hinge"] = {b: float(d.qpos[S[SOCK_OF[b]].qh]) for b in BOLTS}
baseline["slide"] = {b: float(d.qpos[S[SOCK_OF[b]].qs]) for b in BOLTS}
summary["assembled_vs_reference_pose"] = {u: {"shift_mm": round(v[0], 3), "rot_deg": round(v[1], 3)} for u, v in part_dev(REL).items()}

# ---------------- 4-5. flip and shake ----------------
state.update(phase="4. 뒤집기 시험 / Flip test", caption="upside down")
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
state["phase"] = "5. 흔들기 시험 / Shake test"
if VIDEO: cam.target(lookat=P0, distance=0.9, azimuth=120, elevation=-18)
a1 = 0.012 * (2 * np.pi * 4) ** 2 / 9.81; a2 = 0.015 * (2 * np.pi * 6) ** 2 / 9.81
shake(3.0, 0.012, 4.0, 12, 2.5, f"hand shake: 12 mm @ 4 Hz (peak {a1:.1f} g) + 12 deg wobble")
shake(3.0, 0.015, 6.0, 20, 3.0, f"vigorous: 15 mm @ 6 Hz (peak {a2:.1f} g) + 20 deg wobble")
step(int(1.0 / DT), hold_fus)
shake_rows = [r for r in log if r["phase"].startswith(("4", "5"))]
fs = {"max_part_shift_mm": {u: round(max(r["dev"][u][0] for r in shake_rows), 3) for u in ("lower_wing", "upper_wing")},
      "max_part_rotation_deg": {u: round(max(r["dev"][u][1] for r in shake_rows), 3) for u in ("lower_wing", "upper_wing")},
      "final_part_shift_mm": {u: round(v[0], 3) for u, v in part_dev(baseline["rel"]).items()},
      "max_bolt_backoff_deg": {b: round(max(abs(r["bolt_backoff_deg"][b]) for r in shake_rows), 3) for b in BOLTS},
      "final_bolt_slide_change_mm": {b: round(float((d.qpos[S[SOCK_OF[b]].qs] - baseline["slide"][b]) * 1000), 4) for b in BOLTS},
      "bolts_still_in_their_holes": all(S[SOCK_OF[b]].bolt == b and S[SOCK_OF[b]].engaged for b in BOLTS),
      "max_propeller_turn_from_Y_deg": round(max(r["prop_turn_deg"] for r in shake_rows), 4),
      "shake_peak_accel_g": [round(a1, 2), round(a2, 2)], "clamp_force_N_after": {b: round(S[SOCK_OF[b]].axial, 2) for b in BOLTS}}
summary["flip_shake"] = fs

# ---------------- 6. propeller: fixed in its Y ----------------
state.update(phase="6. 프로펠러 / Propeller", caption="a finger twists a blade (0.02 N m): the propeller stays in its Y")
if VIDEO: cam.target(lookat=P0 + [0.05, 0, 0], distance=0.45, azimuth=200, elevation=-12)
blades0 = prop_blades(); t0 = T[0]; twist = 0.0
ax = d.xmat[PROPB].reshape(3, 3)[:, 2].copy()
def push(t):
    d.xfrc_applied[PROPB, 3:] = (0.02 if t - t0 < 0.5 else 0.0) * d.xmat[PROPB].reshape(3, 3)[:, 2]
    hold_fus(t)
while T[0] - t0 < 1.0:
    step(20, push); twist = max(twist, prop_turn())
d.xfrc_applied[PROPB] = 0
summary["propeller"] = {"blade_angles_deg": [round(float(x), 2) for x in blades0], "target_Y_deg": Y_DEG.tolist(),
                        "max_turn_under_0.02Nm_twist_deg": round(twist, 4)}

# ---------------- 7. drop on the table ----------------
state.update(phase="7. 낙하 / Drop", caption="the jig lets go 3 cm above the table")
if VIDEO: cam.target(lookat=[0, 0, 0.10], distance=0.7, azimuth=140, elevation=-15)
t0 = T[0]; tgt = np.array([0, 0, 0.112 + 0.03]); start = FUS[0].copy()
def lower(t):
    s = minjerk((t - t0) / 1.5); FUS[0] = start + (tgt - start) * s; hold_fus(t)
step(int(1.6 / DT), lower)
pre_drop = {u: rel_pose(m, d, "fuselage", u) for u in UNITS}
H["fuselage"].release(d)
step(int(2.0 / DT))
dd = part_dev(pre_drop)
summary["drop"] = {"part_shift_after_drop_mm": {u: round(v[0], 3) for u, v in dd.items()},
                   "part_rot_after_drop_deg": {u: round(v[1], 3) for u, v in dd.items()},
                   "fuselage_pitch_on_table_deg": round(float(np.degrees(np.arcsin(-d.xmat[BID['fuselage']].reshape(3, 3)[2, 0]))), 2),
                   "fuselage_height_m": round(float(d.xpos[BID["fuselage"]][2]), 4)}

warn = int(sum(w.number for w in d.warning))
summary["sim"] = {"timestep_s": DT, "sim_time_s": round(T[0], 2), "wall_time_s": round(time.time() - wall, 1), "warnings": warn,
                  "mujoco": mujoco.__version__}
lp = summary["loose_parts"]
lw1 = summary["lower_wing_on_bolt_1_alone"]
checks = {"lower_wing_held_by_rear_bolt_alone": bool(all(v["shift_mm"] < 1 and v["rot_deg"] < 1 for v in lw1.values())),
          "parts_not_attached_before_assembly": lp["sockets_empty"] and all(v < 1.0 for v in lp["moved_mm_when_fuselage_lifted"].values()),
          "bolts_captured_on_insertion": all(cap.values()),
          "drill_seats_every_bolt": all(v["seat_gap_mm"] < 0.6 and v["turns_total"] > 0.5 for v in summary["bolts"].values()),
          "bolts_backoff_under_5deg": all(v < 5 for v in fs["max_bolt_backoff_deg"].values()),
          "bolts_creep_under_0.1mm": all(abs(v) < 0.1 for v in fs["final_bolt_slide_change_mm"].values()),
          "bolts_stay_in": fs["bolts_still_in_their_holes"],
          "parts_within_2mm_2deg": all(v < 2 for v in fs["max_part_shift_mm"].values()) and all(v < 2 for v in fs["max_part_rotation_deg"].values()),
          "parts_settle_within_1mm": all(v < 1 for v in fs["final_part_shift_mm"].values()),
          "propeller_in_its_Y": bool(max(abs((a - b + 180) % 360 - 180) for a, b in zip(summary["propeller"]["blade_angles_deg"], Y_DEG)) < 1.0),
          "propeller_does_not_turn": bool(summary["propeller"]["max_turn_under_0.02Nm_twist_deg"] < 0.5 and fs["max_propeller_turn_from_Y_deg"] < 0.5),
          "intact_after_drop": all(v < 1 for v in summary["drop"]["part_shift_after_drop_mm"].values()),
          "no_warnings": warn == 0}
summary["timeline"] = timeline
summary["checks"] = checks; summary["pass"] = bool(all(checks.values()))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(summary, open(os.path.join(HERE, "results", "airplane.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
if VIDEO:
    frames.close()
