"""Fast-grasp divergence test for the drill's foam pads (drill.xml) with the PiPER parallel gripper.

The gripper is the PiPER hand only (link6 + the two finger links, same collision boxes, masses and joint armature as the
MuJoCo Menagerie PiPER model), mounted on a wrist driven through a stiff weld to a mocap target, so the test does not depend on arm tuning.  The jaw
end stops and the finger coupling are made rigid (solref 2 ms) like the real geared jaw, so the whole impact goes into
the foam (with MuJoCo's default soft constraints a 40 N push stretches them by centimetres).

Each trial: the drill lies on the table -> the open jaws come down around the two foam pads -> the jaws SLAM shut ->
hold -> fast lift (1.4 g) -> violent shake (3 cm @ 4 Hz = 1.9 g, +-20 deg @ 3 Hz) -> hard stop -> hold.
Closing modes
  - "vel": the fingers are launched at the given speed and driven by a velocity servo with a force cap, so they hit the
           foam at exactly that speed (0.05 ... 3 m/s per finger; the real PiPER jaw is far slower than 0.1 m/s)
  - "pos": the real PiPER gripper servo (kp 2500 N/m, kv 10, +-40 N) given a full-close step command
Repeated slam/open cycles and other timesteps (0.5 / 2 ms) are tested as well.

Divergence checks per trial: all states finite, no MuJoCo warnings, finger-foam penetration < 2 mm, foam cells
within their travel, no energy growth during the final hold (drill kinetic energy relative to the wrist decays),
the drill is not dropped, and it barely moves in the gripper (real foam pads hold the drill steady).

usage: python test_fast_grasp.py [--video]      -> results/fast_grasp.json (+ videos/fast_grasp.mp4)
"""
import os, sys, json, time
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from drill_lib import DrillController

VIDEO = "--video" in sys.argv
GRIP = os.path.join(HERE, "assets", "piper_gripper")


def build(dt=0.001, impratio=None):
    spec = mujoco.MjSpec.from_file(os.path.join(ROOT, "drill.xml"))
    spec.option.timestep = dt
    if impratio is not None:
        spec.option.impratio = impratio
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.80, 0.86, 0.92], rgb2=[0.35, 0.42, 0.50], width=512, height=3072)
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.5, 1.0], dir=[-0.3, 0.5, -1], diffuse=[0.7, 0.7, 0.7], castshadow=True)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.3, 0.02], pos=[0, 0, -0.02],
                rgba=[0.62, 0.5, 0.38, 1], friction=[0.6, 0.01, 0.0005])
    for n in ("link6", "link7", "link8"):
        spec.add_mesh(name=f"g_{n}", file=os.path.join(GRIP, f"{n}.stl"))
    # wrist = PiPER link6 (1.2 kg, gravity-compensated) welded to a mocap target: the weld plays the arm's servo
    # stiffness, and a dynamic wrist is needed so that contact friction sees the jaw velocity (a teleported mocap body
    # would slide out of the grip)
    tgt = wb.add_body(name="wrist_target", mocap=True, pos=[0, 0, 0.5])
    palm = wb.add_body(name="wrist", pos=[0, 0, 0.5], gravcomp=1)
    palm.add_freejoint(name="wrist_free")
    palm.mass, palm.ipos, palm.inertia, palm.explicitinertial = 1.2, [0, 0, 0.03], [0.002, 0.002, 0.001], True
    palm.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="g_link6", quat=[0.707105, 0, 0, 0.707108],
                  contype=0, conaffinity=0, group=2, density=0, rgba=[0.59, 0.59, 0.59, 1])
    palm.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, meshname="g_link6", quat=[0.707105, 0, 0, 0.707108], group=3, density=0)
    palm.add_site(name="tcp", pos=[0, 0, 0.120], size=[0.004] * 3)
    fingers = {"link7": ([1.89468e-08, 1.89469e-08, 0.707108, 0.707105], [0, 0, -1], [0, 0.035], -1,
                         [-0.000277778, -0.0467673, -0.00921029]),
               "link8": ([1.89468e-08, -1.89469e-08, -0.707108, 0.707105], [0, 0, 1], [-0.035, 0], 1,
                         [0.000277817, 0.0467674, -0.0092103])}
    for n, (q, ax, rg, sgn, com) in fingers.items():
        b = palm.add_body(name=n, pos=[0, 0, 0.13503], quat=q, gravcomp=1)
        b.add_joint(name="joint7" if n == "link7" else "joint8", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=rg,
                    armature=0.005, frictionloss=0, limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                    solref_limit=[0.002, 1], solimp_limit=[0.99, 0.999, 0.0005, 0.5, 2])   # hard mechanical end stops
        b.mass, b.ipos, b.inertia, b.explicitinertial = 0.0264823, com, [0.001, 0.001, 0.001], True
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"g_{n}", contype=0, conaffinity=0, group=2, density=0,
                   rgba=[0.59, 0.59, 0.59, 1])
        s = sgn
        b.add_geom(name=f"{n}_pad_a", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.015, 0.0025], pos=[0, s * 0.015, -0.0025], group=3, density=0)
        b.add_geom(name=f"{n}_pad_b", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.015, 0.0025], pos=[0, s * 0.045, -0.0025], group=3, density=0)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1="joint8", name2="joint7", objtype=mujoco.mjtObj.mjOBJ_JOINT, data=[0, -1, 0, 0, 0] + [0] * 7,
                     solref=[0.002, 1], solimp=[0.99, 0.999, 0.0005, 0.5, 2])   # geared jaw coupling (rigid)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="wrist_target", name2="wrist", objtype=mujoco.mjtObj.mjOBJ_BODY,
                      data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], solref=[0.004, 1], solimp=[0.99, 0.999, 0.0005, 0.5, 2])
    a = spec.add_actuator(name="grip_vel", target="joint7", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_velocity(kv=300); a.forcelimited = True; a.forcerange = [-40, 40]
    a = spec.add_actuator(name="grip_pos", target="joint7", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=2500, kv=10); a.forcelimited = True; a.forcerange = [-40, 40]
    cam = wb.add_camera(name="side", pos=[0.0, -0.45, 0.25], xyaxes=[1, 0, 0, 0, 0.5, 0.87])
    return spec.compile()


class Trial:
    def __init__(self, m, settled_state):
        self.m, self.S0 = m, settled_state
        self.d = mujoco.MjData(m)
        m_ = m
        self.dt = m.opt.timestep
        self.drill = DrillController(m)
        self.wrist = m.body_mocapid[m.body("wrist_target").id]
        self.wb = m.body("wrist").id
        self.grip_site = m.site("drill_grip_center").id
        self.wq = m.jnt_qposadr[m.joint("wrist_free").id]; self.wv = m.jnt_dofadr[m.joint("wrist_free").id]
        self.q7, self.q8 = m.jnt_qposadr[m.joint("joint7").id], m.jnt_qposadr[m.joint("joint8").id]
        self.v7, self.v8 = m.jnt_dofadr[m.joint("joint7").id], m.jnt_dofadr[m.joint("joint8").id]
        self.av, self.ap = m.actuator("grip_vel").id, m.actuator("grip_pos").id
        self.bid = m.body("drill").id
        self.fing = {i for i in range(m.ngeom) if m.geom_bodyid[i] in (m.body("link7").id, m.body("link8").id) and m.geom_contype[i]}
        self.foam = {i for i in range(m.ngeom) if m.geom(i).name.startswith(("foam_back_", "foam_front_"))}
        self.drill_bodies = {m.body(n).id for n in [m.body(b).name for b in range(m.nbody)]
                             if n.startswith(("drill", "foam_"))}
        self.drill_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] in self.drill_bodies and m.geom_contype[i]}
        self.fj = [m.joint(n).id for n in [m.joint(j).name for j in range(m.njnt)] if n.endswith("_squash")]
        self.ftravel = {j: -m.jnt_range[j][0] for j in self.fj}
        self.dofs = [m.jnt_dofadr[m.joint("drill_free").id] + k for k in range(6)]
        self.t = 0.0
        self.mx = {}
        self.frames = None

    # ---- helpers
    def contacts(self):
        d = self.d; pen_foam = pen_hard = 0.0; force = 0.0
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = c.geom1, c.geom2
            if g1 in self.fing or g2 in self.fing:
                other = g2 if g1 in self.fing else g1
                if other in self.foam:
                    pen_foam = max(pen_foam, -c.dist)
                    f6 = np.zeros(6); mujoco.mj_contactForce(self.m, d, i, f6); force += f6[0]
                elif other in self.drill_geoms:
                    pen_hard = max(pen_hard, -c.dist)
        return pen_foam, pen_hard, force

    def rel(self):
        d = self.d
        Rw = d.xmat[self.wb].reshape(3, 3)
        Rd = d.xmat[self.bid].reshape(3, 3)
        return Rw.T @ (d.site_xpos[self.grip_site] - d.xpos[self.wb]), Rw.T @ Rd     # slip measured at the grip point

    def rel_kinetic(self):
        """Drill kinetic energy (J), evaluated while the wrist target is still: zero once the drill is at rest in the grip."""
        d, m = self.d, self.m
        v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.bid, v, 0)
        mass = m.body_subtreemass[self.bid]
        I = m.body_inertia[self.bid]
        w = v[:3]; R = d.xmat[self.bid].reshape(3, 3); wl = R.T @ w
        return 0.5 * mass * float(v[3:] @ v[3:]) + 0.5 * float(np.sum(I * wl * wl))

    def bump(self, k, val):
        self.mx[k] = max(self.mx.get(k, -np.inf), val)

    def step(self, n, wrist_fn=None, phase=""):
        m, d = self.m, self.d
        for _ in range(n):
            if wrist_fn:
                p, R = wrist_fn(self.t)
                q = Rot.from_matrix(R).as_quat(); d.mocap_pos[self.wrist] = p; d.mocap_quat[self.wrist] = [q[3], *q[:3]]
            self.drill.apply(d)
            mujoco.mj_step(m, d)
            self.t += self.dt
            if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)) and np.all(np.isfinite(d.qacc))):
                raise FloatingPointError(f"non-finite state at t={self.t:.4f} ({phase})")
            pf, ph, F = self.contacts()
            self.bump("max_pen_foam_mm", pf * 1000); self.bump("max_pen_hard_mm", ph * 1000)
            self.bump("peak_grip_force_N", F)
            self.bump("max_foam_strain", max(-d.qpos[m.jnt_qposadr[j]] / (self.ftravel[j] / 0.70) for j in self.fj))
            self.bump("max_foam_speed_m_s", max(abs(d.qvel[m.jnt_dofadr[j]]) for j in self.fj))
            if phase in ("close", "hold"):
                self.bump("max_finger_speed_m_s", abs(d.qvel[self.v7]))
                if phase == "close" and "impact_speed_m_s" not in self.mx and F > 0:
                    self.mx["impact_speed_m_s"] = abs(d.qvel[self.v7])    # finger speed at the first touch of the foam
            self.bump("max_drill_acc_m_s2", float(np.linalg.norm(d.qacc[self.dofs[:3]])))
            if phase in ("shake", "after"):
                r, R = self.rel(); r0, R0 = self.rel0
                self.bump(f"{phase}_max_shift_mm", float(np.linalg.norm(r - r0) * 1000))
                self.bump(f"{phase}_max_rot_deg", float(np.degrees(np.linalg.norm(Rot.from_matrix(R0.T @ R).as_rotvec()))))
            if phase == "after":
                self.after_ke.append(self.rel_kinetic())
            if self.frames is not None and phase in self.video_phases:
                self.frame_t += self.dt
                if self.frame_t >= self.video_dt.get(phase, 1 / 30) - 1e-12:
                    self.frame_t = 0.0; self.render(phase)

    def render(self, phase):
        from render_util import Overlay
        d = self.d
        self.cam.lookat[:] = 0.5 * (d.site_xpos[self.grip_site] + d.xpos[self.wb])
        self.renderer.update_scene(d, self.cam); img = self.renderer.render()
        pf, ph, F = self.contacts()
        slow = self.video_dt.get(phase, 1 / 30) * 30
        lines = [self.label + (f"   (slow motion 1/{1/slow:.0f})" if slow < 0.99 else ""),
                 f"grip force {F:5.1f} N   finger-foam penetration {pf*1000:4.2f} mm   finger speed {abs(d.qvel[self.v7]):4.2f} m/s",
                 f"trigger {np.degrees(self.drill.trigger(d)):4.1f} deg   motor {'ON' if self.drill.on else 'off'}   "
                 f"spindle {self.drill.speed(d)/(2*np.pi):+.2f} rev/s"]
        self.frames.add(self.ov.draw(img, "빠른 파지 발산 시험 / fast-grasp divergence test", lines, self.t))

    def run(self, mode, speed=None, fmax=40.0, cycles=1, label="", video=None):
        m, d = self.m, self.d
        mujoco.mj_setState(m, d, self.S0, mujoco.mjtState.mjSTATE_INTEGRATION); mujoco.mj_forward(m, d)
        self.drill.reset(); self.label = label; self.after_ke = []
        if video is not None:
            self.frames, self.renderer, self.cam, self.ov = video
            self.video_phases = {"approach", "close", "hold", "lift", "shake", "after"}
            self.video_dt = {"close": 1 / 30 / 20, "approach": 1 / 15}
            self.frame_t = 0.0
        sid = m.site("drill_grip_center").id
        g = d.site_xpos[sid].copy(); R = d.site_xmat[sid].reshape(3, 3).copy()
        wrist_at = lambda tcp: tcp - R @ np.array([0, 0, 0.120])
        open_ = lambda: (d.qpos.__setitem__(self.q7, 0.035), d.qpos.__setitem__(self.q8, -0.035))
        # actuator selection
        if mode == "vel":
            # gain chosen so that the stalled jaw squeezes at the force cap: the fingers fly at exactly `speed`, then hold fmax
            kv = max(300.0, 1.5 * fmax / speed)
            m.actuator_gainprm[self.av, 0] = kv; m.actuator_biasprm[self.av, 2] = -kv
            m.actuator_forcerange[self.av] = [-fmax, fmax]; m.actuator_forcerange[self.ap] = [-1e-9, 1e-9]
        else:
            m.actuator_forcerange[self.ap] = [-fmax, fmax]; m.actuator_forcerange[self.av] = [-1e-9, 1e-9]
        def open_cmd():
            d.ctrl[self.av] = +0.3 if mode == "vel" else 0.0; d.ctrl[self.ap] = 0.035
        pre = g + R @ np.array([0, 0, -0.08])                      # tcp z points into the grasp: back off along -z
        qw = Rot.from_matrix(R).as_quat(); qw = [qw[3], *qw[:3]]
        d.qpos[self.wq:self.wq + 3] = wrist_at(pre); d.qpos[self.wq + 3:self.wq + 7] = qw; d.qvel[self.wv:self.wv + 6] = 0
        d.mocap_pos[self.wrist] = wrist_at(pre); d.mocap_quat[self.wrist] = qw
        open_(); open_cmd(); mujoco.mj_forward(m, d)
        t0 = self.t
        def approach(t):
            s = np.clip((t - t0) / 0.8, 0, 1); s = s * s * (3 - 2 * s)
            return wrist_at(pre + (g - pre) * s), R
        self.step(int(0.9 / self.dt), approach, "approach")
        hold_w = lambda t: (wrist_at(g), R)
        for c in range(cycles):
            # SLAM: launch the fingers at the closing speed
            if mode == "vel":
                d.qvel[self.v7] = -speed; d.qvel[self.v8] = +speed
                d.ctrl[self.av] = -speed
                self.step(int(0.15 / self.dt), hold_w, "close")
            else:
                d.ctrl[self.ap] = 0.0
                self.step(int(0.15 / self.dt), hold_w, "close")
            self.step(int(0.35 / self.dt), hold_w, "hold")
            if c < cycles - 1:
                open_cmd(); self.step(int(0.25 / self.dt), hold_w, "open")
        pf_h, ph_h, _ = self.contacts()
        held = {"pen_foam_mm": float(pf_h * 1000), "pen_hard_mm": float(ph_h * 1000), "trigger_deg": float(np.degrees(self.drill.trigger(d))), "motor_on": bool(self.drill.on),
                "spindle_rev_s": float(self.drill.speed(d) / (2 * np.pi)), "grip_force_N": float(self.contacts()[2]),
                "foam_squeeze_mm_max": float(max(-d.qpos[m.jnt_qposadr[j]] for j in self.fj) * 1000)}
        self.rel0 = self.rel()
        # fast lift 15 cm in 0.25 s (peak 1.4 g)
        t1 = self.t; up = np.array([0, 0, 0.15])
        def lift(t):
            s = np.clip((t - t1) / 0.25, 0, 1); s = s ** 3 * (10 - 15 * s + 6 * s * s)
            return wrist_at(g) + up * s, R
        self.step(int(0.25 / self.dt), lift, "lift")
        # violent shake: 3 cm @ 4 Hz on all axes + 20 deg @ 3 Hz, with 0.2 s ramps, then hard stop
        t2 = self.t; ph = np.array([0.0, 1.3, 2.6]); dur = 1.5
        def shake(t):
            u = t - t2; env = min(1.0, u / 0.2, max(0.0, (dur - u) / 0.2))
            off = env * 0.03 * np.sin(2 * np.pi * 4 * u + ph)
            Rr = Rot.from_rotvec(env * np.radians(20) * np.sin(2 * np.pi * 3 * u + ph)).as_matrix()
            return wrist_at(g) + up + off, Rr @ R
        self.step(int(dur / self.dt), shake, "shake")
        top = lambda t: (wrist_at(g) + up, R)
        self.step(int(1.0 / self.dt), top, "after")
        ke = np.array(self.after_ke); n = len(ke)
        r, Rf = self.rel(); r0, R0 = self.rel0
        out = {"label": label, "mode": mode, "closing_speed_m_s": speed, "force_cap_N": fmax, "cycles": cycles,
               "timestep_s": self.dt, **{k: round(float(v), 4) for k, v in self.mx.items()}, "held": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in held.items()},
               "final_shift_mm": round(float(np.linalg.norm(r - r0) * 1000), 3),
               "final_rot_deg": round(float(np.degrees(np.linalg.norm(Rot.from_matrix(R0.T @ Rf).as_rotvec()))), 3),
               "ke_rel_first_0.1s_J": float(ke[: n // 10].max()), "ke_rel_last_0.5s_J": float(ke[n // 2:].max()),
               "warnings": int(sum(w.number for w in d.warning)), "dropped": bool(d.xpos[self.bid][2] < 0.05)}
        # stability (every trial): nothing blows up, energy decays, the impact overlap recovers
        out["stable"] = bool(out["warnings"] == 0 and not out["dropped"] and held["pen_foam_mm"] < 1.0
                             and out["max_foam_strain"] < 0.9 and out["ke_rel_last_0.5s_J"] <= max(out["ke_rel_first_0.1s_J"], 1e-7)
                             and out["ke_rel_last_0.5s_J"] < 1e-6 and held["motor_on"])
        # realism (closings a real PiPER can do: servo step or <= 0.5 m/s at 40 N, dt 1 ms): small overlap, foam not bottomed,
        # the drill does not swing in the grip
        self.realistic = mode == "pos" or (speed <= 0.5 and fmax <= 40 and self.dt == 0.001)
        out["realistic_case"] = self.realistic
        out["realism_ok"] = bool(out["max_pen_foam_mm"] < 2.0 and out["max_foam_strain"] < 0.75 and out["shake_max_rot_deg"] < 2.0) if self.realistic else None
        out["ok"] = bool(out["stable"] and out["realism_ok"] is not False)
        self.mx = {}; self.frames = None
        return out


def settle(m):
    d = mujoco.MjData(m)
    q = Rot.from_matrix(np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])).as_quat()
    a = m.jnt_qposadr[m.joint("drill_free").id]
    d.qpos[a:a + 3] = [0.14, 0.0, 0.05]; d.qpos[a + 3:a + 7] = [q[3], *q[:3]]
    d.mocap_pos[m.body_mocapid[m.body("wrist_target").id]] = [0, 0, 0.6]
    d.qpos[m.jnt_qposadr[m.joint("wrist_free").id] + 2] = 0.6
    d.qpos[m.jnt_qposadr[m.joint("joint7").id]] = 0.035; d.qpos[m.jnt_qposadr[m.joint("joint8").id]] = -0.035
    m.actuator_forcerange[m.actuator("grip_vel").id] = [-1e-9, 1e-9]
    d.ctrl[m.actuator("grip_pos").id] = 0.035
    drill = DrillController(m)
    for _ in range(int(2.5 / m.opt.timestep)):
        drill.apply(d); mujoco.mj_step(m, d)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    st = np.zeros(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, st, spec)
    return st


def main():
    wall = time.time()
    plan = [  # (label, mode, speed m/s, force cap N, cycles, dt)
        ("PiPER servo step (kp 2500, 40 N)", "pos", None, 40, 1, 0.001),
        ("slam 0.05 m/s", "vel", 0.05, 40, 1, 0.001),
        ("slam 0.2 m/s", "vel", 0.2, 40, 1, 0.001),
        ("slam 0.5 m/s", "vel", 0.5, 40, 1, 0.001),
        ("slam 1 m/s", "vel", 1.0, 40, 1, 0.001),
        ("slam 2 m/s", "vel", 2.0, 40, 1, 0.001),
        ("slam 3 m/s", "vel", 3.0, 40, 1, 0.001),
        ("slam 2 m/s, 100 N cap (2.5x PiPER)", "vel", 2.0, 100, 1, 0.001),
        ("slam 2 m/s, dt 0.5 ms", "vel", 2.0, 40, 1, 0.0005),
        ("slam 2 m/s, dt 2 ms", "vel", 2.0, 40, 1, 0.002),
        ("10 slam/open cycles at 1 m/s", "vel", 1.0, 40, 10, 0.001),
        # scene.xml takes airplane.xml's options (impratio 10 instead of drill.xml's 50)
        ("PiPER servo step, impratio 10 (scene.xml)", "pos", None, 40, 1, 0.001, 10),
        ("slam 3 m/s, impratio 10 (scene.xml)", "vel", 3.0, 40, 1, 0.001, 10),
        ("10 slam/open cycles, impratio 10 (scene.xml)", "vel", 1.0, 40, 10, 0.001, 10),
    ]
    models = {}
    results = []
    video = None
    if VIDEO:
        from render_util import VideoWriter, Overlay
        writer = VideoWriter(os.path.join(HERE, "videos", "fast_grasp.mp4"), fps=30)
    for label, mode, v, F, cyc, dt, *ir in plan:
        key = (dt, ir[0] if ir else None)
        if key not in models:
            m = build(dt, key[1]); models[key] = (m, settle(m))
        m, S0 = models[key]
        tr = Trial(m, S0)
        vid = None
        if VIDEO and not ir and label in ("PiPER servo step (kp 2500, 40 N)", "slam 3 m/s", "slam 2 m/s, 100 N cap (2.5x PiPER)"):
            r = mujoco.Renderer(m, 720, 1280); cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 0.55, 135, -22
            vid = (writer, r, cam, Overlay())
        try:
            res = tr.run(mode, v, F, cyc, label, vid)
        except FloatingPointError as e:
            res = {"label": label, "ok": False, "error": str(e)}
        res["impratio"] = float(m.opt.impratio)
        results.append(res)
        print(json.dumps({k: res[k] for k in res if k in ("label", "ok", "stable", "realism_ok", "impact_speed_m_s", "max_pen_foam_mm", "peak_grip_force_N", "max_foam_strain",
                                                         "shake_max_rot_deg", "final_rot_deg", "ke_rel_last_0.5s_J", "warnings", "error")}))
    if VIDEO:
        writer.close()
    summary = {"pass": all(r["ok"] for r in results), "trials": results,
               "criteria": {
                   "stable (every trial)": "finite state, 0 MuJoCo warnings, not dropped, finger-foam overlap back under 1 mm while "
                                           "holding, foam strain < 0.9, no energy growth after the hard stop (drill kinetic energy in "
                                           "the last 0.5 s <= first 0.1 s and < 1e-6 J), trigger pulled and motor on while held",
                   "realism (PiPER-feasible closings: servo step or <= 0.5 m/s, 40 N, dt 1 ms)": "peak finger-foam overlap < 2 mm, "
                                           "foam strain < 0.75 (not bottomed out), drill rotation in the grip during the shake < 2 deg"},
               "gripper": "PiPER hand (Menagerie geometry, finger mass 26.5 g, armature 5 g, rigid jaw stops and coupling); 1.2 kg wrist welded (solref 4 ms) to a mocap target",
               "mujoco": mujoco.__version__, "wall_time_s": round(time.time() - wall, 1)}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(summary, open(os.path.join(HERE, "results", "fast_grasp.json"), "w"), indent=1)
    print("PASS" if summary["pass"] else "FAIL")


if __name__ == "__main__":
    main()
