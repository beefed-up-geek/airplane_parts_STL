"""Runtime helpers for the biplane MuJoCo asset.

Thread:   switches a bolt's screw coupling (tendon L = slide - lead*hinge held at L0) on when the bolt reaches the first thread and is
          turned in the tightening direction, and off again if it is unscrewed past that point.  While disengaged the
          bolt slides freely along its axis but cannot pass the first thread (joint limit).
Driver:   speed-controlled screwdriver/drill motor with a torque limit (slip clutch).
hold():   moves a free body kinematically (used for "hands" during assembly and for the jig/shaker).
"""
import numpy as np, mujoco, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
INFO = json.load(open(os.path.join(HERE, "airplane_threads.json")))
LEAD = INFO["screw_lead_m_per_rad"]


class Thread:
    def __init__(self, m, d, bolt, prefix=""):
        self.m, self.bolt = m, bolt
        self.js = m.joint(f"{prefix}{bolt}_slide").id
        self.jh = m.joint(f"{prefix}{bolt}_hinge").id
        self.qs, self.qh = m.jnt_qposadr[self.js], m.jnt_qposadr[self.jh]
        self.vh = m.jnt_dofadr[self.jh]
        self.eq = m.equality(f"{prefix}{bolt}_thread").id
        self.s_eng = INFO["bolts"][bolt]["s_engage_m"]
        self.range0 = m.jnt_range[self.js].copy()
        self.engaged = bool(d.eq_active[self.eq])
        self.f0 = float(m.dof_frictionloss[self.vh])                       # no-load thread friction (N m)
        self.mu_r = INFO["bolts"][bolt].get("thread_friction_per_axial_load_m", 0.0)
        self.axial = 0.0                                                   # thread axial load (N), from the coupling force
        self.stick_eq = m.equality(f"{prefix}{bolt}_stick").id
        self.stuck = False
        self.static_ratio = 1.2        # static / kinetic thread friction
        self.w_stick = 0.03            # rad/s: re-stick below this hinge speed

    def set_state(self, d, s, theta=0.0, engaged=None):
        """Place the bolt at slide s (m from seated, + = backed out) and hinge angle theta."""
        d.qpos[self.qs], d.qpos[self.qh] = s, theta
        if getattr(self, "stuck", False):
            self._stick(d, False)
        if engaged is None:
            engaged = s <= self.s_eng + 1e-6
        self._engage(d, engaged, theta, s)

    def _engage(self, d, on, theta=None, s=None):
        m = self.m
        if on:
            theta = d.qpos[self.qh] if theta is None else theta
            s = d.qpos[self.qs] if s is None else s
            m.eq_data[self.eq, 0] = s - LEAD * theta          # helix tendon length to hold (L = slide - lead*hinge)
            m.jnt_range[self.js] = self.range0
        else:
            m.jnt_range[self.js] = [self.s_eng, self.range0[1]]  # rests on the first thread
        d.eq_active[self.eq] = 1 if on else 0
        self.engaged = on
        if not on and getattr(self, "stuck", False):
            self._stick(d, False)

    def update(self, d):
        """Call once per step (before mj_step): engagement logic + load-dependent thread friction."""
        s, w = d.qpos[self.qs], d.qvel[self.vh]
        if self.engaged and d.nefc:
            n = d.nefc
            sel = (d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:n] == self.eq)
            self.axial = float(np.abs(d.efc_force[:n][sel]).sum()) if sel.any() else 0.0
        else:
            self.axial = 0.0
        tau_k = self.f0 + self.mu_r * self.axial                           # kinetic thread friction
        self.m.dof_frictionloss[self.vh] = tau_k
        # stick-slip: lock the thread while it is at rest; break away when the lock torque exceeds static friction
        if self.stuck:
            n = d.nefc
            sel = (d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id[:n] == self.stick_eq)
            tau_lock = float(np.abs(d.efc_force[:n][sel]).sum()) if sel.any() else 0.0
            if tau_lock > self.static_ratio * tau_k or not self.engaged:
                self._stick(d, False)
        elif self.engaged and abs(w) < self.w_stick:
            self._stick(d, True)
        if not self.engaged:
            if s <= self.s_eng + 2e-4 and w < -0.05:           # sitting on the thread and turned clockwise
                self._engage(d, True)
        else:
            if s > self.s_eng + 3e-4:                          # unscrewed past the first thread
                self._engage(d, False)

    def _stick(self, d, on):
        if on:
            self.m.eq_data[self.stick_eq, 0] = d.qpos[self.qh]
        d.eq_active[self.stick_eq] = 1 if on else 0
        self.stuck = on


class Driver:
    """Speed-controlled driver with a ratcheting slip clutch, on a <velocity> actuator (integrated implicitly, so it is
    stable even on the light bolt).
      on=True : tau = clip(kv (w_ref - w), +-tau_lim).  While the output is stalled (seated bolt) the clutch ratchets:
                tau_lim follows a sawtooth between (1-ratchet_depth) and 1 times tau_max, n_teeth times per motor turn,
                which gives the "drr-drr" pulsing of a drill slip clutch.
      on=False: actuator force range 0 (free).
    rotor_inertia: reflected inertia of the driver's geared motor, added to the joint while engaged."""
    def __init__(self, m, actuator, joint=None, tau_max=0.08, rotor_inertia=2.5e-4, n_teeth=6, ratchet_depth=0.35):
        self.m = m
        self.a = m.actuator(actuator).id
        self.dof = m.jnt_dofadr[m.actuator_trnid[self.a, 0]]
        self.arm0 = float(m.dof_armature[self.dof])
        self.rotor = rotor_inertia
        self.tau_max, self.n_teeth, self.depth = tau_max, n_teeth, ratchet_depth
        self.w_ref = 0.0
        self.on = False
        self.motor_phase = 0.0      # rad, the motor side of the clutch (keeps turning while the clutch slips)
        self.slipping = False

    def apply(self, d, dt=None):
        m = self.m
        dt = m.opt.timestep if dt is None else dt
        w = d.qvel[self.dof]
        lim = 0.0
        if self.on:
            self.motor_phase += self.w_ref * dt
            self.slipping = abs(w) < 0.25 * abs(self.w_ref) and abs(d.actuator_force[self.a]) > 0.9 * self.tau_max * (1 - self.depth)
            lim = self.tau_max
            if self.slipping:
                saw = (abs(self.motor_phase) * self.n_teeth / (2 * np.pi)) % 1.0
                lim = self.tau_max * (1.0 - self.depth * saw)
        m.actuator_forcerange[self.a] = [-max(lim, 1e-9), max(lim, 1e-9)]
        m.dof_armature[self.dof] = self.arm0 + (self.rotor if self.on else 0.0)
        d.ctrl[self.a] = self.w_ref if self.on else 0.0
        return d.actuator_force[self.a]


class Hand:
    """Mocap weld 'hold_<part>': grab() snaps the mocap to the part's current pose and activates the weld;
    move() sets the mocap target pose; release() deactivates it."""
    def __init__(self, m, part, prefix=""):
        self.m, self.part = m, part
        self.mid = m.body_mocapid[m.body(f"{prefix}mocap_{part}").id]
        self.bid = m.body(f"{prefix}{part}").id
        self.eq = m.equality(f"{prefix}hold_{part}").id

    def grab(self, d):
        mujoco.mj_kinematics(self.m, d)
        d.mocap_pos[self.mid], d.mocap_quat[self.mid] = d.xpos[self.bid], d.xquat[self.bid]
        d.eq_active[self.eq] = 1

    def move(self, d, pos, quat):
        d.mocap_pos[self.mid], d.mocap_quat[self.mid] = pos, quat

    def release(self, d):
        d.eq_active[self.eq] = 0

    @property
    def held(self):
        return None


def free_adr(m, body):
    j = m.body(body).jntadr[0]
    return m.jnt_qposadr[j], m.jnt_dofadr[j]


def hold(m, d, body, pos, quat, vel=np.zeros(3), angvel=np.zeros(3)):
    """Kinematically set a free body's pose/velocity (world frame; angvel in world frame)."""
    qa, va = free_adr(m, body)
    d.qpos[qa:qa + 3], d.qpos[qa + 3:qa + 7] = pos, quat
    R = np.zeros(9); mujoco.mju_quat2Mat(R, quat); R = R.reshape(3, 3)
    d.qvel[va:va + 3], d.qvel[va + 3:va + 6] = vel, R.T @ angvel   # free-joint angular velocity is in the body frame


def body_pose(m, d, body):
    b = m.body(body).id
    return d.xpos[b].copy(), d.xquat[b].copy()


def rel_pose(m, d, a, b):
    """Pose of body b in body a's frame: (pos m, rotation matrix)."""
    ia, ib = m.body(a).id, m.body(b).id
    Ra, Rb = d.xmat[ia].reshape(3, 3), d.xmat[ib].reshape(3, 3)
    return Ra.T @ (d.xpos[ib] - d.xpos[ia]), Ra.T @ Rb
