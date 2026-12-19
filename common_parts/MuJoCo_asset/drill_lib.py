"""Runtime logic of the drill: trigger switch -> motor at 1 rev/s (tightening) with a ratcheting slip clutch."""
import json, os
import numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
INFO = json.load(open(os.path.join(HERE, "drill_info.json")))


class DrillController:
    """Call apply(d) once per step before mj_step.
    The trigger switch closes when the trigger passes 60 % of its travel and opens below 45 % (hysteresis).
    While on, the motor runs the spindle at +2 pi rad/s (tightening for a right-hand screw, bit pointing away) through a
    clutch that slips at CLUTCH N m; when the spindle stalls, the clutch ratchets (torque limit pulses 6x per motor
    revolution), giving the "drr-drr" of the real drill once the bolt is seated.  Switched off, the motor's gearbox holds the
    chuck (speed 0 up to the clutch torque), so the chuck stops at once when the trigger is released."""
    def __init__(self, m, prefix="", n_teeth=6, depth=0.35):
        self.m = m
        self.jt = m.joint(prefix + "drill_trigger").id
        self.js = m.joint(prefix + "drill_spindle").id
        self.qt = m.jnt_qposadr[self.jt]; self.vs = m.jnt_dofadr[self.js]
        self.a = m.actuator(prefix + "drill_motor").id
        self.travel = INFO["trigger_travel_rad"]
        self.on_at, self.off_at = 0.60 * self.travel, 0.45 * self.travel
        self.tau, self.w = INFO["clutch_Nm"], INFO["motor_rad_s"]
        self.n_teeth, self.depth = n_teeth, depth
        self.reset()

    def reset(self):
        self.on = False; self.motor_phase = 0.0; self.slipping = False

    def trigger(self, d):
        return float(d.qpos[self.qt])

    def speed(self, d):
        return float(d.qvel[self.vs])

    def apply(self, d):
        m = self.m
        tr = d.qpos[self.qt]
        if not self.on and tr > self.on_at: self.on = True
        elif self.on and tr < self.off_at: self.on = False
        lim = 1e-9
        if self.on:
            self.motor_phase += self.w * m.opt.timestep
            w = d.qvel[self.vs]
            self.slipping = w < 0.25 * self.w and abs(d.actuator_force[self.a]) > 0.55 * self.tau
            lim = self.tau
            if self.slipping:
                saw = (self.motor_phase * self.n_teeth / (2 * np.pi)) % 1.0
                lim = self.tau * (1.0 - self.depth * saw)
        else:
            self.slipping = False
            lim = self.tau          # switched off: the geared motor holds the chuck (back-driving it slips the clutch)
        m.actuator_forcerange[self.a] = [-lim, lim]
        d.ctrl[self.a] = self.w if self.on else 0.0
