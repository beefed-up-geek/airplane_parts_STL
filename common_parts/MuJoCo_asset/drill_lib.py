"""Runtime logic of the drill: trigger switch -> motor (about 2.4 rev/s while driving a bolt) with a ratcheting slip clutch.
Speeds, clutch click rate and timing are measured from videos of the real drill (drill_info.json, "measured")."""
import json, os
import numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
INFO = json.load(open(os.path.join(HERE, "drill_info.json")))


class DrillController:
    """Call apply(d) once per step before mj_step.
    The trigger switch closes when the trigger passes 60 % of its travel and opens below 45 % (hysteresis).
    While on, the motor turns the spindle (tightening for a right-hand screw, bit pointing away; set direction = -1 to
    loosen).  Its speed drops with load: torque = motor_Nm_per_rad_s * (no-load speed - speed), so it runs at about
    2.4 rev/s while driving a bolt.  The clutch slips at clutch_Nm: once the bolt is seated the spindle stops, the motor
    keeps running at 81 % speed and the clutch ratchets 8 times per motor revolution (about 16 clicks/s).  Switched off,
    the gearbox holds the chuck, so it stops at once when the trigger is released."""
    def __init__(self, m, prefix="", n_teeth=None, depth=0.35):
        self.m = m
        self.jt = m.joint(prefix + "drill_trigger").id
        self.js = m.joint(prefix + "drill_spindle").id
        self.qt = m.jnt_qposadr[self.jt]; self.vs = m.jnt_dofadr[self.js]
        self.a = m.actuator(prefix + "drill_motor").id
        self.travel = INFO["trigger_travel_rad"]
        self.on_at, self.off_at = 0.60 * self.travel, 0.45 * self.travel
        self.tau, self.w = INFO["clutch_Nm"], INFO["motor_rad_s"]
        self.n_teeth, self.depth = n_teeth or INFO["clutch_clicks_per_motor_rev"], depth
        self.slip_frac = INFO["motor_speed_fraction_when_clutch_slips"]; self.direction = 1
        self.reset()

    def reset(self):
        self.on = False; self.motor_phase = 0.0; self.slipping = False; self.cmd = 0.0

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
            w = d.qvel[self.vs] * self.direction
            self.slipping = w < 0.25 * self.w and abs(d.actuator_force[self.a]) > 0.55 * self.tau
            self.motor_phase += (self.slip_frac * self.w if self.slipping else max(w, 0.0)) * m.opt.timestep
            lim = self.tau
            if self.slipping:
                saw = (self.motor_phase * self.n_teeth / (2 * np.pi)) % 1.0
                lim = self.tau * (1.0 - self.depth * saw)
        else:
            self.slipping = False
            lim = self.tau          # switched off: the geared motor holds the chuck (back-driving it slips the clutch)
        m.actuator_forcerange[self.a] = [-lim, lim]
        if self.on:                     # the motor takes about 0.06 s to come up to speed
            self.cmd += (self.direction * self.w - self.cmd) * min(1.0, m.opt.timestep / INFO["spin_up_time_constant_s"])
        else:
            self.cmd = 0.0
        d.ctrl[self.a] = self.cmd
