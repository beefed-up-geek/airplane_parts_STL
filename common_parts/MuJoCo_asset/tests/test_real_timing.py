"""Compare the drill and the bolt driving of both models with what was measured on videos of the real assembly
(drill_info.json, "measured").

  0. the string pull test done on the real drill: a string wound on the yellow bit holder pulls a spring gauge (8 N)
  1. drill on a bench: speed, spin-up, speed under load, clutch slip and click rate
  2. the two assembly tests (run them first): turns/s, mm per turn, mm/s and seconds per bolt against the videos
  3. a seated bolt holds with the drill gone and comes out again when the drill turns backwards

usage: python test_real_timing.py        -> results/real_timing.json
"""
import json, os, sys
import numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__)); COMMON = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(COMMON))
sys.path.insert(0, COMMON)
from drill_lib import DrillController, INFO
M = INFO["measured"]; TWO_PI = 2 * np.pi
out = {"measured_on_video": M, "simulation": {}, "checks": {}}

# ---------------------------------------------------------------- 0. string pull test (as on the real drill)
SP = M["string_pull_test"]
def string_pull(r=SP["radius_m"], k_gauge=200.0, sec=3.0):
    """Drill clamped in a vise, trigger held; a string wound on the bit holder (radius r) pulls a spring gauge
    (k_gauge N/m, a 10 N gauge with about 5 cm travel).  Returns the gauge reading over the last 1.5 s."""
    m = mujoco.MjModel.from_xml_path(os.path.join(COMMON, "drill.xml")); d = mujoco.MjData(m); m.opt.gravity[:] = 0
    dc = DrillController(m); tv = m.jnt_dofadr[m.joint("drill_trigger").id]; qs = m.jnt_qposadr[dc.js]; th0 = d.qpos[qs]
    T = []
    for _ in range(int(sec / m.opt.timestep)):
        d.qfrc_applied[:] = 0; d.qfrc_applied[tv] = 0.06
        t = max(0.0, k_gauge * r * (d.qpos[qs] - th0)); d.qfrc_applied[dc.vs] = -t * r
        dc.apply(d); mujoco.mj_step(m, d)
        d.qvel[:6] = 0; d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]          # the vise
        T.append(t)
    h = np.array(T[len(T) // 2:])
    peaks = [h[i] for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] > h[i + 1] and h[i] > 0.6 * h.max()]
    return {"gauge_mean_N": round(float(h.mean()), 2), "gauge_low_N": round(float(h.min()), 2), "gauge_peak_N": round(float(np.mean(peaks)), 2),
            "static_clutch_torque_over_radius_N": round(INFO["clutch_Nm"] / r, 2)}
pull = string_pull()
pull_soft = string_pull(k_gauge=100.0); pull_stiff = string_pull(k_gauge=400.0)
out["simulation"]["string_pull_test"] = {"gauge_200N_per_m": pull, "gauge_100N_per_m": pull_soft, "gauge_400N_per_m": pull_stiff,
                                          "real_drill_gauge_N": SP["gauge_N"]}
C0 = {}
C0["clutch_torque_over_radius_equals_real_gauge_8N_within_5pct"] = bool(abs(pull["static_clutch_torque_over_radius_N"] / SP["gauge_N"] - 1) < 0.05)
C0["real_8N_inside_the_simulated_gauge_swing_for_every_gauge_stiffness"] = bool(all(p["gauge_mean_N"] - 0.5 <= SP["gauge_N"] <= p["gauge_peak_N"] for p in (pull, pull_soft, pull_stiff)))

# ---------------------------------------------------------------- 1. drill on a bench
m = mujoco.MjModel.from_xml_path(os.path.join(COMMON, "drill.xml")); d = mujoco.MjData(m)
m.opt.gravity[:] = 0
DC = DrillController(m); tv = m.jnt_dofadr[m.joint("drill_trigger").id]; sv = DC.vs
def run(sec, trigger, brake=0.0, rec=None):
    for _ in range(int(sec / m.opt.timestep)):
        d.qfrc_applied[:] = 0
        d.qfrc_applied[tv] = 0.06 if trigger else 0.0
        m.dof_frictionloss[sv] = brake if brake < 1 else 0.0
        m.dof_damping[sv] = 1e-4 if brake < 1 else 5.0      # brake >= 1: held (almost) still, like the bit in a seated bolt
        DC.apply(d); mujoco.mj_step(m, d)
        if rec is not None: rec.append((d.time, d.qvel[sv] / TWO_PI, m.actuator_forcerange[DC.a][1], DC.slipping))
r = []; run(0.6, True, rec=r); r = np.array(r); free = float(r[-100:, 1].mean())
t90 = float(r[np.argmax(r[:, 1] > 0.9 * free), 0])
first_quarter = float(r[r[:, 0] <= 0.25, 1].mean())
r2 = []; run(0.5, True, brake=0.006, rec=r2); light = float(np.array(r2)[-100:, 1].mean())
r3 = []; run(0.5, True, brake=0.02, rec=r3); heavy = float(np.array(r3)[-100:, 1].mean())
r4 = []; run(1.0, True, brake=1.0, rec=r4); r4 = np.array(r4)[200:]
lim = r4[:, 2]; clicks = int((np.diff(lim) > 0.2 * INFO["clutch_Nm"] * 0.35).sum()); click_rate = clicks / (len(r4) * m.opt.timestep)
r5 = []; run(0.3, False, rec=r5); t_stop = float(np.array(r5)[np.argmax(np.abs(np.array(r5)[:, 1]) < 0.05), 0] - r5[0][0])
DC.direction = -1; r6 = []; run(0.5, True, rec=r6); rev = float(np.array(r6)[-100:, 1].mean()); DC.direction = 1
out["simulation"]["drill_bench"] = {"no_load_rev_s": round(free, 3), "time_to_90pct_speed_s": round(t90, 3), "mean_rev_s_first_0.25s": round(first_quarter, 2),
    "rev_s_against_thread_friction_0.006Nm": round(light, 3), "rev_s_against_0.02Nm": round(heavy, 3),
    "spindle_rev_s_held_still": round(float(np.abs(r4[:, 1]).mean()), 4), "clutch_slipping_when_held": bool(r4[:, 3].all()),
    "clutch_clicks_per_s": round(click_rate, 1), "torque_limit_range_Nm": [round(float(lim.min()), 4), round(float(lim.max()), 4)],
    "time_to_stop_after_release_s": round(t_stop, 3), "reverse_rev_s": round(rev, 3)}
C = out["checks"]; C.update(C0)
drive_meas = M["spindle_rev_s_from_travel_over_4.5mm"]
C["drill_speed_driving_within_measured_range"] = bool(min(drive_meas) - 0.05 <= light <= max(drive_meas) + 0.1)
C["drill_speed_within_5pct_of_measured_mean_of_the_three_long_runs"] = bool(abs(light / np.mean(drive_meas[:3]) - 1) < 0.05)
C["spin_up_like_video"] = bool(abs(first_quarter - 1.8) < 0.4 and t90 < 0.3)
C["spindle_stops_when_bolt_seated"] = bool(np.abs(r4[:, 1]).mean() < max(M["spindle_rev_s_when_seated"]))
C["clutch_click_rate_within_measured_range"] = bool(min(M["clutch_clicks_per_s"]) - 0.5 <= click_rate <= max(M["clutch_clicks_per_s"]) + 0.5)
C["runs_backwards_at_same_speed"] = bool(abs(rev + free) < 0.02)

# ---------------------------------------------------------------- 2. bolt driving in the two assembly tests
rows = {}
for model, key in (("roadster", "roadster"), ("airplane", "airplane")):
    j = json.load(open(os.path.join(REPO, model, "MuJoCo_asset", "tests", "results", key + ".json")))
    for b, r in j["bolts"].items():
        rows[f"{model}_{r['socket'].replace('socket_', '')}"] = r
    C[f"{model}_assembly_test_passes"] = bool(j["pass"])
T_meas, D_meas = M["time_trigger_to_seated_s"], M["travel_while_driven_mm"]
cmp = {}
for k, r in rows.items():
    c = {"sim_turns_per_s": r["spindle_rev_s_while_driving"], "sim_mm_per_turn": r["mm_per_turn"], "sim_mm_per_s": r["bolt_travel_speed_mm_s"],
         "sim_seconds_thread_caught_to_seated": r["time_thread_caught_to_seated_s"], "sim_seconds_trigger_to_seated": r["time_trigger_to_seated_s"],
         "sim_travel_while_driven_mm": round(r["spindle_rev_s_while_driving"] and r["time_thread_caught_to_seated_s"] * 0 + r["turns_driven"] * 4.5, 2) if "turns_driven" in r else None,
         "sim_clutch_clicks_per_s": r["clutch_clicks_per_s"], "sim_spindle_rev_s_when_seated": r["spindle_rev_s_when_seated"]}
    if k in T_meas: c["video_seconds_to_seated"] = T_meas[k]; c["video_travel_while_driven_mm"] = D_meas[k]
    cmp[k] = c
out["simulation"]["bolts"] = cmp
sim = lambda f: np.array([c[f] for c in cmp.values()])
C["mm_per_turn_within_5pct_of_video"] = bool(np.all(np.abs(sim("sim_mm_per_turn") / np.mean(M["mm_per_turn"]) - 1) < 0.05))
C["bolt_travel_speed_within_measured_range"] = bool(np.all((sim("sim_mm_per_s") >= min(M["bolt_travel_speed_mm_s"])) & (sim("sim_mm_per_s") <= max(M["bolt_travel_speed_mm_s"]))))
# the front bolt of the roadster had been turned in and out before its run in the video, so its start is not comparable
comparable = [k for k in cmp if k in T_meas and k != "roadster_front"]
dt = {k: round(cmp[k]["sim_seconds_thread_caught_to_seated"] - T_meas[k], 2) for k in comparable}
out["simulation"]["seconds_to_seated_sim_minus_video"] = dt
# the real drill did not turn at one speed: 8.2-11.4 mm/s over the bolts of the videos (1.8-2.5 rev/s), the simulated one
# keeps 10-10.7 mm/s.  So each bolt's time is checked against what its measured depth takes over that speed range.
vmin, vmax = min(M["bolt_travel_speed_mm_s"]), max(M["bolt_travel_speed_mm_s"])
win = {k: [round(D_meas[k] / vmax, 2), round(D_meas[k] / vmin, 2)] for k in comparable}
out["simulation"]["seconds_to_seated_window_from_video_speed_range"] = win
C["seconds_per_bolt_within_video_speed_range"] = bool(all(win[k][0] <= cmp[k]["sim_seconds_thread_caught_to_seated"] <= win[k][1] for k in comparable))
C["clutch_clicks_like_video"] = bool(np.all((sim("sim_clutch_clicks_per_s") > 15.3) & (sim("sim_clutch_clicks_per_s") < 17.5)))
C["bolt_stops_turning_when_seated"] = bool(np.all(sim("sim_spindle_rev_s_when_seated") < max(M["spindle_rev_s_when_seated"])))

# ---------------------------------------------------------------- 3. thread depth, holding and loosening
for model, lib in (("roadster", "roadster_lib"), ("airplane", "airplane_lib")):
    th = json.load(open(os.path.join(REPO, model, "MuJoCo_asset", f"{model}_threads.json")))
    S = th["sockets"]; S = S if isinstance(S, dict) else {s["name"]: s for s in S}
    for n, s in S.items():
        k = f"{model}_{n.replace('socket_', '')}"
        if k in cmp: cmp[k]["sim_travel_while_driven_mm"] = round(s["s_engage_m"] * 1000, 2)
dd = {k: round(cmp[k]["sim_travel_while_driven_mm"] - D_meas[k], 2) for k in comparable}
out["simulation"]["travel_while_driven_sim_minus_video_mm"] = dd
C["thread_depth_within_1mm_of_video"] = bool(all(abs(v) <= 1.0 for v in dd.values()))

sys.path.insert(0, os.path.join(REPO, "roadster", "MuJoCo_asset"))
import roadster_lib as RL
m = mujoco.MjModel.from_xml_path(os.path.join(REPO, "roadster", "MuJoCo_asset", "roadster.xml")); d = mujoco.MjData(m)
mujoco.mj_forward(m, d); SK = RL.Sockets(m, d); SK.assemble(d, tight=True)
KV, W0, TAU = INFO["motor_Nm_per_rad_s"], INFO["motor_rad_s"], INFO["clutch_Nm"]
out_t = {}
def spin(sec, direction=0):
    """direction -1: the drill's motor curve tightening every bolt (clockwise = negative hinge angle), +1: backwards."""
    for _ in range(int(sec / m.opt.timestep)):
        d.qfrc_applied[:] = 0
        for so in SK:
            if direction and so.engaged:
                d.qfrc_applied[so.vh] = float(np.clip(KV * (direction * W0 - d.qvel[so.vh]), -TAU, TAU))
            elif direction and so.name not in out_t:           # the thread has let go: the bolt sits loose on the first thread
                out_t[so.name] = round(d.time - t_back, 2)
        SK.update(d); mujoco.mj_step(m, d)
spin(0.5)
spin(1.5, -1)
clamp = {so.name: round(so.axial, 1) for so in SK}; a0 = {so.name: float(d.qpos[so.qh]) for so in SK}
spin(3.0)
back = {so.name: round(float(np.degrees(d.qpos[so.qh] - a0[so.name])), 2) for so in SK}
t_back = d.time
spin(4.0, +1)
expect = {so.name: round(so.s_eng / 0.0045 / INFO["speed_driving_a_bolt_rev_s"], 2) for so in SK}
out["simulation"]["tighten_hold_loosen"] = {"clamp_force_N_at_clutch_torque": clamp, "backoff_deg_in_3s_without_drill": back,
                                            "seconds_backwards_until_out_of_the_thread": out_t, "expected_s_from_turns_over_2.4_rev_s": expect}
C["clutch_torque_clamps_every_bolt"] = bool(all(v > 10 for v in clamp.values()))
C["seated_bolts_hold_without_drill"] = bool(all(abs(v) < 5 for v in back.values()))
C["drill_backwards_takes_bolts_out"] = bool(len(out_t) == 3 and all(abs(out_t[k] - expect[k]) < 0.4 for k in out_t))

out["pass"] = bool(all(C.values()))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "real_timing.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out["simulation"].items()}, indent=1)); print(json.dumps(C, indent=1)); print("PASS" if out["pass"] else "FAIL")
