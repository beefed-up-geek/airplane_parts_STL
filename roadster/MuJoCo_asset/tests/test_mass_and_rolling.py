"""Roadster: (1) are mass, centre of mass and inertia those of uniform-density parts?  (2) do the wheels roll?

(1) For every part the full-resolution STL (../STL) is integrated here from scratch (signed tetrahedra, numpy only):
    volume, centroid and the inertia tensor of a uniform solid.  With density = mass / volume these must equal what the
    compiled MuJoCo model carries for that body (mass, inertial position, full inertia tensor).  The mesh must be closed
    (no open edges) for the integral to mean anything, so that is checked too.
(2) The assembled car is put on a 5 deg slope (gravity tilted) and released.  A car rolling without slipping on four
    wheels of inertia I and radius r accelerates at
        a = (M g sin(slope) - 4 T_f / r) / (M + 4 I / r^2)        (T_f: axle friction torque)
    A sliding block with the tyre friction (0.9) would not move at all on 5 deg.  Then, on flat ground, the car is
    pushed and the wheel angles are compared with distance / r.

usage: python test_mass_and_rolling.py      -> results/mass_and_rolling.json
"""
import os, sys, json
import numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STL = os.path.join(os.path.dirname(ROOT), "STL")
sys.path.insert(0, ROOT)
from roadster_lib import Sockets, INFO

MEASURED_G = {"trunk_lid": 13.0, "seat": 54.0, "body": 140.0, "chassis + 4 wheels": 250.0}


def read_stl(path):
    raw = np.fromfile(path, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return raw["v"].astype(np.float64)                     # (F, 3, 3) mm


def closed(tri):
    v, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(cnt % 2 == 0)), int(np.sum(cnt != 2))     # closed: no open edge; edges shared by 4 faces just touch


def solid(tri):
    """Volume, centroid and inertia about the centroid (per unit density) of the closed surface `tri`."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))        # 6 x signed volume of each tetrahedron (origin, a, b, c)
    V = vol6.sum() / 6
    com = (vol6[:, None] * (a + b + c)).sum(0) / (24 * V)
    # second moments  int x_i x_j dV  of a tetrahedron with one vertex at the origin
    S = a + b + c
    P = (np.einsum("fi,fj->fij", a, a) + np.einsum("fi,fj->fij", b, b) + np.einsum("fi,fj->fij", c, c) + np.einsum("fi,fj->fij", S, S))
    C = (vol6[:, None, None] * P).sum(0) / 120
    C -= V * np.outer(com, com)                            # about the centroid
    return V, com, np.trace(C) * np.eye(3) - C


m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "scene.xml"))
d = mujoco.MjData(m)
out = {"parts": {}}
ok = True
for part, body in (("chassis", "chassis"), ("body", "body"), ("seat", "seat"), ("trunk_lid", "trunk_lid"), ("wheel", "wheel_fl")):
    tri = read_stl(os.path.join(STL, part + ".stl"))
    is_closed, bad = closed(tri)
    V, com, I1 = solid(tri)                                # mm^3, mm, mm^5
    b = m.body(body).id
    mass = float(m.body_mass[b]); rho = mass / V           # kg / mm^3
    R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_iquat[b]); R = R.reshape(3, 3)
    I_model = R @ np.diag(m.body_inertia[b]) @ R.T         # in the body frame (= the frame of the STL)
    I_uniform = rho * I1 * 1e-6                            # kg m^2
    com_err = float(np.linalg.norm(m.body_ipos[b] * 1000 - com))
    I_err = float(np.abs(I_model - I_uniform).max() / np.abs(I_uniform).max())
    pa = np.sort(np.linalg.eigvalsh(I_uniform))
    out["parts"][part] = {"mesh_closed": is_closed, "edges_shared_by_4_faces": bad, "volume_cm3": round(V / 1000, 3),
                          "mass_g": round(mass * 1000, 3), "density_g_cm3": round(rho * 1e6, 4),
                          "centroid_of_uniform_solid_mm": com.round(3).tolist(), "model_com_mm": (m.body_ipos[b] * 1000).round(3).tolist(),
                          "com_difference_mm": round(com_err, 4),
                          "principal_inertia_uniform_kg_m2": [float(f"{v:.4g}") for v in pa],
                          "principal_inertia_model_kg_m2": [float(f"{v:.4g}") for v in np.sort(m.body_inertia[b])],
                          "inertia_tensor_max_rel_difference": round(I_err, 6)}
    ok &= is_closed and com_err < 0.05 and I_err < 0.002
mg = {n: float(m.body_mass[m.body(n).id]) * 1000 for n in ("chassis", "body", "seat", "trunk_lid", "wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")}
model_g = {"trunk_lid": mg["trunk_lid"], "seat": mg["seat"], "body": mg["body"],
           "chassis + 4 wheels": mg["chassis"] + sum(mg[w] for w in ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"))}
out["measured_vs_model_g"] = {k: [MEASURED_G[k], round(model_g[k], 3)] for k in MEASURED_G}
masses_ok = all(abs(MEASURED_G[k] - model_g[k]) < 0.01 for k in MEASURED_G)
dens = [out["parts"][p]["density_g_cm3"] for p in ("chassis", "body", "seat", "trunk_lid")]
out["density_spread_of_the_four_parts_g_cm3"] = [min(dens), max(dens)]

# ---------------- rolling ----------------
S = Sockets(m, d)
WH = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
QA = [m.jnt_qposadr[m.joint(w + "_axle").id] for w in WH]; DA = [m.jnt_dofadr[m.joint(w + "_axle").id] for w in WH]
CH = m.body("chassis").id
r = INFO["wheel_radius_m"]
drill = m.body("drill/drill").id
def run(t):
    for _ in range(int(t / m.opt.timestep)):
        S.update(d); mujoco.mj_step(m, d)

def start():
    mujoco.mj_resetData(m, d); S.assemble(d, tight=True)
    d.qpos[m.jnt_qposadr[m.body_jntadr[drill]]] += 2.0     # drill out of the way
    run(1.0)

# (a) slope
slope = np.radians(5.0); g = 9.81
start()
m.opt.gravity[:] = [g * np.sin(slope), 0, -g * np.cos(slope)]
run(0.3); x0, v0, q0 = d.xpos[CH][0], d.qvel[m.jnt_dofadr[m.body_jntadr[CH]]], d.qpos[QA].copy(); t0 = d.time
run(1.0); x1, v1 = d.xpos[CH][0], d.qvel[m.jnt_dofadr[m.body_jntadr[CH]]]
a_sim = float((v1 - v0) / (d.time - t0))
car = [CH] + [i for i in range(m.nbody) if m.body_rootid[i] in (m.body(n).id for n in ("chassis", "body", "seat", "trunk_lid", "bolt_1", "bolt_2", "bolt_3"))]
M = float(sum(m.body_mass[i] for i in set(car)))
Iw = float(m.body_inertia[m.body("wheel_fl").id].max()) + float(m.dof_armature[DA[0]])
Tf = float(m.dof_frictionloss[DA[0]]); damp = float(m.dof_damping[DA[0]])
w_mean = 0.5 * (v0 + v1) / r
a_th = (M * g * np.sin(slope) - 4 * (Tf + damp * w_mean) / r) / (M + 4 * Iw / r ** 2)
turns = (d.qpos[QA] - q0) / (2 * np.pi)
out["slope_5deg"] = {"rolling_mass_kg": round(M, 4), "wheel_axis_inertia_kg_m2": float(f"{Iw:.4g}"),
                     "acceleration_sim_m_s2": round(a_sim, 4), "acceleration_theory_m_s2": round(float(a_th), 4),
                     "distance_m_in_1s": round(float(x1 - x0), 4), "wheel_turns": turns.round(3).tolist(),
                     "distance_over_radius_times_angle": [round(float((x1 - x0) / (r * 2 * np.pi * t)), 4) for t in turns]}
slope_ok = abs(a_sim - a_th) / a_th < 0.03 and all(abs(v - 1) < 0.01 for v in out["slope_5deg"]["distance_over_radius_times_angle"])
m.opt.gravity[:] = [0, 0, -g]

# (b) flat: at rest it stays, pushed it rolls and coasts
start()
x_rest0 = d.xpos[CH][0]; run(1.0); drift = float(d.xpos[CH][0] - x_rest0)
x0 = d.xpos[CH][0]; q0 = d.qpos[QA].copy()
d.xfrc_applied[CH][0] = 0.5; run(1.0); d.xfrc_applied[CH][0] = 0
v_push = float(d.qvel[m.jnt_dofadr[m.body_jntadr[CH]]])
Meff = M + 4 * Iw / r ** 2; kd = 4 * damp / r ** 2          # Meff dv/dt = F - 4 Tf / r - kd v
v_th = float((0.5 - 4 * Tf / r) / kd * (1 - np.exp(-kd * 1.0 / Meff)))
run(2.0)
dx = float(d.xpos[CH][0] - x0); turns = (d.qpos[QA] - q0) / (2 * np.pi)
out["flat_push_0.5N_1s"] = {"drift_at_rest_mm_in_1s": round(drift * 1000, 4), "speed_after_push_m_s": round(v_push, 4),
                            "speed_expected_m_s": round(v_th, 4),
                            "distance_m_after_3s": round(dx, 4), "wheel_turns": turns.round(3).tolist(),
                            "distance_over_radius_times_angle": [round(float(dx / (r * 2 * np.pi * t)), 4) for t in turns],
                            "sideways_mm": round(float(d.xpos[CH][1] * 1000), 3),
                            "wheel_speed_rev_s_at_end": (d.qvel[DA] / (2 * np.pi)).round(3).tolist()}
flat_ok = abs(drift) < 1e-4 and dx > 0.5 and abs(v_push - v_th) / v_th < 0.03 and all(abs(v - 1) < 0.01 for v in out["flat_push_0.5N_1s"]["distance_over_radius_times_angle"])
warn = int(sum(w.number for w in d.warning))
out["checks"] = {"meshes_closed_and_model_equals_uniform_solid": bool(ok), "masses_equal_measured": bool(masses_ok),
                 "slope_acceleration_matches_rolling_theory": bool(slope_ok), "flat_rolls_without_slipping": bool(flat_ok), "no_warnings": warn == 0}
out["pass"] = bool(all(out["checks"].values()))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "mass_and_rolling.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
