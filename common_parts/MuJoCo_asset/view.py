"""Interactive viewer that runs the logic the assets need on top of plain MuJoCo.

  - bolt holes (Sockets in airplane_lib / roadster_lib): a loose bolt pushed into a hole is captured, threads in when
    turned clockwise (screw coupling, load-dependent thread friction, stick-slip lock) and comes free when unscrewed
  - drill (drill_lib.DrillController): trigger switch (on at 60 % travel) -> spindle about 2.4 rev/s, 0.133 N m ratcheting clutch (8 N on a string wound on the bit holder's ring)

Try it: double-click the yellow drill trigger and Ctrl + right-drag to press it: the chuck spins.

usage: python view.py <scene.xml> [--assembled]
  e.g. python view.py ../../airplane/MuJoCo_asset/scene.xml
       python view.py ../../roadster/MuJoCo_asset/scene.xml --assembled      (start with the three bolts tightened)
       python view.py                                                        (the drill alone)
"""
import os, sys, time
import mujoco, mujoco.viewer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drill_lib import DrillController

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = os.path.abspath(args[0]) if args else os.path.join(HERE, "drill.xml")
sys.path.insert(0, os.path.dirname(path))
m = mujoco.MjModel.from_xml_path(path)
d = mujoco.MjData(m)
has = lambda body: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body) >= 0
sockets = None
if has("chassis"):
    from roadster_lib import Sockets
    sockets = Sockets(m, d)
elif has("fuselage"):
    from airplane_lib import Sockets
    sockets = Sockets(m, d)
if sockets and "--assembled" in sys.argv:
    sockets.assemble(d, tight=True)
prefix = "drill/" if any(m.joint(i).name.startswith("drill/") for i in range(m.njnt)) else ""
drill = DrillController(m, prefix=prefix)

with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        t0 = time.time()
        if sockets:
            sockets.update(d)
        drill.apply(d)
        mujoco.mj_step(m, d)
        v.sync()
        time.sleep(max(0.0, m.opt.timestep - (time.time() - t0)))
