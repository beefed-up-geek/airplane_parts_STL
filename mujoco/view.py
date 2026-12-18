"""Interactive viewer for scene.xml / scene_car.xml with the runtime logic the assets need.

  - bolt holes (airplane_lib.Sockets / car_lib.Sockets): a loose bolt pushed into a hole is captured, threads in when turned clockwise
    (screw coupling, load-dependent thread friction, stick-slip lock) and comes free again when unscrewed and pulled out
  - drill (drill_lib.DrillController): trigger switch (on at 60 % travel) -> spindle 1 rev/s, 0.08 N m ratcheting clutch

Try it: double-click the yellow drill trigger and Ctrl + right-drag to press it: the chuck spins.
Double-click the propeller and Ctrl + right-drag sideways to spin it.

usage: python view.py [scene.xml | scene_car.xml] [--assembled]      (--assembled: start with the three bolts tightened)
"""
import os, sys, time
import mujoco, mujoco.viewer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drill_lib import DrillController

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else os.path.join(HERE, "scene.xml")
m = mujoco.MjModel.from_xml_path(path)
if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chassis") >= 0:      # the car scene
    from car_lib import Sockets
else:
    from airplane_lib import Sockets
d = mujoco.MjData(m)
sockets = Sockets(m, d)
if "--assembled" in sys.argv:
    sockets.assemble(d, tight=True)
prefix = "drill/" if m.njnt and any(m.joint(i).name.startswith("drill/") for i in range(m.njnt)) else ""
drill = DrillController(m, prefix=prefix)

with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        t0 = time.time()
        sockets.update(d)
        drill.apply(d)
        mujoco.mj_step(m, d)
        v.sync()
        time.sleep(max(0.0, m.opt.timestep - (time.time() - t0)))
