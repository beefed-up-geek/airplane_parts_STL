"""Interactive viewer for scene.xml with the runtime logic the assets need.

  - bolt threads (airplane_lib.Thread): screw coupling, load-dependent thread friction, stick-slip lock
  - drill (drill_lib.DrillController): trigger switch (on at 60 % travel) -> spindle 1 rev/s, 0.08 N m ratcheting clutch

Try it: double-click the yellow drill trigger and Ctrl + right-drag to press it: the chuck spins.
Double-click the propeller and Ctrl + right-drag sideways to spin it.

usage: python view.py [scene.xml]
"""
import os, sys, time
import mujoco, mujoco.viewer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from airplane_lib import Thread
from drill_lib import DrillController

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "scene.xml")
m = mujoco.MjModel.from_xml_path(path)
d = mujoco.MjData(m)
threads = [Thread(m, d, b) for b in ("bolt_upper_wing", "bolt_lower_wing")]
prefix = "drill/" if m.njnt and any(m.joint(i).name.startswith("drill/") for i in range(m.njnt)) else ""
drill = DrillController(m, prefix=prefix)

with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
        t0 = time.time()
        for th in threads:
            th.update(d)
        drill.apply(d)
        mujoco.mj_step(m, d)
        v.sync()
        time.sleep(max(0.0, m.opt.timestep - (time.time() - t0)))
