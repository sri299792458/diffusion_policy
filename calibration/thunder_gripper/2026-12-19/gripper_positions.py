"""Intermediate Robotiq position requests in air (speed 255, force 0): where it stops, how long a short move takes, and
how often the URCap's reported position changes while moving. Moves only the fingers."""
import sys, time, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))   # repository root
from diffusion_policy.real_world.robotiq_gripper import RobotiqGripper
g = RobotiqGripper(); g.connect("10.33.55.89", 63352)
if g._get_var(g.STA) != 3: g.activate(auto_calibrate=False)
def go(target, wait=1.2):
    t0 = time.perf_counter(); g.move(target, 255, 0); tr = []
    while time.perf_counter() - t0 < wait:
        tr.append((time.perf_counter() - t0, g.get_current_position()))
    tr = np.array(tr); end = tr[-1, 1]
    settled = tr[np.abs(tr[:, 1] - end) <= 2][0, 0]
    ch = tr[np.r_[False, np.diff(tr[:, 1]) != 0], 0]
    return int(end), settled, (np.median(np.diff(ch)) if len(ch) > 3 else float('nan'))
go(3)
rows = []
for a, b in ((3, 50), (50, 92), (92, 150), (150, 92), (92, 30), (30, 120), (120, 3)):
    end, t_set, upd = go(b)
    rows.append(dict(start=a, request=b, stopped_at=end, settled_ms=round(t_set * 1000), position_update_ms=round(upd * 1000, 1)))
    print(rows[-1])
g.disconnect()
json.dump(rows, open(sys.argv[1], "w"), indent=1)
