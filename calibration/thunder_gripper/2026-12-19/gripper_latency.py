"""Robotiq 2F-85 latency on Thunder: socket round trip, stroke timing, mid-stroke reversal, and the deployment's
reader/writer threads with requests flipping like the policy did (episode 5). Speed 255, force 0. Moves only the fingers."""
import json
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))   # repository root
from diffusion_policy.real_world.robotiq_gripper import RobotiqGripper            # noqa: E402
from diffusion_policy.real_world import rtde_interpolation_controller as C       # noqa: E402

IP, SPEED, FORCE = "10.33.55.89", 255, 0
out = {}
g = RobotiqGripper()
g.connect(IP, 63352)
sta = g._get_var(g.STA)
print("status STA =", sta)
if sta != 3:
    print("activating (no calibration)...")
    g.activate(auto_calibrate=False)
    print("STA =", g._get_var(g.STA))

rt = []
for _ in range(50):
    t = time.perf_counter(); g._get_var(g.POS); rt.append(time.perf_counter() - t)
rt = np.array(rt) * 1000
out["get_rtt_ms"] = dict(median=float(np.median(rt)), p90=float(np.percentile(rt, 90)), max=float(rt.max()))
print("GET round trip ms: median %.1f p90 %.1f max %.1f" % (np.median(rt), np.percentile(rt, 90), rt.max()))


def settle(target, timeout=2.0):
    g.move(target, SPEED, FORCE)
    t = time.perf_counter(); last = None
    while time.perf_counter() - t < timeout:
        p = g.get_current_position()
        if last is not None and p == last and abs(p - target) < 15:
            break
        last = p; time.sleep(0.05)
    time.sleep(0.3)
    return g.get_current_position()


def step(target, label, reverse_at=None, reverse_to=None):
    p0 = g.get_current_position()
    t0 = time.perf_counter(); g.move(target, SPEED, FORCE); t_ack = time.perf_counter()
    trace, t_rev = [], None
    while time.perf_counter() - t0 < 1.5:
        p = g.get_current_position(); t = time.perf_counter(); trace.append((t - t0, p))
        if reverse_at is not None and t_rev is None and abs(p - p0) >= abs(reverse_at - p0):
            t_rev = time.perf_counter(); g.move(reverse_to, SPEED, FORCE); t_rev_ack = time.perf_counter()
            p_rev = p
    tr = np.array(trace)
    moved = tr[np.abs(tr[:, 1] - p0) >= 3]
    res = dict(start=int(p0), target=target, set_rtt_ms=(t_ack - t0) * 1000,
               first_motion_ms=float(moved[0, 0] * 1000) if len(moved) else None)
    if reverse_at is None:
        end = tr[-1, 1]
        done = tr[np.abs(tr[:, 1] - end) <= 3]
        res.update(end=int(end), reached_ms=float(done[0, 0] * 1000))
    else:
        rt0 = t_rev - t0
        after = tr[tr[:, 0] >= rt0]
        sgn = np.sign(target - p0)
        peak_i = np.argmax(sgn * after[:, 1])
        back = after[sgn * (after[:, 1] - p_rev) <= -5]
        res.update(reversed_at_pos=int(p_rev), reverse_set_rtt_ms=(t_rev_ack - t_rev) * 1000,
                   kept_going_ms=float((after[peak_i, 0] - rt0) * 1000), overshoot_counts=int(sgn * (after[peak_i, 1] - p_rev)),
                   five_counts_back_ms=float((back[0, 0] - rt0) * 1000) if len(back) else None)
    print(label, json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items()}))
    return res


print("open:", settle(0))
out["close_stroke"] = step(255, "close stroke:")
time.sleep(0.5)
out["open_stroke"] = step(0, "open stroke: ")
time.sleep(0.5); settle(0)
out["reverse_while_closing"] = step(255, "reverse while closing:", reverse_at=110, reverse_to=0)
time.sleep(0.5); settle(255)
out["reverse_while_opening"] = step(0, "reverse while opening:", reverse_at=120, reverse_to=255)
time.sleep(0.5); settle(0)

# deployment pipeline: GripperStateReader (30 Hz) + GripperPositionWriter, requests flipping every 0.3 s
sends = []
orig_move = g.move
def timed_move(position, speed, force):
    t = time.perf_counter(); r = orig_move(position, speed, force); sends.append((t, time.perf_counter(), position)); return r
g.move = timed_move
reader = C.GripperStateReader(g, frequency=30.0)
writer = C.GripperPositionWriter(g, SPEED, FORCE)
reads, reqs = [], []
stop = threading.Event()
def sample():
    last = None
    while not stop.is_set():
        v = reader.latest()
        if v["gripper_state_timestamp"] != last:
            last = v["gripper_state_timestamp"]; reads.append((time.perf_counter(), v["gripper_position"]))
        time.sleep(0.002)
th = threading.Thread(target=sample, daemon=True); th.start()
time.sleep(0.5)
for k in range(20):
    pos = 255 if k % 2 == 0 else 0
    reqs.append((time.perf_counter(), pos)); writer.request(pos)
    time.sleep(0.3)
time.sleep(0.5); stop.set(); th.join(); reader.stop(); writer.stop()
g.move = orig_move
reads = np.array(reads); wait, motion = [], []
for t_req, pos in reqs:
    s = [x for x in sends if x[0] >= t_req - 1e-4 and x[2] == pos]
    if s: wait.append((s[0][1] - t_req) * 1000)
    i0 = np.searchsorted(reads[:, 0], t_req); base = reads[i0 - 1, 1] if i0 > 0 else reads[0, 1]
    sgn = 1 if pos == 255 else -1
    hit = [r for r in reads[i0:] if sgn * (r[1] - base) >= 5 and r[0] - t_req < 1.0]
    if hit: motion.append((hit[0][0] - t_req) * 1000)
dt_reads = np.diff(reads[:, 0]) * 1000
out["pipeline"] = dict(request_to_set_acked_ms=dict(median=float(np.median(wait)), p90=float(np.percentile(wait, 90))),
                       request_to_readback_moving_ms=dict(median=float(np.median(motion)), p90=float(np.percentile(motion, 90)), n=len(motion)),
                       readback_update_ms=dict(median=float(np.median(dt_reads)), p90=float(np.percentile(dt_reads, 90))))
print("pipeline:", json.dumps(out["pipeline"]))
settle(0)
g.disconnect()
json.dump(out, open(sys.argv[1], "w"), indent=1)
