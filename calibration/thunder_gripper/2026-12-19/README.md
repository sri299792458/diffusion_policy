# Thunder Robotiq 2F-85: command latency and position requests — December 19, 2026

Measured on the real cell after the SuperMimic `--tag_face_up` run (`episode_005`) could not turn the carried cube over:
the Robotiq requests flipped open/closed 81 times in 23 s and the fingers were mostly half open when the policy pushed
with them. In simulation the policy turns the cube with the fingers fully closed (83% of mid-turn steps in the contract
fixture trace), and the simulated finger has no dead time and closes in ~0.2 s.

Setup: Robotiq 2F-85 with UMI fingertips on Thunder (UR5e, 10.33.55.89), URCap socket (port 63352), the repository's
`RobotiqGripper` driver, **speed 255, force 0** (as deployed), fingers in air. Only the fingers moved.

| File | What |
| --- | --- |
| `gripper_latency.py` / `.json` | socket round trip, full strokes, reversal mid-stroke, and the deployment's `GripperStateReader` (30 Hz) + `GripperPositionWriter` with requests flipping every 0.3 s |
| `gripper_positions.py` / `.json` | intermediate position requests (as `--supermimic_gripper as_trained` sends): where the fingers stop, how long, and how often the URCap's position updates |

## Results

| Measurement | Result |
| --- | --- |
| URCap socket round trip (`GET POS`) | 0.25 ms median (max 0.46) |
| `SET` (move) acknowledged | ~1 ms |
| Command → fingers start moving | 63-109 ms |
| Full stroke 3 ↔ 230 | 713-716 ms |
| Reversal mid-stroke (at 104-120) | keeps going ~100 ms (~21 counts), 5 counts back after 250-300 ms |
| Deployment threads, request → readback moving 5 counts | 261 ms median, 404 ms p90 (episode 5 log: 335 / 1,259 ms) |
| URCap reported position updates | every 50 ms (20 Hz); polled at 30 Hz it changes every 33 or 66 ms |

Intermediate requests stop where requested, in air:

| From → request | Stopped at | Settled |
| --- | --- | --- |
| 3 → 50 | 50 | 226 ms |
| 50 → 92 | 92 | 174 ms |
| 92 → 150 | 150 | 223 ms |
| 150 → 92 | 92 | 271 ms |
| 92 → 30 | 30 | 270 ms |
| 30 → 120 | 120 | 319 ms |
| 120 → 3 | 3 | 418 ms |

## What this means

- The delay is the gripper, not the software: commands reach it in ~1 ms. Speed 255 is its maximum (Robotiq specifies
  ~150 mm/s over the 85 mm stroke); nothing on our side makes a stroke faster. Talking Modbus RTU directly instead of
  through the URCap could at most shorten the 63-109 ms dead time and the 20 Hz readback, not the motion.
- Fully open / fully closed commands (`contact_open_close`) make every switch a full 0.7 s stroke; a policy switching
  every few steps leaves the fingers mid-stroke. Position requests near the trained finger target (`as_trained`) are
  short moves that settle in 0.17-0.32 s, and the Robotiq stops where they ask.
- The simulated finger is ~3-4x faster than the hardware's maximum and has no dead time (the task has no gripper timing
  model). Training with the measured behaviour (speed limit, ~65-110 ms dead time, slow reversal) is the lasting fix.
