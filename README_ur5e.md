# UR5e Real Robot Setup

This guide covers (1) configuring the UR5e and Robotiq 2F-85 for external control, and (2) Mello teleop for demos and verification.

---

## Part 1: UR5e and gripper configuration

The arm must be configured for external control so this codebase can send commands over RTDE. Do the following on the UR5e pendant.

### 1. Network and security (pendant)

* Switch to **Manual** mode → **Settings**.
* **System**: Enable **Remote Control** and **Constrained Freedrive**.
* **Security**: Leave **Restrict inbound network access to this subnet** and **Disable inbound access to additional interfaces** blank; under **Services**, enable all.
* **Network**: Set to **Static**. Example (adjust last octet for your robot):
  ```
  IP: 192.168.1.10   Subnet: 255.255.255.0   Gateway: 0.0.0.0   DNS: 0.0.0.0
  ```

### 2. PC network

* Connect the PC to the UR5e with Ethernet.
* Set the PC’s Ethernet IPv4 to **Manual**, same subnet, e.g. `192.168.1.11` / `255.255.255.0` (use a different last octet than the robot).
* Verify: `ping 192.168.1.10` (robot IP).

### 3. External Control URCap

* Install the [Universal Robots External Control URCap](https://github.com/UniversalRobots/Universal_Robots_ExternalControl_URCap) from a USB drive via the pendant.
* **Installation** → **URCaps** → **External Control**: set **Host IP** and **Host Name** to the PC’s IP (e.g. `192.168.1.11`), **Custom Port** `30004`.

### 4. Robotiq 2F-85 gripper

* Install the Robotiq gripper URCap from [Robotiq support](https://robotiq.com/support) (USB drive).
* **Installation** → **URCaps** → **Gripper** → **Scan**, then select and configure the 2F-85.

After this, the arm and gripper are ready for teleop and policy control.

---

## Part 2: Mello teleop

Teleoperate the UR5e with the Mello controller for demos and verification.

### Prerequisites

- Diffusion policy conda env activated (e.g. `conda activate robodiff`)
- UR5e powered on and reachable at `robot_ip`
- RealSense cameras connected (for demo recording)

### 1. Mello setup

**Calibrate Mello**

1. Place Mello in the calibration position as in the images below.
2. Hold that pose and press and hold the red button for a few seconds.

![Mello Calibration Position 1](readme_imgs/mello_calib_1.jpg)
![Mello Calibration Position 2](readme_imgs/mello_calib_2.jpg)

When calibration succeeds, the ZERO indicator on the screen turns green.

![Mello Zero Indicator](readme_imgs/mello_zero.jpg)

**Stream joint positions**

1. **USB permissions** (once per session or set udev rule):
   ```bash
   sudo chmod 777 /dev/serial/by-id/usb-M5Stack_Technology_Co.__Ltd_M5Stack_UiFlow_2.0_24587ce945900000-if00
   ```
2. **Start streaming**: Double-tap the red button. The streaming indicator on the screen turns green.

![Mello Streaming Indicator](readme_imgs/mello_streaming.jpg)

3. **Test connection**:
   ```bash
   python tests/test_mello.py
   ```
   Joint positions should print in real time.

### 2. Run teleop

From the diffusion_policy repo root:

```bash
python demo_real_robot.py -o <output_dir> --robot_ip <ur5e_ip>
```

Example:

```bash
python demo_real_robot.py -o /tmp/demo --robot_ip 192.168.1.10
```

- **Recording**: Focus the OpenCV window. Press **C** to start, **S** to stop, **Backspace** to drop the last episode, **Q** to quit.

### 3. If the robot stalls or feels sluggish

Tune the OSC gains:

```bash
python demo_real_robot.py -o <output_dir> --robot_ip <ur5e_ip> \
    --osc_kp_pos 1200 --osc_kp_rot 60
```

Defaults are `--osc_kp_pos 1000`, `--osc_kp_rot 50`. Increase in small steps until the arm follows the Mello smoothly without stalling.

For gripper open/close thresholds, edit `open_gripper` / `close_gripper` in `diffusion_policy/real_world/real_env.py`.

## SuperMimic state policy on Thunder

`eval_state_policy.py --policy supermimic --checkpoint <model.pt>` runs a SuperMimic policy (task variant `official_loose`,
continuous gripper) through the same loop as the R214 state policy; `--policy r214` (the default) is unchanged. Code:
`diffusion_policy/real_world/thunder_state_policy/supermimic.py`. Nothing here has been run on the robot.

```bash
python eval_state_policy.py -o <save_dir> --robot_ip 10.33.55.89 --camera_transform T_base_l515.json \
    --camera_transform_frame ur_base -j --policy supermimic --checkpoint <model.pt>
```

A `.pt` training checkpoint is read with torch (the training package and Isaac Sim are not needed). To run without torch,
export once: `supermimic.export_policy(<model.pt>, <policy.npz>, check_obs, check_action)` and pass the `.npz`.

### Interface (read from the task and training code, checked against a simulator trace)

Actor input, 175 numbers: 7 terms, each with its own 5-frame history (oldest first), concatenated term by term.

| term (per frame) | size | definition |
|---|---|---|
| `insertive_asset_in_receptive_asset_frame` | 6 | carried cube pose in the bottom cube's frame |
| `prev_actions` | 7 | previous raw policy output (not scaled, not clamped) |
| `joint_pos` | 6 | finger_joint, right_outer_knuckle, left_inner_finger, right_inner_finger, left_inner_finger_knuckle, right_inner_finger_knuckle (rad) |
| `insertive_asset_pose` | 6 | carried cube pose in the wrist_3_link frame |
| `receptive_asset_pose` | 6 | bottom cube pose in the wrist_3_link frame |
| `wrist_up` | 3 | world up expressed in the wrist_3_link frame |
| `wrist_height_above_table` | 1 | wrist_3_link origin above the table top along up (m) |

Poses are position (m) + axis-angle (rad, Isaac Lab `axis_angle_from_quat`). At the first step of an episode all five
slots of every term hold the first frame and `prev_actions` is zero. No noise is added in training. The policy
normalises its input itself: `(obs - mean) / (std + 0.01)`, then ELU layers 2048-1024-512-256 and a linear output (the
EMA weights, `agent.policy_ema`).

Action, 7 raw numbers (unbounded):

- Arm (6): pose delta in the wrist_3_link frame, scale (0.02, 0.02, 0.02, 0.02, 0.02, 0.2).
  Target position = wrist position + R_wrist (scale a)[0:3]; target rotation = wrist rotation x rotation((scale a)[3:6]).
  The target holds for one 0.1 s step. The controller clips each component of the pose error (base_link) to 0.05 m /
  0.3 rad every control loop, with gains 1000 / 50 and damping ratio 1: `RTDEInterpolationController`'s defaults.
- Gripper (1): finger_joint target = 0.8203 rad x clamp((1 - a) / 2, 0, 1): a >= +1 open, a <= -1 closed.
  On the robot the target becomes a Robotiq position request through the measured anchors of the R214 gripper map
  (0 / 0.2884 / 0.8194 rad <-> position 3 / 92 / 226), with fully open and fully closed sent as 0 and 255.

Because the delta is given in the wrist's own frame, the target is the same whether the wrist pose is expressed in
base_link (as here: calibrated FK of the joint angles) or in the UR controller's Base frame (base_link turned 180 deg
about z); in Base the same displacement has x and y negated.

`--supermimic_gripper contact_open_close` sends only fully closed (255) or fully open (0): closed exactly when the trained
finger target is past the angle where the fingers meet the 60 mm cube (0.2884 rad, raw a < 0.2968); the policy still gets its
raw action as the previous action. The default `as_trained` sends the trained target. Simulator check of
`r311_box_succopen_c15900/model_019000.pt` (4,096 held-out episodes, level cube; stacked at some step / stack standing with the
gripper open at the end): as trained 0.908 / 0.880, contact_open_close 0.908 / 0.874, a cut at a = 0 instead 0.894 / 0.856.
The training gripper had to be continuous for SuperMimic to learn (a binary switch gave the gripper no gradient); the
policy does not need in-between commands to run. It does switch more often than R214: with contact_open_close the command
changes between open and closed 9 times per episode (median; p90 25; 7.5% of steps) against R214's 3 (p90 11; 3.4%), and
the real Robotiq is slower than the simulated finger (R277: 0.735 rad/s), so the effect on the robot is not known.

### What the real system must supply that R214 did not need

- The table top height along world up, measured from the base_link origin, and world up in base_link, as policy inputs.
  Both come from the R214 manifest (`scene_in_base_link`: -0.62353 m, +y), where they were used only for cube tracking.
  Training draws the table height per episode between -0.634 and -0.614 m.
- A Robotiq position request every policy step instead of open / close (`RealEnv.exec_actions(gripper_positions=...)`,
  sent by a thread in the controller process), and the finger-angle -> Robotiq-position map above.
- The checkpoint. Its saved interface (terms, history, scale, gripper mode, world up) is checked at load.
- No longer policy inputs: arm joint angles and the wrist pose in base_link (joint angles are still needed for FK).

### Offline checks

```bash
python -m pytest -s tests/test_thunder_supermimic.py tests/test_thunder_state_policy_dry_run.py
```

`tests/thunder_supermimic_contract_fixture.npz` holds 8 envs x 200 steps (one reset each) of a simulator trace of
`r311_cg_native_flip2/model_009000.pt`. The policy checks read that checkpoint (or `THUNDER_SUPERMIMIC_CHECKPOINT`) and
are skipped when it is missing. `THUNDER_SUPERMIMIC_TRACE=<trace.npz>` runs the same checks on a full trace. To record
one (Isaac Lab environment, an idle GPU, about 2 minutes for 64 envs x 200 steps):

```bash
source /data/kanth042/datasets/umi_reset_from_defaults_20260911/302_supermimic_stack_a0_20261214/env.sh
CUDA_VISIBLE_DEVICES=<gpu> $PY tests/thunder_supermimic_record_sim_trace.py --headless --device cuda:0 \
    --ckpt <model.pt> --out <trace.npz>
python tests/thunder_supermimic_make_fixture.py <trace.npz>      # cuts the committed fixture
```

Measured on the full trace (64 envs x 200 steps, 64 resets; the fixture gives the same or smaller numbers):

| check | maximum error |
|---|---|
| 175 inputs rebuilt from the recorded robot / cube / table states, resets included | 8.9e-7 |
| same, wrist pose from the joint angles with Thunder's calibrated FK | 2.7e-6 |
| NumPy policy vs the training package's network in FP32 | 1.1e-5 (raw action units; actions reach 49) |
| NumPy policy vs the actions the simulator executed (BF16 autocast) | 0.21 (p99 0.07), equal to the simulator's own FP32-BF16 difference |
| arm target vs the simulator's OSC target, base_link | 2.7e-7 m, 2.8e-7 (quaternion) |
| target in the world vs the wrist-frame delta applied in the simulator's world | 2.2e-7 m, direction cosine 1.000000 |
| real arm path (FK from joints, axis-angle encoding for RealEnv) vs the simulator's target | 0.0015 mm, 0.002 mrad |
| clipped pose error, controller formula vs training formula | 3.6e-8 |
| finger target vs the simulator's | 3e-8 rad |

`tests/test_thunder_state_policy_dry_run.py` runs the script's loop against a fake robot, camera and gripper: the R214
branch sends the same commands and logs the same observations as the commit this branch was cut from, and the
SuperMimic branch's logged observations, commands and gripper requests equal the functions above.

### Not verified without hardware, and known differences

- **Far targets.** The traced policy commands a target beyond the error clip on 47% of steps in position and 34% in
  rotation (up to 0.98 m per base_link axis and 2.9 rad from the wrist); the clip, not the target, sets the motion, as in training. If the
  policy loop stalls, the controller keeps pulling toward the last target. The script sends the wrist's own pose as the
  target when the loop ends (stop key, time limit, error); there is no watchdog for a stalled loop.
- **Wrist joint range.** The simulated wrists stop at +-180 deg and the traced policy sits within 0.02 rad of a stop on
  28% of steps (83% of the traced envs at some step). The real wrists turn to +-360 deg, so the robot keeps turning where the simulation
  was blocked. The script logs `beyond_wrist_range` and ends the episode within 10 deg of +-360 deg; it does not
  imitate the stop.
- **BF16.** Training and the simulator evaluation run the policy under BF16 autocast; deployment runs the same weights
  without that rounding (difference above).
- **Robotiq position requests.** Where the Robotiq stops for an intermediate request, how its object status behaves
  when the request changes every 0.1 s (used by `supermimic.HoldingTracker` and `supermimic.GraspHold`), the socket
  latency of 10 requests per second, and the grip force (the simulated finger squeezes in proportion to how far the
  target is past contact, up to 2 N m; the Robotiq at force 0 applies its minimum force).
- **Gripper speed.** As for R214, the simulated gripper is faster than the Robotiq (the task has no gripper timing
  model); the grasp hold is kept with its R214 default.
- **Gripper joints.** The five linkage joints are computed from finger_joint with the R214 table: p99 error 0.012 rad on
  this trace, up to 0.18 rad during fast finger motion.
- Cube tracking, face relabelling, stack stop and stuck detection are the R214 ones, untested with these policies.
