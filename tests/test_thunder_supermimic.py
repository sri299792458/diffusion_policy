"""CPU checks for the SuperMimic state-policy interface on Thunder (no robot, camera, gripper or simulator).

Fixture tests/thunder_supermimic_contract_fixture.npz: 8 envs x 200 policy steps of the simulator running the EMA policy
of r311_cg_native_flip2/model_009000.pt on the `official_loose` task (recorded by thunder_supermimic_record_sim_trace.py,
cut by thunder_supermimic_make_fixture.py; every env crosses one episode reset). It holds the env's 175 actor inputs, the
raw robot / cube / table states they were computed from, the actions, and the arm and gripper targets the env made of
them.

Environment variables:
  THUNDER_SUPERMIMIC_TRACE       a full trace (.npz of the recorder) to run the same checks on instead of the fixture
  THUNDER_SUPERMIMIC_CHECKPOINT  the checkpoint (.pt) or exported policy (.npz) for the policy checks; default: the path
                                 stored in the trace. The policy checks are skipped when it cannot be read.
Run with `pytest -s` to see the measured maximum errors.
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.modules.setdefault('rtde_control', SimpleNamespace(RTDEControlInterface=object))
sys.modules.setdefault('rtde_receive', SimpleNamespace(RTDEReceiveInterface=object))
try:                                           # shared-memory dependency of the controller module (import only)
    import atomics  # noqa: F401
except ImportError:
    sys.modules['atomics'] = SimpleNamespace(atomicview=None, MemoryOrder=None, UINT=None)
from diffusion_policy.real_world import rtde_interpolation_controller as C  # noqa: E402
from diffusion_policy.real_world import ur5e_kinematics as kin  # noqa: E402
from diffusion_policy.real_world.thunder_state_policy import frames as F  # noqa: E402
from diffusion_policy.real_world.thunder_state_policy import obs as O  # noqa: E402
from diffusion_policy.real_world.thunder_state_policy import r214 as R  # noqa: E402
from diffusion_policy.real_world.thunder_state_policy import supermimic as SM  # noqa: E402

TRACE_PATH = Path(os.environ.get('THUNDER_SUPERMIMIC_TRACE') or Path(__file__).resolve().parent / 'thunder_supermimic_contract_fixture.npz')
Z = np.load(TRACE_PATH)
META = json.loads(str(Z['meta']))
CHECKPOINT = Path(os.environ.get('THUNDER_SUPERMIMIC_CHECKPOINT') or META['ckpt'])
MANIFEST = R.load_manifest()
UP = np.asarray(MANIFEST['scene_in_base_link']['world_up'], dtype=float)
N, T = Z['done'].shape
MEASURED = {}


def f64(key):
    return Z[key].astype(np.float64)


def in_base_link(name):
    """Pose of wrist / ins / rec in the robot's base_link, from the recorded world poses."""
    return O.subtract_frame_transforms(f64('root_p'), f64('root_q'), f64(f'{name}_p'), f64(f'{name}_q'))


WRIST_P, WRIST_Q = in_base_link('wrist')
INS_P, INS_Q = in_base_link('ins')
REC_P, REC_Q = in_base_link('rec')
# table top along world up (+z of the simulator's world), measured from the base_link origin
TABLE_HEIGHT = f64('table_p')[..., 2] + META['table_top_offset'] - f64('root_p')[..., 2]
FIRST = np.zeros((N, T), dtype=bool)           # first step of an episode: the start of the trace or the step after a reset
FIRST[:, 0] = True
FIRST[:, 1:] = Z['done'][:, :-1]
SCALE = np.asarray(META['arm']['scale'], dtype=float)


def rotation_angle(qa, qb):
    """Angle (rad) between two rotations given as quaternions (atan2 form: accurate for small angles, unlike arccos)."""
    rel = O.quat_mul(O.quat_inv(qa), qb)
    return 2 * np.arctan2(np.linalg.norm(rel[..., 1:], axis=-1), np.abs(rel[..., 0]))


def tearDownModule():
    print(f"\nMeasured on {TRACE_PATH.name} ({N} envs x {T} steps, {int(Z['done'].sum())} resets):")
    for key, value in MEASURED.items():
        print(f"  {key}: {value}")


def with_thunder_calibration(test):
    def run(self):
        saved = (kin.CALIBRATED_JOINTS, kin.LINK_INERTIAS)
        try:
            C.install_kinematics_calibration(R.load_calibration())
            test(self)
        finally:
            kin.CALIBRATED_JOINTS, kin.LINK_INERTIAS = saved
    return run


def rebuilt_observations(wrist_p, wrist_q, table_height):
    """The deployment loop's observation for every step of the trace: history reset at each episode start, previous
    action = the action executed one step earlier (zero at an episode start), table height = the episode's."""
    out = np.zeros((N, T, SM.OBS_DIM))
    for e in range(N):
        history = SM.ObservationHistory()
        for t in range(T):
            if FIRST[e, t]:
                history.reset()
                last_action = np.zeros(7)
            terms = SM.frame_terms(last_action, f64('joint_pos')[e, t, 6:], wrist_p[e, t], wrist_q[e, t], INS_P[e, t],
                                   INS_Q[e, t], REC_P[e, t], REC_Q[e, t], UP, table_height[e, t])
            out[e, t] = history.push(terms)
            last_action = f64('action')[e, t]
    return out


def term_slices():
    out, start = {}, 0
    for name, dim in SM.TERMS:
        out[name] = slice(start, start + SM.HISTORY * dim)
        start += SM.HISTORY * dim
    return out


class InterfaceTests(unittest.TestCase):
    def test_trace_was_recorded_with_the_interface_this_module_declares(self):
        self.assertEqual(META['policy_terms'], [name for name, _ in SM.TERMS])
        self.assertEqual([d[0] for d in META['policy_term_dims']], [SM.HISTORY * dim for _, dim in SM.TERMS])
        self.assertEqual(META['history_length'], SM.HISTORY)
        self.assertEqual(Z['obs'].shape[-1], SM.OBS_DIM)
        self.assertEqual(tuple(META['arm']['scale']), SM.ARM_SCALE)
        self.assertEqual(META['arm']['action_frame'], 'body')
        self.assertEqual(META['arm']['body_name'], 'wrist_3_link')
        self.assertEqual((META['arm']['pose_error_clip_pos'], META['arm']['pose_error_clip_rot']), SM.POSE_ERROR_CLIP)
        self.assertEqual(META['step_dt'], SM.POLICY_DT)
        self.assertEqual(tuple(META['joint_names'][6:]), SM.GRIPPER_JOINT_NAMES)
        self.assertEqual(META['joint_names'][:6], list(O.SIM_JOINT_NAMES[:6]))
        self.assertEqual(META['gripper']['mode'], 'continuous')
        # the deployment controller's defaults are the training controller: gains, error clip, torque limits
        self.assertEqual(META['arm']['motion_stiffness'], [1000.0] * 3 + [50.0] * 3)
        self.assertEqual(META['arm']['motion_damping_ratio'], [1.0] * 6)
        self.assertEqual(META['arm']['torque_limit'], [150.0, 150.0, 150.0, 28.0, 28.0, 28.0])
        self.assertTrue(Z['done'].sum(axis=1).min() >= 1)                          # every env crosses a reset

    def test_scene_constants_of_the_real_system_are_inside_the_simulated_range(self):
        up = O.quat_apply(O.quat_inv(f64('root_q')), np.array([0.0, 0.0, 1.0]))
        np.testing.assert_allclose(up, np.broadcast_to(UP, up.shape), atol=1e-6)     # base_link +y is world up
        table = MANIFEST['scene_in_base_link']['table_top_y_m']
        MEASURED['simulated table top along up from base_link (m), min / max'] = (round(float(TABLE_HEIGHT.min()), 4),
                                                                                   round(float(TABLE_HEIGHT.max()), 4))
        self.assertTrue(TABLE_HEIGHT.min() - 2e-3 < table < TABLE_HEIGHT.max() + 2e-3)
        # the table height is redrawn at a reset and constant within an episode
        within = np.abs(np.diff(TABLE_HEIGHT, axis=1))[~FIRST[:, 1:]]
        self.assertLess(within.max(), 1e-6)

    def test_observation_builder_reproduces_the_simulator_across_resets(self):
        rebuilt = rebuilt_observations(WRIST_P, WRIST_Q, TABLE_HEIGHT)
        error = np.abs(rebuilt - Z['obs'])
        MEASURED['(i) observation rebuilt from recorded poses, max abs error'] = f"{error.max():.2e}"
        for name, sl in term_slices().items():
            MEASURED[f'      {name}'] = f"{error[..., sl].max():.2e}"
        self.assertLess(error.max(), 2e-6)
        # the steps right after a reset are part of that: all five slots hold the first frame, previous action zero
        first = Z['obs'][FIRST]
        self.assertGreater(len(first), N)
        for name, sl in term_slices().items():
            frames = first[:, sl].reshape(len(first), SM.HISTORY, -1)
            np.testing.assert_array_equal(frames, np.repeat(frames[:, -1:], SM.HISTORY, axis=1))
        np.testing.assert_array_equal(first[:, term_slices()['prev_actions']], 0.0)
        self.assertLess(np.abs(rebuilt[FIRST] - first).max(), 2e-6)

    def test_previous_action_is_the_raw_executed_action(self):
        newest = Z['obs'][..., term_slices()['prev_actions']].reshape(N, T, SM.HISTORY, 7)[:, :, -1]
        np.testing.assert_array_equal(newest[:, 1:][~FIRST[:, 1:]], Z['action'][:, :-1][~FIRST[:, 1:]])
        self.assertGreater(np.abs(Z['action'][..., 6]).max(), 1.0)     # raw: not clamped to the gripper's [-1, 1] range

    @with_thunder_calibration
    def test_observation_from_joint_angles_like_the_real_loop(self):
        """The real loop has no wrist pose, only joint angles: wrist pose = calibrated forward kinematics."""
        q = f64('joint_pos')[..., :6]
        wrist_p, wrist_q = np.zeros((N, T, 3)), np.zeros((N, T, 4))
        for e in range(N):
            for t in range(T):
                wrist_p[e, t], wrist_q[e, t] = kin.get_ee_pose(q[e, t])
        MEASURED['calibrated FK vs simulator wrist: max position error (mm)'] = round(float(np.linalg.norm(wrist_p - WRIST_P, axis=-1).max()) * 1000, 4)
        angle = rotation_angle(wrist_q, WRIST_Q)
        MEASURED['calibrated FK vs simulator wrist: max rotation error (mrad)'] = round(float(angle.max()) * 1000, 4)
        error = np.abs(rebuilt_observations(wrist_p, wrist_q, TABLE_HEIGHT) - Z['obs'])
        MEASURED['(i) observation from joint angles (calibrated FK), max abs error'] = f"{error.max():.2e}"
        self.assertLess(np.linalg.norm(wrist_p - WRIST_P, axis=-1).max(), 1e-5)
        self.assertLess(angle.max(), 1e-5)
        self.assertLess(error.max(), 1e-5)

    def test_gripper_joint_table_holds_for_this_simulator(self):
        """r214.GripperMap builds the six observed gripper joints from the Robotiq position through finger_joint."""
        gmap = R.GripperMap(MANIFEST)
        joints = f64('joint_pos')[..., 6:].reshape(-1, 6)
        predicted = np.stack([np.interp(joints[:, 0], table[:, 0], table[:, 1]) for table in gmap.linkage], axis=1)
        error = np.abs(predicted - joints)
        MEASURED['gripper linkage joints from finger_joint: p99 / max abs error (rad)'] = (round(float(np.percentile(error, 99)), 4),
                                                                                         round(float(error.max()), 4))
        self.assertLess(np.percentile(error, 99), 0.02)
        self.assertEqual(gmap.sim_joints(92).shape, (6,))


class ArmActionTests(unittest.TestCase):
    def targets(self, wrist_p, wrist_q):
        pos, quat = np.zeros((N, T, 3)), np.zeros((N, T, 4))
        for e in range(N):
            for t in range(T):
                pos[e, t], quat[e, t] = SM.wrist_frame_target(wrist_p[e, t], wrist_q[e, t], f64('action')[e, t, :6] * SCALE)
        return pos, quat

    def test_scaled_action_is_the_recorded_one(self):
        self.assertLess(np.abs(f64('action')[..., :6] * SCALE - Z['arm_scaled']).max(), 1e-6)

    def test_target_equals_the_simulators_osc_target(self):
        """Steps that end an episode are left out: there the env has already reset its target."""
        pos, quat = self.targets(WRIST_P, WRIST_Q)
        keep = ~Z['done']
        pos_error = np.abs(pos - Z['des_p'])[keep].max()
        angle = rotation_angle(quat, f64('des_q'))[keep]
        quat_error = np.minimum(np.abs(quat - Z['des_q']).max(-1), np.abs(quat + Z['des_q']).max(-1))[keep].max()
        MEASURED['(iii) arm target vs simulator OSC target (base_link): max position error (m)'] = f"{pos_error:.2e}"
        MEASURED['(iii) arm target vs simulator OSC target (base_link): max quaternion component error'] = f"{quat_error:.2e}"
        self.assertLess(pos_error, 2e-6)
        self.assertLess(quat_error, 2e-6)
        self.assertLess(angle.max(), 2e-6)
        offset = np.abs(pos - WRIST_P)[keep]
        MEASURED['commanded target offset from the wrist: p50 / p99 / max per component (m)'] = tuple(np.percentile(offset, [50, 99, 100]).round(3))
        MEASURED['share of steps commanding beyond the 0.05 m / 0.3 rad error clip'] = (
            round(float((np.abs(Z['arm_scaled'][..., :3]).max(-1) > 0.05).mean()), 3),
            round(float((np.abs(Z['arm_scaled'][..., 3:]).max(-1) > 0.3).mean()), 3))

    def test_target_moves_in_the_simulators_world_direction(self):
        """World frame = the simulator's (z up). Simulator side: the delta applied in the recorded world pose of the
        wrist. Deployment side: target computed in base_link, then taken to the world with the recorded base pose."""
        pos, quat = self.targets(WRIST_P, WRIST_Q)
        mine_world = f64('root_p') + O.quat_apply(f64('root_q'), pos)
        scaled = f64('action')[..., :6] * SCALE
        sim_world = f64('wrist_p') + O.quat_apply(f64('wrist_q'), scaled[..., :3])
        error = np.abs(mine_world - sim_world).max()
        MEASURED['(iii) target position in the world vs wrist-frame delta applied in the world: max error (m)'] = f"{error:.2e}"
        self.assertLess(error, 5e-6)                              # float32 world coordinates of env origins up to ~20 m
        mine_step, sim_step = mine_world - f64('wrist_p'), sim_world - f64('wrist_p')
        big = np.linalg.norm(sim_step, axis=-1) > 1e-3
        cosine = np.sum(mine_step * sim_step, axis=-1)[big] / (np.linalg.norm(mine_step, axis=-1) * np.linalg.norm(sim_step, axis=-1))[big]
        MEASURED['(iii) cosine between deployment and simulator world displacement: min'] = f"{cosine.min():.9f}"
        self.assertGreater(cosine.min(), 1 - 1e-6)
        mine_rot = O.quat_mul(f64('root_q'), quat)
        sim_rot = O.quat_mul(f64('root_q'), f64('des_q'))
        keep = ~Z['done']
        self.assertLess(np.minimum(np.abs(mine_rot - sim_rot).max(-1), np.abs(mine_rot + sim_rot).max(-1))[keep].max(), 2e-6)

    def test_each_action_axis_moves_along_its_wrist_axis(self):
        """A unit action on axis k: translation of scale[k] along wrist axis k, or a right-handed turn of scale[k] rad
        about wrist axis k, seen in base_link, in the world, and in the UR controller's Base frame."""
        e, t = 0, 7
        wrist_p, wrist_q = WRIST_P[e, t], WRIST_Q[e, t] / np.linalg.norm(WRIST_Q[e, t])
        wrist_T = F.pos_quat_to_matrix(wrist_p, wrist_q)
        root_R = F.pos_quat_to_matrix(np.zeros(3), f64('root_q')[e, t])[:3, :3]
        world_wrist_R = F.pos_quat_to_matrix(np.zeros(3), f64('wrist_q')[e, t])[:3, :3]
        np.testing.assert_allclose(root_R @ wrist_T[:3, :3], world_wrist_R, atol=1e-6)
        for k in range(6):
            for sign in (1.0, -1.0):
                action = np.zeros(6)
                action[k] = sign
                pos, quat = SM.wrist_frame_target(wrist_p, wrist_q, action * SM.ARM_SCALE)
                target_T = F.pos_quat_to_matrix(pos, quat)
                step = pos - wrist_p
                turn = wrist_T[:3, :3].T @ target_T[:3, :3]              # rotation of the target seen from the wrist
                if k < 3:
                    np.testing.assert_allclose(step, sign * SM.ARM_SCALE[k] * wrist_T[:3, k], atol=1e-12)
                    np.testing.assert_allclose(root_R @ step, sign * SM.ARM_SCALE[k] * world_wrist_R[:, k], atol=1e-7)
                    np.testing.assert_allclose(turn, np.eye(3), atol=1e-12)
                    # UR controller Base = base_link turned 180 deg about z: the same motion has x and y negated there
                    np.testing.assert_allclose(F.R_180Z @ step, [-step[0], -step[1], step[2]], atol=0)
                else:
                    np.testing.assert_allclose(step, 0, atol=1e-12)
                    axis = np.zeros(3)
                    axis[k - 3] = 1.0
                    angle = sign * SM.ARM_SCALE[k]
                    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                    expected = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
                    np.testing.assert_allclose(turn, expected, atol=1e-12)

    @with_thunder_calibration
    def test_real_arm_path_joint_angles_to_controller_target(self):
        """What eval_state_policy.py does: wrist pose from the joint angles (calibrated FK, which already turns UR's Base
        frame by 180 deg about z into base_link), wrist-frame target, axis-angle encoding for RealEnv, quaternion again
        in exec_actions. Compared with the simulator's OSC target, and with the same computation done in UR's Base frame."""
        q = f64('joint_pos')[..., :6]
        keep = ~Z['done']
        pos_error, rot_error, frame_error, encode_error = 0.0, 0.0, 0.0, 0.0
        for e in range(N):
            for t in range(0, T, 3):
                if not keep[e, t]:
                    continue
                scaled = f64('action')[e, t, :6] * SCALE
                wpos, wquat = kin.get_ee_pose(q[e, t])
                pos, quat = SM.wrist_frame_target(wpos, wquat, scaled)
                sent = kin.axis_angle_to_quat(kin.quat_to_axis_angle(quat))             # eval script -> RealEnv.exec_actions
                encode_error = max(encode_error, float(min(np.abs(sent - quat).max(), np.abs(sent + quat).max())))
                pos_error = max(pos_error, float(np.linalg.norm(pos - Z['des_p'][e, t])))
                rot_error = max(rot_error, float(rotation_angle(sent, f64('des_q')[e, t])))
                # the same in the UR controller's Base frame (FK without the 180 deg turn), brought to base_link
                T_ur, _ = kin.forward_kinematics_calibrated(q[e, t], apply_base_rotation=False)
                ur_pos, ur_quat = SM.wrist_frame_target(T_ur[:3, 3], kin.matrix_to_quat(T_ur[:3, :3]), scaled)
                T_back = F.T_BASELINK_URBASE @ F.pos_quat_to_matrix(ur_pos, ur_quat)
                frame_error = max(frame_error, float(np.abs(T_back - F.pos_quat_to_matrix(pos, quat)).max()))
                # and the wrist is displaced with x and y negated between the two frames
                np.testing.assert_allclose(F.R_180Z @ (ur_pos - T_ur[:3, 3]), pos - wpos, atol=1e-12)
        MEASURED['(iii) real arm path (FK from joints) vs simulator OSC target: max position error (mm)'] = round(pos_error * 1000, 4)
        MEASURED['(iii) real arm path (FK from joints) vs simulator OSC target: max rotation error (mrad)'] = round(rot_error * 1000, 4)
        MEASURED['(iii) target computed in UR Base then turned 180 deg vs computed in base_link: max matrix error'] = f"{frame_error:.1e}"
        MEASURED['(iii) axis-angle encoding of the target for RealEnv: max quaternion error'] = f"{encode_error:.1e}"
        self.assertLess(pos_error, 1e-5)
        self.assertLess(rot_error, 1e-5)
        self.assertLess(frame_error, 1e-9)
        self.assertLess(encode_error, 1e-7)

    def test_controller_pose_error_and_clip_are_the_training_ones(self):
        """RTDEInterpolationController: error = [target - position, axis-angle of target * current^-1], each component
        clipped to 0.05 m / 0.3 rad. Training: RelCartesianOSCAction.apply_actions with pose_error_clip (same formula)."""
        controller = C.RTDEInterpolationController.__new__(C.RTDEInterpolationController)
        sig = __import__('inspect').signature(C.RTDEInterpolationController.__init__).parameters
        self.assertEqual((sig['osc_error_delta_pos'].default, sig['osc_error_delta_rot'].default), SM.POSE_ERROR_CLIP)
        self.assertEqual((sig['osc_kp_pos'].default, sig['osc_kp_rot'].default), (1000.0, 50.0))
        del controller
        worst = 0.0
        for e in range(N):
            for t in range(0, T, 5):
                target = SM.wrist_frame_target(WRIST_P[e, t], WRIST_Q[e, t], f64('action')[e, t, :6] * SCALE)
                real = kin.compute_pose_error(WRIST_P[e, t], WRIST_Q[e, t], *target)
                real[:3] = np.clip(real[:3], -0.05, 0.05)
                real[3:] = np.clip(real[3:], -0.3, 0.3)
                rotation = O.axis_angle_from_quat(O.quat_mul(target[1], O.quat_inv(WRIST_Q[e, t])))
                sim = np.concatenate([np.clip(target[0] - WRIST_P[e, t], -0.05, 0.05), np.clip(rotation, -0.3, 0.3)])
                worst = max(worst, float(np.abs(real - sim).max()))
        MEASURED['(iii) clipped pose error: real controller formula vs training formula, max difference'] = f"{worst:.1e}"
        self.assertLess(worst, 1e-6)


class GripperActionTests(unittest.TestCase):
    def setUp(self):
        self.gmap = R.GripperMap(MANIFEST)
        g = META['gripper']
        self.command = SM.GripperCommand(self.gmap, g['open_command'][0], g['close_command'][0], g['mode'])

    def test_finger_target_equals_the_simulators(self):
        raw = f64('action')[..., 6].reshape(-1)
        mine = np.array([self.command.finger_target(r) for r in raw])
        error = np.abs(mine - Z['finger_target'].reshape(-1)).max()
        MEASURED['gripper finger target vs simulator, max abs error (rad)'] = f"{error:.1e}"
        self.assertLess(error, 1e-6)
        MEASURED['share of steps with the raw gripper action outside [-1, 1]'] = round(float((np.abs(raw) > 1).mean()), 3)

    def test_robotiq_request(self):
        self.assertEqual(self.command.request(1.0), (0.0, 0))                    # raw +1 and beyond: fully open
        self.assertEqual(self.command.request(3.0), (0.0, 0))
        closed = META['gripper']['close_command'][0]
        self.assertEqual(self.command.request(-1.0), (closed, 255))              # raw -1 and beyond: fully closed
        self.assertEqual(self.command.request(-6.0), (closed, 255))
        target, request = self.command.request(0.0)                              # half way: 0.410 rad
        self.assertAlmostEqual(target, closed / 2)
        self.assertEqual(request, int(round(np.interp(closed / 2, self.gmap.finger, self.gmap.real))))
        requests = [self.command.request(r)[1] for r in np.linspace(1.5, -1.5, 301)]
        self.assertTrue(all(b >= a for a, b in zip(requests, requests[1:])))     # more negative never opens
        # the request whose finger angle is the 60 mm cube's contact angle sits at the measured contact position
        contact_raw = 1 - 2 * self.gmap.finger[1] / closed
        self.assertEqual(self.command.request(contact_raw)[1], int(self.gmap.real[1]))
        self.assertFalse(self.command.grips_cube(self.command.request(contact_raw + 0.05)[1]))
        self.assertTrue(self.command.grips_cube(self.command.request(contact_raw - 0.05)[1]))

    def test_contact_open_close_execution(self):
        """contact_open_close: only fully open (0) or fully closed (255) requests; closed exactly when the trained finger
        target is past the 60 mm cube's contact angle (raw < 0.2968 for open 0 / closed 0.8203)."""
        cmd = SM.GripperCommand(self.gmap, self.command.open_rad, self.command.closed_rad, self.command.mode,
                                execute='contact_open_close')
        for raw in np.linspace(-3.0, 3.0, 6001):
            closed = self.command.finger_target(raw) > self.gmap.finger[1]
            target, request = cmd.request(raw)
            self.assertEqual(request, 255 if closed else 0)
            self.assertEqual(target, cmd.closed_rad if closed else cmd.open_rad)
            self.assertEqual(cmd.finger_target(raw), target)
            self.assertEqual(cmd.grips_cube(request), closed)
        switch = 1 - 2 * (self.gmap.finger[1] - cmd.open_rad) / (cmd.closed_rad - cmd.open_rad)
        self.assertAlmostEqual(switch, 0.2968, places=3)
        self.assertEqual(cmd.request(switch - 1e-6)[1], 255)
        self.assertEqual(cmd.request(switch + 1e-6)[1], 0)
        with self.assertRaises(ValueError):
            SM.GripperCommand(self.gmap, 0.0, 0.82, 'continuous', execute='half')

    def test_binary_checkpoints_switch_at_zero(self):
        binary = SM.GripperCommand(self.gmap, 0.0, 0.82, 'binary')
        self.assertEqual(binary.request(0.3)[1], 0)
        self.assertEqual(binary.request(-0.01), (0.82, 255))

    def test_holding_follows_contact_and_request(self):
        tracker = SM.HoldingTracker(self.gmap)
        self.assertFalse(tracker.update(40, 0, 255))                 # closing, still moving
        self.assertTrue(tracker.update(92, 2, 255))                  # stopped on the cube
        self.assertTrue(tracker.update(92, 0, 200))                  # request changed: the Robotiq reports moving, still held
        self.assertTrue(tracker.update(93, 2, 200))
        self.assertFalse(tracker.update(92, 2, 60))                  # asked to open from where the fingers are
        self.assertFalse(tracker.update(60, 3, 60))
        self.assertFalse(tracker.update(222, 2, 255))                # closed on nothing (near the empty-closed position)
        self.assertFalse(tracker.update(120, 3, 120))                # reached a partial request without contact

    def test_grasp_hold_with_position_requests(self):
        pose = (np.array([0.1, 0.2, 0.3]), np.array([1.0, 0.0, 0.0, 0.0]))
        hold = SM.GraspHold(1.0, self.command, closed=False)
        self.assertIsNone(hold.update(40, 5, 3, 0.0, *pose))                     # below the cube contact position: no hold
        held = hold.update(200, 30, 0, 0.1, *pose)                               # first request that grips the cube
        np.testing.assert_array_equal(held[0], pose[0])
        self.assertIsNotNone(hold.update(210, 80, 0, 0.2, pose[0] + 1, pose[1]))
        self.assertIsNone(hold.update(210, 92, 2, 0.3, *pose))
        self.assertEqual(hold.ended, 'contact')
        hold = SM.GraspHold(1.0, self.command, closed=False)
        self.assertIsNotNone(hold.update(120, 60, 0, 0.0, *pose))
        self.assertIsNone(hold.update(120, 120, 3, 0.1, *pose))                  # reached a partial request, nothing there
        self.assertEqual(hold.ended, 'closed empty')
        hold = SM.GraspHold(0.0, self.command, closed=False)
        self.assertIsNone(hold.update(255, 30, 0, 0.0, *pose))                   # disabled


class FakeGripper:
    def __init__(self, delay=0.0):
        self.moves, self.delay = [], delay

    def get_open_position(self):
        return 3

    def get_closed_position(self):
        return 226

    def move(self, position, speed, force):
        time.sleep(self.delay)
        self.moves.append((position, speed, force))
        return True, position


def wait_for(condition, timeout=2.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.002)
    return condition()


class ControllerGripperTests(unittest.TestCase):
    def test_binary_commands_are_sent_exactly_as_before(self):
        """The loop's earlier code, kept here, against GripperCommander for the same sequence of commands."""
        rng = np.random.default_rng(0)
        closes = rng.random(400) < 0.5
        old = FakeGripper()
        state = 'open'
        old_at = []
        for i, close in enumerate(closes):
            if close and state == 'open':
                old.move(old.get_closed_position(), 128, 0)
                state = 'closed'
                old_at.append(i)
            elif not close and state == 'closed':
                old.move(old.get_open_position(), 128, 0)
                state = 'open'
                old_at.append(i)
        new = FakeGripper()
        commander = C.GripperCommander(new, 128, 0)
        new_at = []
        for i, close in enumerate(closes):
            before = len(new.moves)
            commander.update(bool(close))
            if len(new.moves) != before:
                new_at.append(i)
        self.assertEqual(new.moves, old.moves)
        self.assertEqual(new_at, old_at)
        self.assertIsNone(commander.writer)                          # no thread unless position requests are used

    def test_position_requests_go_out_when_they_change(self):
        gripper = FakeGripper()
        commander = C.GripperCommander(gripper, 128, 0)
        try:
            for _ in range(50):
                commander.update(False, 120.4)                       # the control loop repeats the newest command
            self.assertTrue(wait_for(lambda: gripper.moves == [(120, 128, 0)]))
            commander.update(False, 300.0)
            self.assertTrue(wait_for(lambda: gripper.moves == [(120, 128, 0), (255, 128, 0)]))
            commander.update(True, -4.0)
            self.assertTrue(wait_for(lambda: len(gripper.moves) == 3))
            self.assertEqual(gripper.moves[-1], (0, 128, 0))
            time.sleep(0.05)
            self.assertEqual(len(gripper.moves), 3)
        finally:
            commander.stop()

    def test_binary_command_after_requests_is_sent_and_stays_last(self):
        gripper = FakeGripper(delay=0.02)
        commander = C.GripperCommander(gripper, 128, 0)
        try:
            commander.update(False, 100)
            commander.update(False, 110)                             # may still be waiting when the binary command comes
            commander.update(False)                                  # binary open: sent although the old state was 'open'
            self.assertEqual(gripper.moves[-1], (3, 128, 0))
            time.sleep(0.1)
            self.assertEqual(gripper.moves[-1], (3, 128, 0))         # no late request after it
            commander.update(True)
            self.assertEqual(gripper.moves[-1], (226, 128, 0))
            commander.update(True, 110)                              # the same request again is sent again
            self.assertTrue(wait_for(lambda: gripper.moves[-1] == (110, 128, 0)))
        finally:
            commander.stop()

    def test_queue_field(self):
        self.assertTrue(np.isnan(C.gripper_position_field(None)[0]))
        self.assertIsNone(C.requested_gripper_position({'gripper_position': C.gripper_position_field(None)}))
        self.assertIsNone(C.requested_gripper_position({'close_gripper': np.array([True])}))     # senders without the field
        self.assertEqual(C.requested_gripper_position({'gripper_position': C.gripper_position_field(92)}), 92.0)


class ControllerLoopGripperTests(unittest.TestCase):
    def test_control_loop_sends_binary_commands_and_position_requests(self):
        """RTDEInterpolationController.run() with RTDE, the Robotiq and the queue replaced by fakes (the harness of
        tests/test_high_rate_log.py): binary commands go out from the loop that read them, as before; position requests
        go out through the writer thread; a command without the gripper_position field is a binary command."""
        import threading
        from unittest.mock import patch
        import test_high_rate_log as HL

        moves = []

        class Gripper(HL.FakeGripper):
            def move(self, position, speed, force):
                moves.append((HL.FAKE['queue'].loop, position, speed, force))

        class Control(HL.FakeControl):
            def waitPeriod(self, t):
                time.sleep(0.004)                                    # lets the writer thread send between loops
                HL.FAKE['queue'].loop += 1

        def cmd(close, position='absent'):
            out = HL.command(C.Command.CartesianOSCControl, pos, quat, close=close)
            if position != 'absent':
                out['gripper_position'] = C.gripper_position_field(position)[0]
            return out

        ctrl = C.RTDEInterpolationController.__new__(C.RTDEInterpolationController)
        stiffness = np.array([1000.0] * 3 + [50.0] * 3)
        ctrl.__dict__.update(
            robot_ip='fake', gripper_port=0, frequency=500, soft_real_time=False, kinematics_calibration=None,
            payload_mass=1.04, payload_cog=[0, 0, 0.05], high_rate_log_dir=None, osc_Kp=np.diag(stiffness),
            osc_Kd=np.diag(2 * np.sqrt(stiffness)), osc_error_delta_pos=0.05, osc_error_delta_rot=0.3,
            torque_max=np.array([150.0] * 3 + [28.0] * 3), gripper_speed=128, gripper_force=0, verbose=False,
            joints_init=None, joints_init_speed=1.0, read_gripper_state=False, receive_keys=['ActualTCPForce'],
            ring_buffer=SimpleNamespace(put=lambda state: None), ready_event=threading.Event())
        pos, quat = C.get_ee_pose(np.array(R.START_JOINTS))
        HL.FAKE['queue'] = ctrl.input_queue = HL.FakeQueue({
            2: cmd(False),                       # binary open while open: nothing sent
            4: cmd(True),                        # binary close (no gripper_position field: an R214-era sender)
            8: cmd(True, None),                  # binary close again, field present and NaN: nothing sent
            12: cmd(False, 120.0),               # position requests
            22: cmd(False, 120.0),
            32: cmd(False, 60.4),
            42: cmd(True, None),                 # binary close after requests: sent again
            46: HL.command(C.Command.STOP)})
        control = Control()

        def make_control(*a, **k):
            return control
        make_control.FLAG_VERBOSE, make_control.FLAG_UPLOAD_SCRIPT = 1, 2
        with patch.object(C, 'RTDEControlInterface', make_control), patch.object(C, 'RTDEReceiveInterface', HL.FakeReceive), \
                patch.object(C, 'RobotiqGripper', Gripper):
            ctrl.run()
        self.assertEqual([m[1:] for m in moves], [(227, 128, 0), (120, 128, 0), (60, 128, 0), (227, 128, 0)])
        self.assertEqual(moves[0][0], 5)         # a command read at the end of loop 4 is sent in loop 5, as before
        self.assertEqual(moves[3][0], 43)
        self.assertTrue(13 <= moves[1][0] <= 15 and 33 <= moves[2][0] <= 35)


@unittest.skipUnless(CHECKPOINT.is_file(), f"policy file {CHECKPOINT} not available")
class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.policy = SM.load_policy(CHECKPOINT)
        except ImportError as exc:                                   # a .pt checkpoint needs torch
            raise unittest.SkipTest(f"cannot read {CHECKPOINT}: {exc}")
        cls.actions = np.stack([cls.policy(o) for o in Z['obs'].reshape(-1, SM.OBS_DIM)])

    def test_checkpoint_is_the_traced_one(self):
        self.assertEqual(self.policy.source.get('iteration'), META['iteration'])
        self.assertEqual(list(self.policy.scale), list(SM.ARM_SCALE))
        np.testing.assert_allclose(self.policy.up, UP)
        self.assertEqual(self.policy.gripper_mode, META['gripper']['mode'])
        self.assertEqual(self.policy.gripper_closed_rad, META['gripper']['close_command'][0])

    def test_policy_reproduces_the_training_packages_network(self):
        error = np.abs(self.actions - Z['action_fp32'].reshape(-1, 7))
        MEASURED['(ii) NumPy policy vs training package, FP32 forward: max abs error (raw action units)'] = f"{error.max():.2e}"
        self.assertLess(error.max(), 1e-4)

    def test_policy_against_the_executed_bf16_actions(self):
        """The simulator ran the policy under BF16 autocast (config amp); the difference is that rounding."""
        executed = Z['action'].reshape(-1, 7)
        error = np.abs(self.actions - executed)
        reference = np.abs(Z['action_fp32'].reshape(-1, 7) - executed)
        MEASURED['(ii) NumPy policy vs executed BF16 actions: max / p99 / median abs error'] = tuple(
            float(f"{v:.3g}") for v in (error.max(), np.percentile(error, 99), np.median(error)))
        MEASURED['      simulator FP32 vs its own BF16 actions: max abs error'] = f"{reference.max():.3g}"
        MEASURED['      largest raw action magnitude'] = f"{np.abs(executed).max():.1f}"
        self.assertLess(np.abs(error.max() - reference.max()), 1e-3)             # no more than the simulator's own rounding
        self.assertLess(error.max(), 0.3)
        self.assertLess(np.percentile(error / (np.abs(executed) + 1.0), 99), 0.03)

    def test_export_and_reload_without_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'policy.npz'
            exported = SM.export_policy(CHECKPOINT, out, Z['obs'][0, :32], Z['action_fp32'][0, :32]) \
                if CHECKPOINT.suffix != '.npz' else SM.load_policy(CHECKPOINT)
            np.testing.assert_array_equal(exported(Z['obs'][1, 5]), self.policy(Z['obs'][1, 5]))
            if CHECKPOINT.suffix != '.npz':
                self.assertLess(exported.source['check_max_abs_error'], 1e-4)
                self.assertEqual(len(exported.source['sha256']), 64)
                z = dict(np.load(out))
                z['check_action'] = z['check_action'] + 0.01             # a policy that no longer matches its check
                np.savez(Path(tmp) / 'bad.npz', **z)
                with self.assertRaises(RuntimeError):
                    SM.load_policy(Path(tmp) / 'bad.npz')

    def test_other_interfaces_are_refused(self):
        contract = json.loads(json.dumps(self.policy.contract))
        SM.check_contract(contract)
        for change in (lambda c: c['consts'].update(scale=[0.02, 0.02, 0.02, 0.02, 0.2, 0.02]),
                       lambda c: c['consts'].update(policy_terms=c['consts']['policy_terms'][::-1]),
                       lambda c: c.update(history=4),
                       lambda c: c['r311'].update(action_smoothing=0.5)):
            changed = json.loads(json.dumps(contract))
            change(changed)
            with self.assertRaises(ValueError):
                SM.check_contract(changed)


if __name__ == '__main__':
    unittest.main()
