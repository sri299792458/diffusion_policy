"""Dry run of eval_state_policy.py's policy loop without hardware: RealEnv, the L515 and AprilCube are replaced by fakes
that show a fixed scene (arm at the start joints, both cubes resting flat on the table, a gripper that goes where it is
told). A wiring check of the script, not a physics check.

  - R214: the script of this branch and the script of the commit it branched from (a899fae) send identical commands
    and log identical observations and actions.
  - SuperMimic (needs the checkpoint, as tests/test_thunder_supermimic.py): every logged observation equals the
    builder's output for the logged robot / gripper / cube readings, every command equals the wrist-frame target and
    Robotiq request of the logged action, and the wrist's own pose is sent as the target when the loop ends.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

REPO = Path(__file__).resolve().parent.parent
BASE_COMMIT = 'a899fae'                            # thunder-r214-state-policy when this branch was cut
STEPS = 12
TABLE = -0.62353
UP_Z_TO_BASE_Y = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])    # cube +Z -> base_link +y (world up on Thunder)
CUBES = {'receptive': np.array([-0.45, TABLE + 0.03, -0.10]), 'insertive': np.array([-0.35, TABLE + 0.03, 0.05])}
K = np.array([[900.0, 0, 32.0], [0, 900.0, 24.0], [0, 0, 1.0]])
T_BASE_CAMERA = np.eye(4)
T_BASE_CAMERA[:3, 3] = [-0.158, 0.122, -0.267]


def stub_missing(name):
    """Hardware / video libraries the script imports but this check never calls."""
    try:
        if importlib.util.find_spec(name) is not None:
            return
    except (ImportError, ValueError):
        pass
    module = MagicMock()
    module.__spec__ = ModuleSpec(name, None, origin=f'/nonexistent/{name}/__init__.py')
    module.__name__ = name
    sys.modules[name] = module


sys.modules.setdefault('rtde_control', SimpleNamespace(RTDEControlInterface=object))
sys.modules.setdefault('rtde_receive', SimpleNamespace(RTDEReceiveInterface=object))
try:
    import atomics  # noqa: F401
except ImportError:
    sys.modules['atomics'] = SimpleNamespace(atomicview=None, MemoryOrder=None, UINT=None)
for _name in ('pyrealsense2', 'threadpoolctl', 'av'):
    stub_missing(_name)
sys.path.insert(0, str(REPO))
try:
    import cv2  # noqa: E402
    import eval_state_policy as NEW  # noqa: E402
    from click.testing import CliRunner  # noqa: E402
    from diffusion_policy.real_world import ur5e_kinematics as kin  # noqa: E402
    from diffusion_policy.real_world.thunder_state_policy import obs as O  # noqa: E402
    from diffusion_policy.real_world.thunder_state_policy import r214 as R  # noqa: E402
    from diffusion_policy.real_world.thunder_state_policy import supermimic as SM  # noqa: E402
    IMPORT_ERROR = None
except Exception as exc:                            # e.g. zarr / click missing in this environment
    IMPORT_ERROR = exc

FIXTURE = Path(__file__).resolve().parent / 'thunder_supermimic_contract_fixture.npz'
CHECKPOINT = Path(os.environ.get('THUNDER_SUPERMIMIC_CHECKPOINT') or json.loads(str(np.load(FIXTURE)['meta']))['ckpt'])


class FakeDetector:
    def __init__(self, name):
        T = np.eye(4)
        T[:3, :3] = UP_Z_TO_BASE_Y
        T[:3, 3] = CUBES[name]
        self.T_cam = np.linalg.inv(T_BASE_CAMERA) @ T
        self.T_cam[:3, 3] *= 1000.0                                  # AprilCube reports millimetres

    def process_frame(self, image, timestamp=None):
        return dict(success=True, T=self.T_cam.copy(), predicted=False, n_tags=3, n_inliers=12, reproj_error=0.4, detections=[])


class FakeEnv:
    """Stands in for RealEnv: records what the script sends; the gripper is where the last command put it."""
    last = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.q = np.array(R.START_JOINTS, dtype=float)
        self.gripper_position, self.gripper_object = 3.0, 3
        self.sent, self.direct = [], []
        self.is_ready = True
        self.video_dir = Path(kwargs['output_dir']) / 'videos'
        self.video_capture_fps = 30
        self.replay_buffer = SimpleNamespace(n_episodes=0)
        width, height = kwargs['video_capture_resolution']
        self.image = np.zeros((height, width, 3), dtype=np.uint8)
        env = self
        self.robot = SimpleNamespace(
            is_alive=lambda: True, is_ready=True, osc_Kp=np.diag([1000.0] * 3 + [50.0] * 3),
            osc_Kd=np.diag(2 * np.sqrt([1000.0] * 3 + [50.0] * 3)), osc_error_delta_pos=0.05, osc_error_delta_rot=0.3,
            get_all_state=lambda: dict(robot_receive_timestamp=np.array([time.time()]), ActualQ=env.q[None].copy()),
            get_state=lambda: dict(ActualQ=env.q.copy()), reset_to_initial_position=lambda: None,
            cartesian_osc_control=lambda **kw: env.direct.append(kw))
        self.realsense = SimpleNamespace(
            is_ready=True, get_intrinsics=lambda: [K],
            get=lambda k=1: {0: dict(timestamp=np.array([time.time()]), color=env.image[None])})
        FakeEnv.last = self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_obs(self):
        return dict(arm_joint_pos=self.q[None].copy(), arm_joint_vel=np.zeros((1, 6)), tcp_force=np.zeros((1, 6)),
                    gripper_position=np.array([self.gripper_position]), gripper_object_status=np.array([self.gripper_object]),
                    gripper_state_timestamp=np.array([time.time()]), front_rgb=self.image[None], timestamp=np.array([time.time()]))

    def exec_actions(self, actions, timestamps, stages=None, obs_actions=None, gripper_positions=None):
        actions = np.array(actions, dtype=float)
        if gripper_positions is None:
            self.gripper_position = 226.0 if actions[-1, 6] < 0 else 3.0
        else:
            self.gripper_position = float(np.clip(gripper_positions[-1], 3, 226))
        self.sent.append(dict(actions=actions.copy(), obs_actions=np.array(obs_actions, dtype=float),
                              gripper_positions=None if gripper_positions is None else np.array(gripper_positions, dtype=float)))

    def start_episode(self, start_time=None):
        pass

    def end_episode(self):
        pass


class FastSleep:
    """The script's module-level `time` with its long start-up sleeps cut short (the 10 Hz loop keeps real time)."""

    def __getattr__(self, name):
        return getattr(time, name)

    @staticmethod
    def sleep(seconds):
        time.sleep(min(seconds, 0.02))


def run_script(module, extra_args):
    """One episode of STEPS policy steps, then Q. Returns (FakeEnv, episode log arrays, click result)."""
    polls = {'n': 0}

    def poll_key():
        polls['n'] += 1
        return ord('q') if polls['n'] >= STEPS else -1

    aprilcube = types.ModuleType('aprilcube')
    aprilcube.detector = lambda path, intrinsics, dist_coeffs=None: FakeDetector('receptive' if 'receptive' in path else 'insertive')
    intrinsics = SimpleNamespace(fx=K[0, 0], fy=K[1, 1], ppx=K[0, 2], ppy=K[1, 2], coeffs=[0.0] * 5, model='fake')
    saved = (kin.CALIBRATED_JOINTS, kin.LINK_INERTIAS)
    with tempfile.TemporaryDirectory() as tmp:
        np.save(Path(tmp) / 'T.npy', T_BASE_CAMERA)
        out = Path(tmp) / 'run'
        out.mkdir()
        try:
            with patch.dict(sys.modules, {'aprilcube': aprilcube}), patch.object(module, 'RealEnv', FakeEnv), \
                    patch.object(module, 'l515_color_intrinsics', lambda *a: intrinsics), patch.object(module, 'time', FastSleep()), \
                    patch.object(cv2, 'imshow', lambda *a: None), patch.object(cv2, 'pollKey', poll_key):
                result = CliRunner().invoke(module.main, ['-o', str(out), '--robot_ip', '0.0.0.0', '--camera_transform',
                                                          str(Path(tmp) / 'T.npy'), '--camera_transform_frame', 'base_link',
                                                          '--resolution', '64x48', '--no_high_rate_log', '-j'] + extra_args)
        finally:
            kin.CALIBRATED_JOINTS, kin.LINK_INERTIAS = saved
        logs = sorted((out / 'state_policy_logs').glob('*.npz'))
        log = dict(np.load(logs[0], allow_pickle=False)) if logs else None
    return FakeEnv.last, log, result


def load_base_script():
    source = subprocess.run(['git', 'show', f'{BASE_COMMIT}:eval_state_policy.py'], cwd=REPO, capture_output=True, text=True)
    if source.returncode != 0:
        raise unittest.SkipTest(f"commit {BASE_COMMIT} is not available: {source.stderr.strip()}")
    module = types.ModuleType('eval_state_policy_base')
    module.__file__ = str(REPO / 'eval_state_policy.py')
    exec(compile(source.stdout, f'{BASE_COMMIT}:eval_state_policy.py', 'exec'), module.__dict__)
    return module


@unittest.skipIf(IMPORT_ERROR is not None, f"eval_state_policy cannot be imported here: {IMPORT_ERROR}")
class DryRunTests(unittest.TestCase):
    def test_r214_commands_are_those_of_the_base_commit(self):
        # --full_frame_detect: the base commit's detection (the fake detectors have no AprilCube internals for the shared
        # windowed search; fast_detect.py has its own tests in test_thunder_fast_detect.py)
        new_env, new_log, new_result = run_script(NEW, ['--full_frame_detect'])
        self.assertEqual(new_result.exit_code, 0, new_result.output)
        old_env, old_log, old_result = run_script(load_base_script(), [])
        self.assertEqual(old_result.exit_code, 0, old_result.output)
        self.assertEqual(len(new_env.sent), STEPS + 1)                        # setup close + the policy steps
        self.assertEqual(len(new_env.sent), len(old_env.sent))
        for new, old in zip(new_env.sent, old_env.sent):
            np.testing.assert_array_equal(new['actions'], old['actions'])
            np.testing.assert_array_equal(new['obs_actions'], old['obs_actions'])
            self.assertIsNone(new['gripper_positions'])                         # R214 never sends position requests
        self.assertEqual(new_env.direct, [])                                    # and nothing straight to the controller
        self.assertEqual(new_log["obs"].shape, (STEPS, O.OBS_DIM))
        for key in ('obs', 'action', 'executed_action', 'target', 'cubes', 'q', 'gripper_position', 'holding'):
            np.testing.assert_array_equal(new_log[key], old_log[key])
        self.assertEqual(sorted(new_log), sorted(old_log))                      # same log fields
        new_meta, old_meta = json.loads(str(new_log['meta'])), json.loads(str(old_log['meta']))
        self.assertIsNone(new_meta.pop('fast_detect'))                          # new run-meta field (None: full-frame search)
        self.assertEqual(sorted(new_meta), sorted(old_meta))
        self.assertEqual(new_meta['policy_sha256'], old_meta['policy_sha256'])
        self.assertEqual(new_meta['action_scale'], [0.02, 0.02, 0.02, 0.02, 0.2, 0.02])

    @unittest.skipUnless(CHECKPOINT.is_file(), f"policy file {CHECKPOINT} not available")
    def test_supermimic_loop(self):
        self.check_supermimic_loop('as_trained')

    @unittest.skipUnless(CHECKPOINT.is_file(), f"policy file {CHECKPOINT} not available")
    def test_supermimic_loop_contact_open_close(self):
        log = self.check_supermimic_loop('contact_open_close')
        self.assertTrue(set(np.asarray(log['gripper_request']).tolist()) <= {0, 255})

    def test_supermimic_gripper_needs_supermimic(self):
        _, _, result = run_script(NEW, ['--supermimic_gripper', 'contact_open_close', '--full_frame_detect'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('--supermimic_gripper', result.output)

    def check_supermimic_loop(self, execute):
        args = ['--policy', 'supermimic', '--checkpoint', str(CHECKPOINT), '--full_frame_detect']
        if execute != 'as_trained':
            args += ['--supermimic_gripper', execute]
        env, log, result = run_script(NEW, args)
        self.assertEqual(result.exit_code, 0, result.output)
        steps = STEPS
        self.assertEqual(log['obs'].shape, (steps, SM.OBS_DIM))
        meta = json.loads(str(log['meta']))
        self.assertEqual(meta['policy'], 'supermimic')
        self.assertEqual(meta['action_scale'], list(SM.ARM_SCALE))
        self.assertEqual(len(meta['policy_sha256']), 64)
        self.assertEqual(meta['gripper_execute'], execute)
        manifest = R.load_manifest()
        gmap = R.GripperMap(manifest)
        policy = SM.load_policy(CHECKPOINT)
        command = SM.GripperCommand(gmap, policy.gripper_open_rad, policy.gripper_closed_rad, policy.gripper_mode,
                                    execute=execute)
        saved = (kin.CALIBRATED_JOINTS, kin.LINK_INERTIAS)
        try:
            from diffusion_policy.real_world.rtde_interpolation_controller import install_kinematics_calibration
            install_kinematics_calibration(R.load_calibration())
            history = SM.ObservationHistory()
            last_action = np.zeros(7)
            sent = env.sent[-steps:]                                             # after the setup's close command
            for t in range(steps):
                wpos, wquat = kin.get_ee_pose(log['q'][t])
                rec, ins = log['cubes'][t]
                terms = SM.frame_terms(last_action, gmap.sim_joints(log['gripper_position'][t]), wpos, wquat, ins[:3], ins[3:],
                                       rec[:3], rec[3:], manifest['scene_in_base_link']['world_up'], TABLE)
                obs = history.push(terms)
                np.testing.assert_allclose(log['obs'][t], obs, atol=1e-12)
                np.testing.assert_allclose(log['action'][t], policy(obs), atol=1e-9)
                np.testing.assert_array_equal(log['executed_action'][t], log['action'][t])
                tpos, tquat = SM.wrist_frame_target(wpos, wquat, log['action'][t, :6] * SM.ARM_SCALE)
                # grasp hold (SM.GraspHold): from the step the request first passes cube contact until contact, reopening or
                # timeout, the wrist pose of that first step is sent instead of the policy's target (the fake gripper never
                # reports contact, so a policy that closes here holds until the timeout)
                if log['grasp_hold'][t]:
                    if t == 0 or not log['grasp_hold'][t - 1]:
                        hold_pose = (wpos, wquat)
                    tpos, tquat = hold_pose
                np.testing.assert_allclose(sent[t]['actions'][0, :3], tpos, atol=1e-12)
                np.testing.assert_allclose(kin.axis_angle_to_quat(sent[t]['actions'][0, 3:6]), tquat, atol=1e-9)
                finger, request = command.request(log['action'][t, 6])
                self.assertEqual(sent[t]['gripper_positions'].tolist(), [request])
                self.assertEqual(log['gripper_request'][t], request)
                self.assertAlmostEqual(float(log['finger_target'][t]), finger)
                np.testing.assert_array_equal(sent[t]['obs_actions'][0], log['action'][t])
                last_action = log['executed_action'][t]
            self.assertFalse(log['beyond_wrist_range'].any())                    # start joints are inside +-180 deg
            # the loop ended (Q): the wrist's own pose was sent as the target, with the last gripper request
            self.assertEqual(len(env.direct), 1)
            wpos, wquat = kin.get_ee_pose(env.q)
            np.testing.assert_allclose(env.direct[0]['target_pos'], wpos, atol=1e-12)
            np.testing.assert_allclose(env.direct[0]['target_quat'], wquat, atol=1e-12)
            self.assertEqual(env.direct[0]['gripper_position'], log['gripper_request'][-1])
        finally:
            kin.CALIBRATED_JOINTS, kin.LINK_INERTIAS = saved
        return log

    def test_supermimic_needs_a_checkpoint(self):
        _, _, result = run_script(NEW, ['--policy', 'supermimic'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('--checkpoint', result.output)


if __name__ == '__main__':
    unittest.main()
