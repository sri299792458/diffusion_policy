import os
import time
import enum
import threading
import importlib.metadata
import multiprocessing as mp
from multiprocessing.managers import SharedMemoryManager
import numpy as np

from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface
from diffusion_policy.shared_memory.shared_memory_queue import (
    SharedMemoryQueue, Empty)
from diffusion_policy.shared_memory.shared_memory_ring_buffer import (
    SharedMemoryRingBuffer)
from diffusion_policy.real_world.robotiq_gripper import RobotiqGripper
from diffusion_policy.real_world.ur5e_kinematics import (
    forward_kinematics_calibrated, compute_jacobian_calibrated,
    get_ee_pose, axis_angle_to_quat, quat_to_axis_angle,
    apply_delta_pose, compute_pose_error,
    PAYLOAD_MASS, PAYLOAD_COG,
)
from diffusion_policy.real_world import ur5e_kinematics


def _ur_rtde_version():
    try:
        return tuple(int(x) for x in importlib.metadata.version('ur-rtde').split('.')[:3])
    except Exception:
        return None


# ur-rtde <= 1.6.3: directTorque(torque, friction_comp=False). From 1.6.4 the flag became per-joint viscous/coulomb
# scales whose defaults are NONZERO (0.9/0.8), so "compensation off" must pass explicit zeros.
def direct_torque_kwargs(version):
    if version is None or version < (1, 6, 4):
        return dict(friction_comp=False)
    return dict(viscous_scale=[0.0] * 6, coulomb_scale=[0.0] * 6)


DIRECT_TORQUE_KWARGS = direct_torque_kwargs(_ur_rtde_version())


def install_kinematics_calibration(calibration):
    """Replace ur5e_kinematics' calibrated joints / link inertials (default: UWLab's robot) with another robot's.
    calibration: dict with "calibrated_joints" {"xyz", "rpy"} and "link_inertials" {"masses", "coms", "inertias"}."""
    joints, inertials = calibration["calibrated_joints"], calibration["link_inertials"]
    ur5e_kinematics.CALIBRATED_JOINTS = [{"xyz": np.array(x), "rpy": np.array(r)}
                                         for x, r in zip(joints["xyz"], joints["rpy"])]
    ur5e_kinematics.LINK_INERTIAS = [{"mass": m, "com": np.array(c), "I": np.array(i)}
                                     for m, c, i in zip(inertials["masses"], inertials["coms"], inertials["inertias"])]


class Command(enum.Enum):
    STOP = 0
    JointTorqueControl = 1   # Joint target -> FK -> OSC torque
    CartesianOSCControl = 2  # Absolute EE target -> direct OSC torque


class GripperStateReader:
    """Polls the gripper's position and object status from a thread so the 500 Hz loop never waits on the socket.
    RobotiqGripper serializes socket access with its command_lock, so moves from the loop stay safe."""

    def __init__(self, gripper, frequency=30.0):
        self.gripper = gripper
        self.period = 1.0 / frequency
        self.values = {'gripper_position': 0.0, 'gripper_object_status': 0, 'gripper_state_timestamp': 0.0}
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            t = time.time()
            try:
                pos = float(self.gripper.get_current_position())
                obj = int(self.gripper._get_var(self.gripper.OBJ))
                self.values = {'gripper_position': pos, 'gripper_object_status': obj, 'gripper_state_timestamp': time.time()}
            except Exception:
                pass   # stale timestamp shows the failure to the consumer
            time.sleep(max(0.0, self.period - (time.time() - t)))

    def latest(self):
        return dict(self.values)

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)


def gripper_position_field(position):
    """Queue field for a Robotiq position request: NaN stands for 'none, use the binary close_gripper command'."""
    return np.array([np.nan if position is None else float(position)], dtype=np.float64)


def requested_gripper_position(command):
    """Robotiq position request of a queue command, or None for the binary close_gripper command (field NaN or absent)."""
    if 'gripper_position' not in command:
        return None
    value = float(np.asarray(command['gripper_position']).reshape(-1)[0])
    return None if np.isnan(value) else value


class GripperPositionWriter:
    """Sends Robotiq position requests from a thread, so that a request changing every policy step never makes the 500 Hz
    control loop wait on the gripper socket. request() keeps only the newest value; a value equal to the last one sent
    is not sent again. cancel() drops a waiting request and returns once no send is in flight (used before the control
    loop sends a binary open / close itself)."""

    def __init__(self, gripper, speed, force):
        self.gripper, self.speed, self.force = gripper, int(speed), int(force)
        self.cond = threading.Condition()
        self.send_lock = threading.Lock()
        self.target = None
        self.sent = None
        self.errors = 0
        self.running = True
        self.thread = threading.Thread(target=self._run, name='gripper-position', daemon=True)
        self.thread.start()

    def request(self, position):
        position = int(round(min(max(float(position), 0.0), 255.0)))
        with self.cond:
            if position != self.target:
                self.target = position
                self.cond.notify()

    def cancel(self):
        with self.cond:
            self.target = None
        with self.send_lock:                     # waits for a send in flight; later requests are sent again
            self.sent = None

    def stop(self):
        with self.cond:
            self.running = False
            self.cond.notify()
        self.thread.join(timeout=1.0)

    def _run(self):
        while True:
            with self.cond:
                while self.running and (self.target is None or self.target == self.sent):
                    self.cond.wait()
                if not self.running:
                    return
                self.send_lock.acquire()         # taken with cond held: cancel() cannot come between choosing and sending
                position = self.target
            try:
                self.gripper.move(position, self.speed, self.force)
                self.sent = position
            except Exception:                    # socket error: counted; the next changed request is tried again
                self.errors += 1
                self.sent = None
                with self.cond:
                    if self.target == position:
                        self.target = None
            finally:
                self.send_lock.release()


class GripperCommander:
    """What the control loop sends to the Robotiq, called once per loop with the newest command.

    position None (every caller before the SuperMimic state policy): the binary command, sent from the loop when it
    changes: closed position on close, open position otherwise. This is the loop's earlier behaviour, call for call.
    position 0-255: a Robotiq position request, sent by a GripperPositionWriter thread when it changes. A binary command
    after position requests is always sent."""

    def __init__(self, gripper, speed, force):
        self.gripper, self.speed, self.force = gripper, speed, force
        self.state = 'open'                      # last binary command sent; None after a position request
        self.writer = None

    def update(self, close, position=None):
        if position is not None:
            if self.writer is None:
                self.writer = GripperPositionWriter(self.gripper, self.speed, self.force)
            self.writer.request(position)
            self.state = None
        elif close and self.state != 'closed':
            self._cancel_requests()
            self.gripper.move(self.gripper.get_closed_position(), self.speed, self.force)
            self.state = 'closed'
        elif not close and self.state != 'open':
            self._cancel_requests()
            self.gripper.move(self.gripper.get_open_position(), self.speed, self.force)
            self.state = 'open'

    def _cancel_requests(self):
        if self.writer is not None:
            self.writer.cancel()

    def stop(self):
        if self.writer is not None:
            self.writer.stop()


class RTDEInterpolationController(mp.Process):
    """
    OSC (Operational Space Control) torque controller for UR robot.
    Runs in a separate process to ensure predictable latency.
    """

    def __init__(self,
                 shm_manager: SharedMemoryManager,
                 robot_ip,
                 gripper_port=63352,
                 frequency=500,
                 launch_timeout=3,
                 joints_init=None,
                 joints_init_speed=1.05,
                 soft_real_time=False,
                 verbose=False,
                 receive_keys=None,
                 get_max_k=128,
                 tcp_offset=None,  # [x, y, z, rx, ry, rz] TCP offset from flange
                 # OSC parameters
                 osc_kp_pos=1000.0,
                 osc_kp_rot=50.0,
                 osc_damping_ratio_pos=1.0,
                 osc_damping_ratio_rot=1.0,
                 osc_error_delta_pos=0.05,
                 osc_error_delta_rot=0.3,
                 # robot-specific (defaults: UWLab's robot and gripper settings)
                 payload_mass=None,
                 payload_cog=None,
                 kinematics_calibration=None,
                 gripper_speed=128,
                 gripper_force=128,
                 read_gripper_state=False,
                 high_rate_log_dir=None,
                 ):
        """
        Args:
            frequency: Control frequency in Hz (500Hz for UR torque control)
            joints_init: Initial joint positions in radians (6D array)
            joints_init_speed: Speed for initial joint movement (rad/s)
            soft_real_time: Enable round-robin scheduling and real-time priority
            verbose: Print debug messages
            tcp_offset: TCP offset from flange [x, y, z, rx, ry, rz]
            osc_kp_pos: OSC position stiffness
            osc_kp_rot: OSC rotation stiffness
            osc_damping_ratio_pos: OSC position damping ratio
            osc_damping_ratio_rot: OSC rotation damping ratio
            high_rate_log_dir: if set, every control loop is recorded there (thunder_state_policy/high_rate_log.py)
        """
        # verify
        assert 0 < frequency <= 500
        if joints_init is not None:
            joints_init = np.array(joints_init)
            assert joints_init.shape == (6,)

        super().__init__(name="RTDEOSCController")
        self.robot_ip = robot_ip
        self.gripper_port = gripper_port
        self.frequency = frequency
        self.launch_timeout = launch_timeout
        self.joints_init = joints_init
        self.joints_init_speed = joints_init_speed
        self.soft_real_time = soft_real_time
        self.verbose = verbose
        self.tcp_offset = np.array(tcp_offset) if tcp_offset is not None else None
        self.payload_mass = PAYLOAD_MASS if payload_mass is None else float(payload_mass)
        self.payload_cog = PAYLOAD_COG if payload_cog is None else list(payload_cog)
        self.kinematics_calibration = kinematics_calibration
        if kinematics_calibration is not None:
            install_kinematics_calibration(kinematics_calibration)   # this process; run() installs it in the child
        self.gripper_speed = int(gripper_speed)
        self.gripper_force = int(gripper_force)
        self.read_gripper_state = bool(read_gripper_state)
        self.high_rate_log_dir = None if high_rate_log_dir is None else str(high_rate_log_dir)
        
        # Torque limits
        self.torque_max = np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0], dtype=np.float64)
        
        # OSC parameters
        self.osc_error_delta_pos = osc_error_delta_pos if osc_error_delta_pos > 0 else None
        self.osc_error_delta_rot = osc_error_delta_rot if osc_error_delta_rot > 0 else None
        stiffness = np.array([osc_kp_pos]*3 + [osc_kp_rot]*3)
        damping_ratio = np.array([osc_damping_ratio_pos]*3 + [osc_damping_ratio_rot]*3)
        self.osc_Kp = np.diag(stiffness)
        self.osc_Kd = np.diag(2 * np.sqrt(stiffness) * damping_ratio)
        
        # build input queue
        example = {
            'cmd': Command.JointTorqueControl.value,
            'target_joints': np.zeros((6,), dtype=np.float64),
            'target_ee_pos': np.zeros((3,), dtype=np.float64),
            'target_ee_quat': np.zeros((4,), dtype=np.float64),
            'close_gripper': np.zeros((1,), dtype=np.bool_),
            'gripper_position': np.full((1,), np.nan, dtype=np.float64),   # Robotiq request 0-255; NaN: binary command
        }
        input_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            buffer_size=256
        )

        # build ring buffer
        if receive_keys is None:
            receive_keys = [
                'ActualQ',
                'ActualQd',
                'ActualTCPPose',  # EE pose from robot's FK
                'ActualTCPForce',  # 6D wrench [Fx,Fy,Fz,Tx,Ty,Tz] from built-in F/T sensor
            ]
        rtde_r = RTDEReceiveInterface(hostname=robot_ip)
        example = dict()
        for key in receive_keys:
            example[key] = np.array(getattr(rtde_r, 'get'+key)())
        example['robot_receive_timestamp'] = time.time()
        example['osc_target_pos'] = np.zeros(3, dtype=np.float64)
        example['osc_target_quat'] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if self.read_gripper_state:
            example['gripper_position'] = 0.0          # Robotiq gPO (0 open .. 255)
            example['gripper_object_status'] = 0       # Robotiq gOBJ (2 = stopped on contact while closing)
            example['gripper_state_timestamp'] = 0.0   # time.time() of that read
        ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager,
            examples=example,
            get_max_k=get_max_k,
            get_time_budget=0.2,
            put_desired_frequency=frequency
        )

        self.ready_event = mp.Event()
        self.input_queue = input_queue
        self.ring_buffer = ring_buffer
        self.receive_keys = receive_keys

    # ========= launch method ===========
    def start(self, wait=True):
        super().start()
        if wait:
            self.start_wait()
        if self.verbose:
            print(f"[RTDETorqueController] Controller process "
                  f"spawned at {self.pid}")

    def stop(self, wait=True):
        message = {
            'cmd': np.array([Command.STOP.value], dtype=np.int32),
            'target_joints': np.zeros((6,), dtype=np.float64),
            'target_ee_pos': np.zeros((3,), dtype=np.float64),
            'target_ee_quat': np.zeros((4,), dtype=np.float64),
            'close_gripper': np.zeros((1,), dtype=np.bool_),
            'gripper_position': np.full((1,), np.nan, dtype=np.float64),
        }
        self.input_queue.put(message)
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.ready_event.wait(self.launch_timeout)
        assert self.is_alive()

    def stop_wait(self):
        self.join()

    @property
    def is_ready(self):
        return self.ready_event.is_set()

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    # ========= command methods ============
    def joint_torque_control(self, target_joints, close_gripper, gripper_position=None):
        """
        Send joint target for OSC torque control.
        FK(target_joints) -> desired EE -> OSC torque.
        
        Args:
            target_joints: Array of 6 target joint positions in radians
            close_gripper: Boolean for gripper state
            gripper_position: None (binary close_gripper command), or a Robotiq position request 0-255
        """
        assert self.is_alive()
        target_joints = np.array(target_joints)
        assert target_joints.shape == (6,)

        message = {
            'cmd': np.array([Command.JointTorqueControl.value], dtype=np.int32),
            'target_joints': target_joints.astype(np.float64),
            'target_ee_pos': np.zeros((3,), dtype=np.float64),
            'target_ee_quat': np.zeros((4,), dtype=np.float64),
            'close_gripper': np.array([close_gripper], dtype=np.bool_),
            'gripper_position': gripper_position_field(gripper_position),
        }
        self.input_queue.put(message)

    def cartesian_osc_control(self, target_pos, target_quat, close_gripper, gripper_position=None):
        """
        Send absolute EE target for direct OSC tracking.
        
        Args:
            target_pos: (3,) desired EE position [x, y, z] in base frame
            target_quat: (4,) desired EE orientation as quaternion [w, x, y, z]
            close_gripper: Boolean for gripper state
            gripper_position: None (binary close_gripper command), or a Robotiq position request 0-255
        """
        assert self.is_alive()
        target_pos = np.array(target_pos, dtype=np.float64)
        target_quat = np.array(target_quat, dtype=np.float64)
        assert target_pos.shape == (3,)
        assert target_quat.shape == (4,)

        message = {
            'cmd': np.array([Command.CartesianOSCControl.value], dtype=np.int32),
            'target_joints': np.zeros((6,), dtype=np.float64),
            'target_ee_pos': target_pos,
            'target_ee_quat': target_quat,
            'close_gripper': np.array([close_gripper], dtype=np.bool_),
            'gripper_position': gripper_position_field(gripper_position),
        }
        self.input_queue.put(message)

    def reset_to_initial_position(self, duration=3.0):
        """
        Reset robot to initial joint position using moveJ.
        
        Args:
            duration: Time to reach initial position (seconds)
        """
        if self.joints_init is not None:
            print(f"Resetting robot to initial position: {self.joints_init}")
            # Note: This requires direct access to rtde_c, so it's handled in run()
            # For now, just set target to initial joints
            self.joint_torque_control(
                target_joints=self.joints_init,
                close_gripper=False
            )
            time.sleep(duration + 0.5)
        else:
            print("Warning: No initial joint positions defined for reset")

    # ========= receive APIs =============
    def get_state(self, k=None, out=None):
        if k is None:
            return self.ring_buffer.get(out=out)
        else:
            return self.ring_buffer.get_last_k(k=k, out=out)

    def get_all_state(self):
        return self.ring_buffer.get_all()
    
    def compute_osc_torque(self, target_joints, curr_joints, curr_vel):
        """
        Compute OSC torque from joint targets: FK(target) -> desired EE, then OSC.
        """
        ee_pos_des, ee_quat_des = get_ee_pose(target_joints)
        return self._osc_torque_from_ee(ee_pos_des, ee_quat_des, curr_joints, curr_vel)

    def _osc_torque_from_ee(self, ee_pos_des, ee_quat_des, curr_joints, curr_vel):
        """
        Core OSC torque computation from desired EE pose.
        tau = J^T @ (Kp @ pose_error + Kd @ (-ee_vel))
        """
        # FK for current EE pose (calibrated, REP-103 frame)
        ee_pos_cur, ee_quat_cur = get_ee_pose(curr_joints)
        
        # Jacobian at current config (calibrated, REP-103 frame)
        jacobian = compute_jacobian_calibrated(curr_joints)
        
        # Pose error (6D: position + axis-angle rotation)
        pose_error = compute_pose_error(
            ee_pos_cur, ee_quat_cur, ee_pos_des, ee_quat_des)
        
        # Clip errors to bound maximum task-space force (prevents jamming/spikes)
        if self.osc_error_delta_pos is not None:
            pose_error[:3] = np.clip(pose_error[:3], -self.osc_error_delta_pos, self.osc_error_delta_pos)
        if self.osc_error_delta_rot is not None:
            pose_error[3:] = np.clip(pose_error[3:], -self.osc_error_delta_rot, self.osc_error_delta_rot)
        
        # EE velocity via J @ qdot
        ee_vel = jacobian @ curr_vel
        
        # Task-space PD: F = Kp @ error + Kd @ (-vel)
        des_force = self.osc_Kp @ pose_error + self.osc_Kd @ (-ee_vel)
        
        # Joint torques: tau = J^T @ F
        torque = jacobian.T @ des_force
        
        # Clamp
        torque = np.clip(torque, -self.torque_max, self.torque_max)
        return torque.astype(float)

    # ========= main loop in process ============
    def run(self):
        # enable soft real-time
        if self.soft_real_time:
            os.sched_setscheduler(
                0, os.SCHED_RR, os.sched_param(20))

        if self.kinematics_calibration is not None:
            install_kinematics_calibration(self.kinematics_calibration)
        # start gripper
        gripper = RobotiqGripper()
        gripper.connect(self.robot_ip, self.gripper_port)
        # start rtde
        robot_ip = self.robot_ip
        rtde_c = RTDEControlInterface(hostname=robot_ip, frequency=self.frequency,
                                      flags=RTDEControlInterface.FLAG_VERBOSE | RTDEControlInterface.FLAG_UPLOAD_SCRIPT)
        rtde_r = RTDEReceiveInterface(hostname=robot_ip, frequency=self.frequency)
        rtde_c.setPayload(self.payload_mass, self.payload_cog)
        hr_log = None
        if self.high_rate_log_dir is not None:
            from diffusion_policy.real_world.thunder_state_policy.high_rate_log import HighRateLog
            hr_log = HighRateLog(self.high_rate_log_dir, meta=dict(
                frequency=self.frequency, osc_Kp=np.diag(self.osc_Kp).tolist(), osc_Kd=np.diag(self.osc_Kd).tolist(),
                osc_error_delta_pos=self.osc_error_delta_pos, osc_error_delta_rot=self.osc_error_delta_rot,
                torque_max=self.torque_max.tolist(), payload_mass=self.payload_mass, payload_cog=self.payload_cog,
                direct_torque_kwargs=DIRECT_TORQUE_KWARGS, ur_rtde_version=_ur_rtde_version(),
                kinematics_calibration=self.kinematics_calibration is not None,
                gripper_speed=self.gripper_speed, gripper_force=self.gripper_force,
                soft_real_time=self.soft_real_time, start_time=time.time()))
        target_seq = 0

        try:
            if self.verbose:
                print(f"[RTDETorqueController] Connect to robot: "
                      f"{robot_ip}")

            # init joints
            if self.joints_init is not None:
                assert rtde_c.moveJ(self.joints_init.tolist(),
                                    self.joints_init_speed, 1.4)

            gripper.activate()
            gripper_state = GripperStateReader(gripper) if self.read_gripper_state else None

            # main loop
            curr_joints = rtde_r.getActualQ()
            current_target_joints = np.array(curr_joints, dtype=np.float64)
            # Cartesian target: initialize from current FK
            init_pos, init_quat = get_ee_pose(np.array(curr_joints))
            current_target_ee_pos = init_pos
            current_target_ee_quat = init_quat
            use_cartesian_target = False
            current_gripper_close = False
            current_gripper_position = None          # Robotiq position request 0-255, or None: binary command
            gripper_command = GripperCommander(gripper, self.gripper_speed, self.gripper_force)

            iter_idx = 0
            keep_running = True
            while keep_running:
                # start control iteration
                t_start = rtde_c.initPeriod()

                curr_joints = np.array(rtde_r.getActualQ(), dtype=np.float64)
                curr_vel = np.array(rtde_r.getActualQd(), dtype=np.float64)
                if hr_log is not None:
                    t_host, t_robot = time.time(), rtde_r.getTimestamp()
                
                # Compute OSC torque command
                if use_cartesian_target and current_target_ee_pos is not None:
                    torque_cmd = self._osc_torque_from_ee(
                        current_target_ee_pos, current_target_ee_quat,
                        curr_joints, curr_vel)
                else:
                    torque_cmd = self.compute_osc_torque(
                        current_target_joints, curr_joints, curr_vel)
                
                # Send torque command
                ok = rtde_c.directTorque(torque_cmd.tolist(), **DIRECT_TORQUE_KWARGS)
                if not ok:
                    if self.verbose:
                        print("[RTDETorqueController] directTorque failed")

                # update gripper state
                gripper_command.update(current_gripper_close, current_gripper_position)

                # update robot state
                state = dict()
                for key in self.receive_keys:
                    state[key] = np.array(getattr(rtde_r, 'get'+key)())
                state['robot_receive_timestamp'] = time.time()
                state['osc_target_pos'] = current_target_ee_pos.copy()
                state['osc_target_quat'] = current_target_ee_quat.copy()
                if gripper_state is not None:
                    state.update(gripper_state.latest())

                self.ring_buffer.put(state)
                if hr_log is not None:
                    hr_log.append(t_host=t_host, t_robot=t_robot, q=curr_joints, qd=curr_vel, torque=torque_cmd,
                                  target_pos=current_target_ee_pos, target_quat=current_target_ee_quat,
                                  current=rtde_r.getActualCurrent(), tcp_force=state.get('ActualTCPForce', np.nan),
                                  gripper_close_cmd=float(current_gripper_close),
                                  gripper_position=state.get('gripper_position', np.nan), target_seq=target_seq)

                # fetch command from queue
                try:
                    commands = self.input_queue.get_all()
                    n_cmd = len(commands['cmd'])
                except Empty:
                    n_cmd = 0
                    commands = None

                # execute commands
                if commands is not None:
                    for i in range(n_cmd):
                        command = dict()
                        for key, value in commands.items():
                            command[key] = value[i]
                        cmd = command['cmd'][0] if isinstance(command['cmd'], np.ndarray) else command['cmd']

                        if cmd == Command.STOP.value:
                            keep_running = False
                            # stop immediately, ignore later commands
                            break
                        elif cmd == Command.JointTorqueControl.value:
                            # Joint target -> FK -> OSC
                            current_target_joints = np.array(command['target_joints'], dtype=np.float64)
                            target_seq += 1
                            current_target_ee_pos, current_target_ee_quat = get_ee_pose(current_target_joints)
                            use_cartesian_target = False
                            current_gripper_close = command['close_gripper'][0] if isinstance(command['close_gripper'], np.ndarray) else command['close_gripper']
                            current_gripper_position = requested_gripper_position(command)
                            if self.verbose:
                                print("[RTDEOSCController] New joint target: "
                                      f"{current_target_joints}")
                        elif cmd == Command.CartesianOSCControl.value:
                            # Absolute EE target -> direct OSC
                            current_target_ee_pos = np.array(command['target_ee_pos'], dtype=np.float64)
                            current_target_ee_quat = np.array(command['target_ee_quat'], dtype=np.float64)
                            target_seq += 1
                            use_cartesian_target = True
                            current_gripper_close = command['close_gripper'][0] if isinstance(command['close_gripper'], np.ndarray) else command['close_gripper']
                            current_gripper_position = requested_gripper_position(command)
                            if self.verbose:
                                print(f"[RTDEOSCController] Cartesian OSC: "
                                      f"target_pos={current_target_ee_pos}")
                        else:
                            keep_running = False
                            break

                # regulate frequency
                rtde_c.waitPeriod(t_start)

                # first loop successful, ready to receive command
                if iter_idx == 0:
                    self.ready_event.set()
                iter_idx += 1

                if self.verbose:
                    freq = 1/(time.perf_counter() - t_start)
                    print(f"[RTDETorqueController] Actual frequency "
                          f"{freq}")

        finally:
            # mandatory cleanup
            try:
                # Send zero torque to stop
                zero_torque = np.zeros(6)
                rtde_c.directTorque(zero_torque.tolist(), **DIRECT_TORQUE_KWARGS)
                time.sleep(0.1)
                
                # Hold current position briefly to prevent drift
                current_joints = rtde_r.getActualQ()
                rtde_c.servoJ(current_joints, 0.5, 0.5, 0.1, 0.1, 300)
                
                # decelerate
                rtde_c.servoStop()
            except Exception as e:
                if self.verbose:
                    print(f"[RTDETorqueController] Cleanup error: {e}")

            if 'gripper_state' in locals() and gripper_state is not None:
                gripper_state.stop()
            if 'gripper_command' in locals():
                gripper_command.stop()
            if hr_log is not None:
                errors = hr_log.close()
                if errors:
                    print(f"[RTDETorqueController] high-rate log write errors: {errors}")
            # terminate
            rtde_c.stopScript()
            rtde_c.disconnect()
            rtde_r.disconnect()
            self.ready_event.set()

            if self.verbose:
                print(f"[RTDETorqueController] Disconnected from "
                      f"robot: {robot_ip}")
