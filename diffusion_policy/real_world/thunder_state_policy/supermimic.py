"""SuperMimic state policy on Thunder: policy loader, observation, arm and gripper action maps for eval_state_policy.py.

Interface of the SuperMimic stack task `official_loose` with the continuous gripper (R302/R311; task code
UWLab-thunder-supermimic 6ccedb2, training code supermimic-thunder-virtuoso 9641a13), read from that code and checked
against a simulator trace (tests/test_thunder_supermimic.py; README_ur5e.md, "SuperMimic state policy on Thunder").

Actor input: 175 numbers. One frame = 35 numbers in 7 terms; each term keeps its own 5-frame history, oldest first, and
the terms are concatenated in this order (Isaac Lab observation group with history_length 5, no noise):
  insertive_asset_in_receptive_asset_frame (6)  carried cube pose in the bottom-cube frame              -> 30
  prev_actions                             (7)  previous raw policy action (6 arm + 1 gripper)           -> 35
  joint_pos                                (6)  the six gripper joints (sim order), rad                  -> 30
  insertive_asset_pose                     (6)  carried cube pose in the wrist_3_link frame              -> 30
  receptive_asset_pose                     (6)  bottom cube pose in the wrist_3_link frame               -> 30
  wrist_up                                 (3)  world up expressed in the wrist_3_link frame             -> 15
  wrist_height_above_table                 (1)  wrist_3_link origin above the table top, along up, m     -> 5
Poses are [position (m), axis-angle (rad)] with Isaac Lab's axis_angle_from_quat (w >= 0 branch), as in obs.py. At the
first step of an episode all 5 slots of every term hold the first frame, and prev_actions is zero. There are no arm joint
angles and no wrist pose in base_link among the inputs. The policy normalises its input itself:
(obs - mean) / (std + 0.01) with the checkpoint's statistics, then 4 x ELU layers (2048-1024-512-256) and a linear output.

Action: 7 raw numbers, not squashed or clipped by the policy.
  arm (6): pose delta in the wrist_3_link frame at the time of the action, scale (0.02, 0.02, 0.02, 0.02, 0.02, 0.2):
      target position = wrist position + R_wrist @ (scale * a)[:3]
      target rotation = wrist rotation * rotation(axis-angle (scale * a)[3:6])            (delta applied on the body side)
    The target is held for one policy step (0.1 s). The controller clips each component of the pose error (in base_link)
    to 0.05 m / 0.3 rad in every control loop; RTDEInterpolationController does the same with its defaults.
  gripper (1): finger_joint target = open + (closed - open) * clamp((1 - a) / 2, 0, 1), open 0 rad, closed 0.8203 rad:
      a >= +1 fully open, a <= -1 fully closed, linear in between (checkpoints with gripper_mode "binary": a < 0 closes).
    Execution on the robot (GripperCommand execute): "as_trained" sends that target; "contact_open_close" sends only fully
    closed or fully open: closed exactly when the trained target is past the angle where the fingers meet the 60 mm cube
    (0.2884 rad; raw a < 0.2968 for open 0 / closed 0.8203). The policy still receives its raw action as the previous action.
    Simulator check of r311_box_succopen_c15900/model_019000.pt (4,096 held-out episodes): stack standing with the gripper open
    at the end 0.874 with contact_open_close vs 0.880 as trained (a cut at a = 0 instead: 0.856).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from diffusion_policy.real_world.thunder_state_policy import obs as O
from diffusion_policy.real_world.thunder_state_policy import r214 as R

HISTORY = 5
TERMS = (("insertive_asset_in_receptive_asset_frame", 6), ("prev_actions", 7), ("joint_pos", 6),
         ("insertive_asset_pose", 6), ("receptive_asset_pose", 6), ("wrist_up", 3), ("wrist_height_above_table", 1))
OBS_DIM = HISTORY * sum(d for _, d in TERMS)   # 175
ACTION_DIM = 7
ARM_SCALE = (0.02, 0.02, 0.02, 0.02, 0.02, 0.2)
POSE_ERROR_CLIP = (0.05, 0.3)                  # m, rad: per component, in the controller (osc_error_delta_pos / _rot)
POLICY_DT = 0.1                                # s
GRIPPER_JOINT_NAMES = O.SIM_JOINT_NAMES[6:]    # order of the joint_pos term
TRAINING_WRIST_LIMIT_RAD = np.pi               # the simulated wrist joints stop at +-180 deg; the real ones at +-360 deg
JOINT_STOP_RAD = np.radians(350.0)             # eval_state_policy ends the episode before a real joint reaches +-360 deg


# ----------------------------------------------------------------------------------------------------------- observation
def frame_terms(last_action, gripper_joints, wrist_pos, wrist_quat, ins_pos, ins_quat, rec_pos, rec_quat, up, table_height):
    """One frame of every term (dict term -> vector).

    Poses are in base_link (quaternions wxyz): wrist_3_link, the carried (insertive) cube and the bottom (receptive) cube.
    gripper_joints: the six sim gripper joints (GRIPPER_JOINT_NAMES order). up: world up in base_link (unit vector).
    table_height: height of the table top along up, measured from the base_link origin (m)."""
    up = np.asarray(up, dtype=float)
    wrist_pos = np.asarray(wrist_pos, dtype=float)
    values = {
        "insertive_asset_in_receptive_asset_frame": O.pose6(*O.subtract_frame_transforms(rec_pos, rec_quat, ins_pos, ins_quat)),
        "prev_actions": np.asarray(last_action, dtype=float),
        "joint_pos": np.asarray(gripper_joints, dtype=float),
        "insertive_asset_pose": O.pose6(*O.subtract_frame_transforms(wrist_pos, wrist_quat, ins_pos, ins_quat)),
        "receptive_asset_pose": O.pose6(*O.subtract_frame_transforms(wrist_pos, wrist_quat, rec_pos, rec_quat)),
        "wrist_up": O.quat_apply(O.quat_inv(wrist_quat), up),
        "wrist_height_above_table": np.atleast_1d(wrist_pos @ up - float(table_height)),
    }
    for name, dim in TERMS:
        if values[name].shape != (dim,) or not np.isfinite(values[name]).all():
            raise ValueError(f"{name} must hold {dim} finite numbers")
    return values


class ObservationHistory:
    """5-frame history per term; reset() at the start of an episode, then push() every policy step returns the 175 inputs.
    The first push after reset() fills all 5 slots with that frame (Isaac Lab CircularBuffer)."""

    def __init__(self):
        self.buffers = None

    def reset(self):
        self.buffers = None

    def push(self, terms):
        if self.buffers is None:
            self.buffers = {name: [terms[name].copy() for _ in range(HISTORY)] for name, _ in TERMS}
        else:
            for name, _ in TERMS:
                self.buffers[name] = self.buffers[name][1:] + [terms[name].copy()]
        return self.vector()

    def vector(self):
        return np.concatenate([np.concatenate(self.buffers[name]) for name, _ in TERMS])


# ------------------------------------------------------------------------------------------------------------ arm action
def wrist_frame_target(wrist_pos, wrist_quat, scaled_delta):
    """Absolute OSC target (position, quaternion wxyz; base_link) of a scaled pose delta given in the wrist's own frame:
    RelCartesianOSCAction.process_actions with action_frame "body". wrist_pos / wrist_quat: wrist_3_link in base_link at
    the time of the action. The same function holds in any base frame the wrist pose is expressed in, since the delta is
    relative to the wrist."""
    scaled_delta = np.asarray(scaled_delta, dtype=float)
    wrist_quat = np.asarray(wrist_quat, dtype=float)
    pos = np.asarray(wrist_pos, dtype=float) + O.quat_apply(wrist_quat, scaled_delta[:3])
    angle = float(np.linalg.norm(scaled_delta[3:6]))
    if angle > 1e-6:
        delta = np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * scaled_delta[3:6] / angle])
    else:
        delta = np.array([1.0, 0.0, 0.0, 0.0])
    quat = O.quat_mul(wrist_quat, delta)
    return pos, quat / np.linalg.norm(quat)


# -------------------------------------------------------------------------------------------------------- gripper action
def gripper_fraction_closed(raw, mode="continuous"):
    """Fraction of the way from open (0) to closed (1) that a raw gripper action asks for."""
    if mode == "continuous":
        return float(np.clip((1.0 - float(raw)) / 2.0, 0.0, 1.0))
    if mode == "binary":
        return 1.0 if float(raw) < 0 else 0.0
    raise ValueError(f"unknown gripper mode {mode!r}")


class GripperCommand:
    """Raw gripper action -> simulated finger_joint target (rad) -> Robotiq position request (rPR, 0-255).

    The finger target is the training map. The Robotiq request is the measured-position anchor map of r214.GripperMap
    read backwards (finger_joint 0 / 0.2884 / 0.8194 rad <-> position 3 / 92 / 226: open, closed on the 60 mm cube,
    closed empty), with the two ends sent as 0 and 255 like the binary commands of the R214 path. Not verified on
    hardware: that the Robotiq stops at an intermediate request where this map says (README_ur5e.md)."""

    EXECUTE = ("as_trained", "contact_open_close")

    def __init__(self, gmap, open_rad, closed_rad, mode="continuous", execute="as_trained"):
        if execute not in self.EXECUTE:
            raise ValueError(f"unknown gripper execution {execute!r} (expected one of {self.EXECUTE})")
        self.positions = np.asarray(gmap.real, dtype=float)          # measured Robotiq positions at the anchors
        self.fingers = np.asarray(gmap.finger, dtype=float)          # sim finger_joint at the same states
        self.open_rad, self.closed_rad, self.mode = float(open_rad), float(closed_rad), mode
        self.execute = execute
        self.cube_contact_position = float(self.positions[1])        # the fingers reach the 60 mm cube here
        self.cube_contact_rad = float(self.fingers[1])               # finger_joint at that state (0.2884 rad)

    def fraction_closed(self, raw):
        """Executed fraction of the way from open to closed: the trained map, or with contact_open_close 1 when the
        trained target is past cube contact and 0 otherwise."""
        fraction = gripper_fraction_closed(raw, self.mode)
        if self.execute == "contact_open_close":
            trained = self.open_rad + (self.closed_rad - self.open_rad) * fraction
            fraction = 1.0 if trained > self.cube_contact_rad else 0.0
        return fraction

    def finger_target(self, raw):
        return self.open_rad + (self.closed_rad - self.open_rad) * self.fraction_closed(raw)

    def request(self, raw):
        """(finger_joint target in rad, Robotiq position request 0-255) for a raw gripper action."""
        fraction = self.fraction_closed(raw)
        target = self.open_rad + (self.closed_rad - self.open_rad) * fraction
        if fraction <= 0.0:
            return target, 0
        if fraction >= 1.0:
            return target, 255
        return target, int(round(float(np.interp(target, self.fingers, self.positions))))

    def grips_cube(self, request):
        """The request is past the position where the fingers meet the 60 mm cube: a command that grips it."""
        return request > self.cube_contact_position


class HoldingTracker:
    """Whether the gripper holds the cube, from the Robotiq position, object status (gOBJ) and the position request.

    The R214 path decides this from its binary close command (r214.GripperMap.holding). With a request that can change
    every policy step: holding starts when the Robotiq reports that it stopped on contact while closing (gOBJ 2) with the
    fingers between open and empty-closed and the request at or past the fingers; it ends when the request asks the
    fingers to open from where they are, or the Robotiq reports it reached its request (gOBJ 3) or stopped while opening
    (gOBJ 1). While the Robotiq reports that it is moving (gOBJ 0, e.g. just after a changed request) the last answer is
    kept. Not verified on hardware."""

    def __init__(self, gmap):
        self.low, self.high = float(gmap.real[0]) + 20, float(gmap.real[-1]) - 10      # as r214.GripperMap.holding
        self.holding = False

    def update(self, position, object_status, request):
        if not (self.low < position < self.high) or request < position:
            self.holding = False
        elif object_status == 2:
            self.holding = True
        elif object_status != 0:
            self.holding = False
        return self.holding


class GraspHold(R.GraspHold):
    """r214.GraspHold for position requests: a hold starts when the request first passes the position where the fingers
    meet the 60 mm cube, and it also ends when the Robotiq reaches a request short of fully closed (gOBJ 3 there)."""

    def __init__(self, max_s, command, closed=True):
        super().__init__(max_s, command.positions[-1], closed=closed)
        self.command = command

    def update(self, request, gripper_position, object_status, now, wrist_pos, wrist_quat):
        self.empty_closed_position = min(float(request), float(self.command.positions[-1]))
        return super().update(self.command.grips_cube(request), gripper_position, object_status, now, wrist_pos, wrist_quat)


# ----------------------------------------------------------------------------------------------------------------- policy
class Policy:
    """NumPy copy of the checkpoint's EMA actor (supermimic_thunder.core.networks.Policy): float64 arithmetic on the
    float32 weights. The simulator runs the same network under BF16 autocast when the checkpoint config says
    amp = "bf16"; this copy is the network without that rounding (README_ur5e.md gives the measured difference)."""

    def __init__(self, arrays, contract, source):
        self.mean = np.asarray(arrays["obs_mean"], dtype=np.float64).reshape(-1)
        self.std = np.asarray(arrays["obs_std"], dtype=np.float64).reshape(-1) + float(arrays["obs_eps"])
        n_layers = sum(1 for k in arrays if k.startswith("W"))
        self.layers = [(np.asarray(arrays[f"W{i}"], dtype=np.float64), np.asarray(arrays[f"b{i}"], dtype=np.float64))
                       for i in range(n_layers)]
        self.contract, self.source = contract, source
        if self.mean.shape != (OBS_DIM,) or self.layers[0][0].shape[1] != OBS_DIM or self.layers[-1][0].shape[0] != ACTION_DIM:
            raise ValueError(f"policy must map {OBS_DIM} inputs to {ACTION_DIM} actions")
        if not all(np.isfinite(v).all() for pair in self.layers for v in pair) or not np.isfinite(self.mean).all() \
                or not np.isfinite(self.std).all() or (self.std <= 0).any():
            raise ValueError("policy weights or normaliser statistics are not finite")
        check_contract(contract)
        consts = contract["consts"]
        self.scale = np.asarray(consts["scale"], dtype=float)
        self.up = np.asarray(consts["up_base"], dtype=float)
        self.gripper_mode = (contract.get("r311") or {}).get("gripper_mode", "binary")
        self.gripper_open_rad, self.gripper_closed_rad = float(consts["open_position"]), float(consts["closed_position"])

    def __call__(self, obs):
        h = (np.asarray(obs, dtype=np.float64) - self.mean) / self.std
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0.0)))        # ELU
        return h


def check_contract(contract):
    """Raise unless the checkpoint's saved interface is the one this module builds."""
    consts = contract["consts"]
    terms = [[name, dim] for name, dim in TERMS]
    saved = [[n, int(d[0]) // int(contract["history"])] for n, d in zip(consts["policy_terms"], consts["policy_term_dims"])]
    problems = []
    if int(contract["history"]) != HISTORY or saved != terms:
        problems.append(f"actor inputs {saved} x history {contract['history']} (expected {terms} x {HISTORY})")
    if int(contract["obs_dim"]) != OBS_DIM:
        problems.append(f"obs_dim {contract['obs_dim']} (expected {OBS_DIM})")
    if not np.allclose(consts["scale"], ARM_SCALE):
        problems.append(f"arm action scale {consts['scale']} (expected {list(ARM_SCALE)})")
    if not np.isclose(float(consts["dt"]), POLICY_DT):
        problems.append(f"policy step {consts['dt']} s (expected {POLICY_DT})")
    r311 = contract.get("r311") or {}
    if r311.get("gripper_mode", "binary") not in ("continuous", "binary"):
        problems.append(f"gripper mode {r311.get('gripper_mode')!r}")
    if float(r311.get("action_smoothing", 1.0)) != 1.0:
        problems.append(f"action smoothing {r311.get('action_smoothing')} (not implemented here)")
    if problems:
        raise ValueError("SuperMimic checkpoint does not match the deployment interface: " + "; ".join(problems))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.generic,)):
        return x.item()
    if hasattr(x, "tolist") and not isinstance(x, (str, bytes)):
        return x.tolist()
    return x


def _arrays_from_checkpoint(path):
    """EMA actor of a training checkpoint (keys agent / contract / config) as NumPy arrays. Needs torch to read the file;
    the training package and Isaac Sim are not needed."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["agent"].get("policy_ema")
    if sd is None:
        raise ValueError(f"{path} has no EMA policy (agent.policy_ema)")
    weights = sorted((k for k in sd if k.startswith("net.") and k.endswith(".weight")), key=lambda k: int(k.split(".")[1]))
    arrays = {"obs_mean": sd["obs_norm._mean"].numpy().reshape(-1), "obs_std": sd["obs_norm._std"].numpy().reshape(-1),
              "obs_eps": np.float64(1e-2)}                # rsl_rl EmpiricalNormalization: (x - mean) / (std + eps), eps 0.01
    for i, key in enumerate(weights):
        arrays[f"W{i}"] = sd[key].numpy()
        arrays[f"b{i}"] = sd[key[:-len("weight")] + "bias"].numpy()
    contract = _jsonable({k: ck["contract"][k] for k in ("obs_dim", "history", "policy_terms", "actor_widths", "consts", "r311")
                          if k in ck["contract"]})
    source = dict(checkpoint=str(path), sha256=_sha256(path), iteration=int(ck.get("iteration", -1)),
                  amp=str(ck["config"].get("amp")), policy_ema=float(ck["config"].get("policy_ema", 0.0)))
    return arrays, contract, source


def export_policy(checkpoint, out, check_obs=None, check_action=None):
    """Write the checkpoint's EMA actor as a small .npz that load_policy reads without torch. check_obs / check_action:
    optional simulator observations and the FP32 actions of the training package's policy for them (action_fp32 of
    tests/thunder_supermimic_record_sim_trace.py); when stored, every load checks the NumPy policy against them."""
    arrays, contract, source = _arrays_from_checkpoint(checkpoint)
    extra = {}
    if check_obs is not None:
        extra = dict(check_obs=np.asarray(check_obs, dtype=np.float32), check_action=np.asarray(check_action, dtype=np.float32))
    np.savez_compressed(out, contract=json.dumps(contract), source=json.dumps(source), **arrays, **extra)
    return load_policy(out)


def load_policy(path):
    """Policy from a training checkpoint (.pt, read with torch) or from an export_policy file (.npz, NumPy only)."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path)
        arrays = {k: z[k] for k in z.files if k not in ("contract", "source")}
        contract, source = json.loads(str(z["contract"])), json.loads(str(z["source"]))
        source["file"] = str(path)
    else:
        arrays, contract, source = _arrays_from_checkpoint(path)
    policy = Policy(arrays, contract, source)
    if "check_obs" in arrays:
        error = float(np.abs(np.stack([policy(o) for o in arrays["check_obs"]]) - arrays["check_action"]).max())
        if error > 1e-3:
            raise RuntimeError(f"NumPy policy differs from the recorded simulator FP32 actions by {error:.2e}")
        source["check_max_abs_error"] = error
    return policy
