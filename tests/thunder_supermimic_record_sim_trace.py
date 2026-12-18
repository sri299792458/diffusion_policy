"""Record a simulator trace of a SuperMimic policy for the offline deployment checks (tests/test_thunder_supermimic.py).

Runs in the Isaac Lab training environment, NOT in the deployment environment. It follows the R302 held-out evaluation
(302_supermimic_stack_a0_20261214/eval/heldout_eval.py, kind supermimic): same task config, held-out reset bank, uniform
sampler, the checkpoint's EMA policy built by the training package, continuous-gripper env map. It adds nothing to the
simulation; it only reads, per policy step and per env:

  at observation time (what the policy sees and what a real system would measure at that instant)
    obs            the env's 175 actor inputs
    root_p/q       robot base_link pose in the world;   wrist_p/q   wrist_3_link pose in the world
    ins_p/q, rec_p/q   carried (insertive) and bottom (receptive) cube poses in the world
    table_p        table root position in the world;    joint_pos   all 12 robot joints (names in joint_names)
    prev_action    env.action_manager.action (the env's previous raw action)
    episode_step   env.episode_length_buf
    action         the action the evaluation executes: EMA policy as the training package runs it (BF16 autocast when the
                   checkpoint config says amp = bf16)
    action_fp32    the same network and normaliser evaluated in FP32 (reference for the deployment loader)
  after env.step
    des_p/q        the arm term's OSC target (base_link) set from that action
    arm_scaled     the arm term's scaled action;        finger_target   the gripper term's finger_joint target (rad)
    post_wrist_p/q wrist_3_link pose in the world after the 12 physics substeps, before any reset
    done           the env reset in this step (the next row belongs to a new episode)

Usage (see the README section "SuperMimic state policy"):
    source <302 folder>/env.sh
    CUDA_VISIBLE_DEVICES=<idle gpu> $PY tests/thunder_supermimic_record_sim_trace.py --headless --device cuda:0 \
        --ckpt <model.pt> --out <trace.npz> [--rows 16] [--steps 200]
"""
import argparse
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument('--ckpt', type=Path, required=True)
p.add_argument('--code', default=os.environ.get('R302_CODE', '/data/kanth042/repos/supermimic-thunder-virtuoso'),
               help='SuperMimic training package checkout (supermimic_thunder)')
p.add_argument('--bank', type=Path, default=Path('/data/kanth042/datasets/umi_reset_from_defaults_20260911/'
                                                 '217_umi60_broad_uwdrive_tol15_20261006/Evaluation'))
p.add_argument('--rows', type=int, default=16, help='envs per reset family (4 families)')
p.add_argument('--steps', type=int, default=200, help='policy steps; > 160 so that every env passes a time-limit reset')
p.add_argument('--task-variant', default='official_loose')
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seed', type=int, default=770302)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import uwlab_tasks  # noqa: E402, F401
from uwlab_tasks.manager_based.manipulation.omnireset.mdp import events as event_module  # noqa: E402
from uwlab_tasks.manager_based.manipulation.omnireset.config.ur5e_robotiq_2f85 import (  # noqa: E402
    thunder_official_robotiq60_umi_broad_uwdrive_cfg as lab)


def main():
    sys.path.insert(0, a.code)
    from supermimic_thunder.core.agent import SuperMimicAgent
    from supermimic_thunder.core.config import SuperMimicConfig
    from supermimic_thunder.env_binding import TASKS, Binding, set_gripper_mode
    from supermimic_thunder.mdp import ThunderStackMDP

    task, cls = TASKS[a.task_variant]
    cfg = getattr(lab, cls)()
    pr = cfg.events.reset_from_reset_states.params
    pr['dataset_dir'] = str(a.bank)
    pr.pop('sgs', None)
    pr['sampler'] = 'uniform'
    F = len(pr['reset_types'])
    PER = a.rows
    N = F * PER
    cfg.scene.num_envs = N
    cfg.sim.device = a.device
    cfg.seed = a.seed
    torch.manual_seed(a.seed)
    env = gym.make(task, cfg=cfg).unwrapped
    dev = env.device

    # the policy, exactly as heldout_eval.py builds it
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    b = Binding(env)
    consts = b.constants()
    cc = ck['contract']['consts']
    consts['bottom_free'] = bool(cc.get('bottom_free', False))
    b.bottom_free = consts['bottom_free']
    if cc.get('physics_keep') is not None:
        b.set_physics_keep(cc['physics_keep'])
        consts['physics_keep'] = cc['physics_keep']
    assert cc.get('task_variant', 'stack') == a.task_variant, cc.get('task_variant')
    consts['critic_clock'] = cc.get('critic_clock', True)
    mdp = ThunderStackMDP(physics_dim=b.physics_dim, consts=consts, device=dev,
                          success_gradient_scale=ck['contract']['success_gradient_scale'],
                          done_temperature=ck['contract'].get('done_temperature', 0.005))
    agent = SuperMimicAgent(mdp, SuperMimicConfig(**{k: (tuple(v) if isinstance(v, list) else v)
                                                     for k, v in ck['config'].items()}), dev)
    agent.load_state_dict(ck['agent'])
    pol = agent.policy_ema.eval()
    r311 = ck['contract'].get('r311') or {}
    if r311.get('gripper_mode', 'binary') != 'binary':
        set_gripper_mode(env, r311['gripper_mode'])
    assert float(r311.get('action_smoothing', 1.0)) == 1.0, 'action smoothing is not recorded by this script'

    robot, ins, rec, table = (env.scene[n] for n in ('robot', 'insertive_object', 'receptive_object', 'table'))
    w3 = robot.body_names.index('wrist_3_link')
    arm, grip = env.action_manager.get_term('arm'), env.action_manager.get_term('gripper')
    resetter = env.event_manager.get_term_cfg('reset_from_reset_states').func
    context = env.reward_manager.get_term_cfg('progress_context').func

    post = {}
    orig_compute = env.termination_manager.compute

    def capture_post(*args, **kw):                 # after the physics substeps, before any reset (as Binding's hook)
        post['p'] = robot.data.body_link_pos_w[:, w3].clone()
        post['q'] = robot.data.body_link_quat_w[:, w3].clone()
        return orig_compute(*args, **kw)
    env.termination_manager.compute = capture_post

    with torch.inference_mode():
        rows = [torch.linspace(0, int(resetter.num_states[f]) - 1, PER, dtype=torch.float64).round().long().to(dev)
                for f in range(F)]
        orig_multi, orig_sample = torch.multinomial, event_module.sample_from_nested_dict

        def fixed_families(probs, num_samples, *args, **kw):
            if probs is resetter.probs and num_samples == N:
                return torch.arange(F, device=probs.device).repeat_interleave(PER)
            return orig_multi(probs, num_samples, *args, **kw)

        def fixed_rows(nested, indices):
            for f, ds in enumerate(resetter.datasets):
                if nested is ds:
                    assert len(indices) == PER, (len(indices), PER)
                    return orig_sample(nested, rows[f])
            return orig_sample(nested, indices)
        torch.multinomial = fixed_families
        event_module.sample_from_nested_dict = fixed_rows
        try:
            obs, _ = env.reset()
        finally:
            torch.multinomial = orig_multi
            event_module.sample_from_nested_dict = orig_sample

        keys = ('obs', 'root_p', 'root_q', 'wrist_p', 'wrist_q', 'ins_p', 'ins_q', 'rec_p', 'rec_q', 'table_p', 'joint_pos',
                'prev_action', 'episode_step', 'action', 'action_fp32', 'des_p', 'des_q', 'arm_scaled', 'finger_target',
                'post_wrist_p', 'post_wrist_q', 'done', 'terminated', 'success')
        TR = {k: [] for k in keys}
        for t in range(a.steps):
            o = obs['policy']
            TR['obs'].append(o.clone())
            TR['root_p'].append(robot.data.root_link_pos_w.clone())
            TR['root_q'].append(robot.data.root_link_quat_w.clone())
            TR['wrist_p'].append(robot.data.body_link_pos_w[:, w3].clone())
            TR['wrist_q'].append(robot.data.body_link_quat_w[:, w3].clone())
            TR['ins_p'].append(ins.data.root_link_pos_w.clone())
            TR['ins_q'].append(ins.data.root_link_quat_w.clone())
            TR['rec_p'].append(rec.data.root_link_pos_w.clone())
            TR['rec_q'].append(rec.data.root_link_quat_w.clone())
            TR['table_p'].append(table.data.root_pos_w.clone())
            TR['joint_pos'].append(robot.data.joint_pos.clone())
            TR['prev_action'].append(env.action_manager.action.clone())
            TR['episode_step'].append(env.episode_length_buf.clone())
            acts = pol(o)                                   # as executed by the evaluation (amp from the checkpoint)
            TR['action'].append(acts.clone())
            TR['action_fp32'].append(pol.net(pol.obs_norm(o)).float().clone())
            obs, _, term, trunc, _ = env.step(acts)
            TR['des_p'].append(arm._ee_pos_des.clone())
            TR['des_q'].append(arm._ee_quat_des.clone())
            TR['arm_scaled'].append(arm.processed_actions.clone())
            TR['finger_target'].append(grip.processed_actions.reshape(N, -1)[:, 0].clone())
            TR['post_wrist_p'].append(post['p'])
            TR['post_wrist_q'].append(post['q'])
            TR['done'].append((term | trunc).clone())
            TR['terminated'].append(term.clone())
            TR['success'].append(context.success.bool().clone())

    obs_mgr = env.observation_manager
    top_cfg = obs_mgr._group_obs_term_cfgs['policy'][obs_mgr.active_terms['policy'].index('wrist_height_above_table')]
    meta = dict(
        ckpt=str(a.ckpt), iteration=int(ck.get('iteration', -1)), task=task, task_variant=a.task_variant, seed=a.seed,
        bank=str(a.bank), families=list(pr['reset_types']), rows_per_family=PER, steps=a.steps, step_dt=float(env.step_dt),
        max_episode_length=int(env.max_episode_length), policy_amp=str(ck['config'].get('amp')),
        joint_names=list(robot.joint_names), policy_terms=list(obs_mgr.active_terms['policy']),
        policy_term_dims=[[int(x) for x in d] for d in obs_mgr.group_obs_term_dim['policy']],
        history_length=int(cfg.observations.policy.history_length),
        enable_corruption=bool(cfg.observations.policy.enable_corruption),
        table_top_offset=float(top_cfg.params['top_offset']),
        arm=dict(scale=[float(v) for v in cfg.actions.arm.scale_xyz_axisangle], action_frame=cfg.actions.arm.action_frame,
                 body_name=cfg.actions.arm.body_name, pose_error_clip_pos=cfg.actions.arm.pose_error_clip_pos,
                 pose_error_clip_rot=cfg.actions.arm.pose_error_clip_rot,
                 motion_stiffness=[float(v) for v in cfg.actions.arm.motion_stiffness],
                 motion_damping_ratio=[float(v) for v in cfg.actions.arm.motion_damping_ratio],
                 torque_limit=[float(v) for v in cfg.actions.arm.torque_limit]),
        gripper=dict(mode=r311.get('gripper_mode', 'binary'), open_command=[float(v) for v in grip._open_command.flatten()],
                     close_command=[float(v) for v in grip._close_command.flatten()], joint_names=list(grip._joint_names)),
        contract_r311=r311, contract_consts={k: cc[k] for k in ('scale', 'up_base', 'table_top_offset', 'closed_position',
                                                                'open_position', 'dt', 'non_arm', 'policy_terms',
                                                                'policy_term_dims', 'task_variant')})
    out = {k: torch.stack(v, 1).cpu().numpy() for k, v in TR.items()}
    out['env_origin'] = env.scene.env_origins.cpu().numpy()
    out['family'] = np.repeat(np.arange(F), PER)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, meta=json.dumps(meta), **out)
    print('TRACE_SAVED', a.out, {k: v.shape for k, v in out.items()}, flush=True)
    print('TRACE_META', json.dumps(meta), flush=True)


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
sys.stdout.flush()
os._exit(0)
