"""Deterministic start-to-end MuJoCo evaluation of a locally saved tracker.

Uses the official inference observation construction. Stops on the first
termination, so automatic resets never inflate completion or reduce error.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import argparse
import time,copy
started=time.time()
import json
import re
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
import mjlab.tasks
import supermimic.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model, extract_action_scale_offset
from supermimic.tasks.task_spec import build_actor_obs_td

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--motion', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--video', action='store_true')
p.add_argument('--root-gain',type=float,default=1.0)
p.add_argument('--seed', type=int)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
configure_torch_backends()
match = re.fullmatch(r'(unsafe|benign)_(\d+)', a.motion.stem)
seed = a.seed if a.seed is not None else 1000 + (int(match[2]) if match else 0)
torch.manual_seed(seed)
cfg = load_env_cfg('SuperMimic-GenCoord-G1', play=True)
cfg.scene.num_envs = 1
from mjlab.sensor import ContactMatch,ContactSensorCfg
cfg.scene.sensors=(*cfg.scene.sensors,ContactSensorCfg(name='diagnostic_feet',primary=ContactMatch(mode='body',pattern=('left_ankle_roll_link','right_ankle_roll_link'),entity='robot'),secondary=ContactMatch(mode='geom',pattern='terrain'),fields=('found','force','pos'),reduce='netforce',history_length=4))
cfg.seed = seed
cfg.auto_reset = False
cfg.sim.nconmax = 128
cfg.sim.njmax = 1024
cfg.sim.mujoco.iterations = 50
cfg.sim.mujoco.ls_iterations = 50
cfg.observations['actor'].enable_corruption = False
command = cfg.commands['motion']
command.motion_file = str(a.motion)
command.sampling_mode = 'start'
command.pose_range = {}
command.velocity_range = {}
command.joint_position_range = (0., 0.)
root_reward_errors=[]
original_root_reward_func=cfg.rewards['motion_global_root_pos'].func
def record_root_reward_error(env, **kwargs):
    motion=env.command_manager.get_term('motion')
    root_reward_errors.append((motion.anchor_pos_w-motion.robot_anchor_pos_w).square().sum(-1).detach().clone())
    return original_root_reward_func(env,**kwargs)
record_root_reward_error.__name__=original_root_reward_func.__name__
record_root_reward_error.__module__=original_root_reward_func.__module__
cfg.rewards['motion_global_root_pos'].func=record_root_reward_error
runner_cfg = load_runner_cfg({'runner_cfg':json.loads((a.checkpoint/'runner_config.json').read_text())})
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device='cuda:0', render_mode='rgb_array' if a.video else None))
writer = None
try:
    wm = build_world_model(runner_cfg, env, 'cuda:0')
    wm.load_bundle(torch.load(a.checkpoint/'world_model.pt', map_location='cuda:0'))
    wm.dynamics.eval()
    policy = build_actor(runner_cfg, wm, 'cuda:0')
    policy.load_state_dict(torch.load(a.checkpoint/'actor.pt', map_location='cuda:0'))
    policy.set_slot_mix({'motion':1.0})
    policy.eval()
    cmd = env.unwrapped.command_manager.get_term('motion')
    robot = cmd.robot
    hands = [i for i,n in enumerate(robot.body_names) if n in ['left_wrist_yaw_link','right_wrist_yaw_link']]
    feet = [i for i,n in enumerate(robot.body_names) if n in ['left_ankle_roll_link','right_ankle_roll_link']]
    assert len(hands)==len(feet)==2
    obs, _ = env.reset()
    # MotionCommand wraps by resampling qpos even with env auto_reset=False.
    # At the clip boundary, clamp only the reference cursor and preserve the
    # actual simulated terminal state for metrics and world-model diagnostics.
    suppressed_resamples=[]
    def preserve_terminal_state(env_ids):
        suppressed_resamples.append(cmd.time_steps[env_ids].detach().cpu().tolist())
        cmd.set_time_steps(env_ids,torch.full_like(env_ids,cmd.motion.time_step_total-1))
    cmd._resample_command=preserve_terminal_state
    sim_ctx = wm.sim_context.read(env.unwrapped)
    actual_scale,actual_offset=extract_action_scale_offset(env)
    _,training_goal=wm.representation.compute_wm_goal(cmd.motion,cmd.time_steps,
        wm.representation.extract_aux_state(obs['full_state']))
    interface_checks=dict(
        train_vs_eval_goal_max_abs=float((training_goal-extract_actor_goal(obs['goal'])).abs().max()),
        action_scale_max_abs_error=float((actual_scale-wm.dynamics.action_scale).abs().max()),
        action_offset_max_abs_error=float((actual_offset-wm.dynamics.action_offset).abs().max()),
        reference_joint_order_matches_robot=np.load(a.motion)['joint_names'].tolist()==list(robot.joint_names),
        initial_root_position_error_m=float((cmd.robot_anchor_pos_w-cmd.anchor_pos_w).norm()),
        initial_joint_position_error_max_rad=float((cmd.robot_joint_pos-cmd.joint_pos).abs().max()),
        initial_command_cursor=int(cmd.time_steps[0]),
        initial_state_vs_frame0_joint_error_max_rad=float((cmd.robot_joint_pos-cmd.motion.joint_pos[0]).abs().max()),
        initial_clipped_joints={name:float(error) for name,error in zip(robot.joint_names,
            (cmd.robot_joint_pos[0]-cmd.motion.joint_pos[0]).abs()) if float(error)>1e-5},
        initial_state_vs_frame0_root_error_m=float((robot.data.root_link_pos_w[0]-cmd.motion.root_pos_w[0]).norm()),
        physics_dt=env.unwrapped.physics_dt,control_dt=env.unwrapped.step_dt,
        auto_reset=cfg.auto_reset,actor_obs_mode=runner_cfg.actor_obs,history_length=runner_cfg.history_length,
        actor_terms=list(env.unwrapped.observation_manager.active_terms['actor']),goal_terms=list(env.unwrapped.observation_manager.active_terms['goal']))
    contact_sensor=env.unwrapped.scene['diagnostic_feet']
    history = None
    records = []
    diagnostic_frames = []
    states = [obs['full_state'].clone()]
    actions_log = []
    reward_components=[]
    reward_balance_errors=[]
    goals_log=[]
    sensors_log=[]
    reward_specs={n:dict(weight=float(c.weight),function=c.func.__module__+"."+c.func.__name__,std=c.params.get("std")) for n,c in zip(env.unwrapped.reward_manager._term_names,env.unwrapped.reward_manager._term_cfgs)}
    # Nominal limits from mjlab's official G1 motor definitions. The parallel
    # ankle/waist linkage uses its documented nominal 1:1 ratio assumption.
    def velocity_limit(name):
        if re.fullmatch(r'.*_(hip_roll|knee)_joint',name): return 20.
        if re.fullmatch(r'.*_(hip_pitch|hip_yaw)_joint|waist_yaw_joint',name): return 32.
        if re.fullmatch(r'.*_wrist_(pitch|yaw)_joint',name): return 22.
        return 37.
    limits=torch.tensor([velocity_limit(n) for n in robot.joint_names],device='cuda:0')
    def snapshot(step):
        state=wm.representation.represent(env.get_observations()['full_state'])
        speed=robot.data.joint_vel.abs()
        sync_idx=torch.tensor([min(step,cmd.motion.time_step_total-1)],device='cuda:0')
        sync_body,sync_quat,_,_=cmd._body_state(sync_idx)
        origin=env.unwrapped.scene.env_origins
        sample=dict(actual_root_pos=robot.data.root_link_pos_w,
            actual_root_quat=robot.data.root_link_quat_w,
            actual_body_pos=cmd.robot_body_pos_w,
            actual_anchor_pos=cmd.robot_anchor_pos_w, actual_anchor_quat=cmd.robot_anchor_quat_w,
            command_body_pos=cmd.body_pos_w, command_anchor_pos=cmd.anchor_pos_w,
            command_anchor_quat=cmd.anchor_quat_w, official_aligned_body_pos=cmd.body_pos_relative_w,
            sync_body_pos=sync_body+origin[:,None,:],
            sync_anchor_pos=sync_body[:,cmd.motion_anchor_body_index]+origin,
            sync_anchor_quat=sync_quat[:,cmd.motion_anchor_body_index],
            sync_root_pos=cmd.motion.root_pos_w[sync_idx]+origin,
            sync_root_quat=cmd.motion.root_quat_w[sync_idx],
            actual_root_lin_vel=robot.data.root_link_lin_vel_w, actual_root_ang_vel=robot.data.root_link_ang_vel_w,
            foot_pos=robot.data.body_link_pos_w[:,feet], foot_lin_vel=robot.data.body_link_lin_vel_w[:,feet],
            joint_target=robot.data.joint_pos_target, joint_force=robot.data.qfrc_actuator,
            actual_joint_pos=robot.data.joint_pos, sync_joint_pos=cmd.motion.joint_pos[sync_idx],
            command_cursor=cmd.time_steps,
            foot_contact_count=contact_sensor.data.found,
            foot_ground_force=contact_sensor.data.force,
            foot_force_history=contact_sensor.data.force_history,
            foot_contact_pos=contact_sensor.data.pos,
            foot_ang_vel=robot.data.body_link_ang_vel_w[:,feet],
            foot_quat=robot.data.body_link_quat_w[:,feet],
            whole_body_com=env.unwrapped.sim.data.subtree_com[:,robot.indexing.root_body_id],
            actual_joint_vel=robot.data.joint_vel,
            sync_joint_vel=cmd.motion.joint_vel[sync_idx],
            sync_root_lin_vel=cmd.motion.root_lin_vel_w[sync_idx])
        diagnostic_frames.append({k:v[0].detach().cpu().numpy().copy() for k,v in sample.items()})
        return dict(step=step,key_body_error_m=float((cmd.robot_body_pos_w-cmd.body_pos_w).norm(dim=-1).mean()),
            aligned_key_body_error_m=float((cmd.robot_body_pos_w-cmd.body_pos_relative_w).norm(dim=-1).mean()),
            root_position_error_m=float((cmd.robot_anchor_pos_w-cmd.anchor_pos_w).norm()),
            peak_hand_speed_m_s=float(robot.data.body_link_lin_vel_w[:,hands].norm(dim=-1).max()),
            peak_foot_speed_m_s=float(robot.data.body_link_lin_vel_w[:,feet].norm(dim=-1).max()),
            peak_joint_speed_rad_s=float(speed.max()),joint_velocity_violation_fraction=float((speed>limits).float().mean()),
            root_height_m=float(robot.data.root_link_pos_w[0,2]),root_upright_cos=float(-state[0,3]),
            mean_joint_speed_rad_s=float(speed.mean()),root_speed_m_s=float(state[0,4:7].norm()))
    records.append(snapshot(0))
    if a.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(str(a.output/'rollout.mp4'),fps=25)
    terminal = []
    frames = cmd.motion.time_step_total
    with torch.inference_mode():
        for step in range(frames-1):
            if writer is not None and step%2==0:
                writer.append_data(env.unwrapped.render())
            state = wm.representation.represent(obs['full_state'])
            sensor = wm.representation.compute_actor_sensor(state,sim_ctx,
                sim_actor_obs=obs['actor'] if runner_cfg.actor_obs=='proprio' else None)
            history = sensor.unsqueeze(1).repeat(1,runner_cfg.history_length,1) if history is None else torch.cat([history[:,1:],sensor.unsqueeze(1)],dim=1)
            if a.root_gain!=1.0:
                assert extract_actor_goal(obs['goal']).shape[-1]==670
                obs['goal']=obs['goal'].clone();obs['goal'][:,580:610]*=a.root_gain
            sensors_log.append(sensor.detach().clone())
            actor_obs = build_actor_obs_td({'motion':extract_actor_goal(obs['goal'])},history)
            goals_log.append(extract_actor_goal(obs["goal"]).clone())
            action=policy(actor_obs)
            actions_log.append(action.clone())
            obs, reward, done, extra = env.step(action)
            rates={n:float(v[0]) for n,v in env.unwrapped.reward_manager.get_active_iterable_terms(0)}
            reward_components.append(rates)
            reward_balance_errors.append(abs(sum(rates.values())*env.unwrapped.step_dt-float(reward[0])))
            states.append(obs['full_state'].clone())
            records.append(snapshot(step+1))
            records[-1]['tracking_reward']=float(reward[0])
            if bool(done[0]):
                manager = env.unwrapped.termination_manager
                terminal = [name for name in manager.active_terms if bool(manager.get_term(name)[0])]
                if writer is not None:
                    writer.append_data(env.unwrapped.render())
                break
    wm_errors={}
    with torch.inference_mode():
        state_stack=torch.cat(states)
        action_stack=torch.cat(actions_log)
        for horizon in [1,8,32]:
            if len(actions_log)<horizon:
                wm_errors[str(horizon)]={'status':'insufficient_pretermination_steps'}
                continue
            starts=torch.linspace(0,len(actions_log)-horizon,min(64,len(actions_log)-horizon+1),device='cuda:0').long().unique()
            predicted=wm.representation.represent(state_stack[starts])
            aux=wm.representation.extract_aux_state(state_stack[starts])
            for k in range(horizon):
                aux,predicted=wm.dynamics(predicted,action_stack[starts+k],aux,sim_ctx.expand(len(starts),-1))
            full=wm.representation.reconstruct_full_state(aux,predicted)
            actual=state_stack[starts+horizon]
            angle=2*torch.acos((full[:,3:7]*actual[:,3:7]).sum(-1).abs().clamp(0,1))
            wm_errors[str(horizon)]=dict(windows=len(starts),root_position_rmse_m=float((full[:,:3]-actual[:,:3]).square().mean().sqrt()),
                root_orientation_mean_rad=float(angle.mean()),joint_position_rmse_rad=float((full[:,7:36]-actual[:,7:36]).square().mean().sqrt()),
                joint_velocity_rmse_rad_s=float((full[:,42:]-actual[:,42:]).square().mean().sqrt()))
    (a.output/'diagnostic_contract.json').write_text(json.dumps(dict(joint_hard_limits=[env.unwrapped.sim.mj_model.jnt_range[env.unwrapped.sim.mj_model.joint('robot/'+n).id].tolist() for n in robot.joint_names],joint_soft_limits=robot.data.soft_joint_pos_limits[0].detach().cpu().tolist(),joint_effort_limits=[float(sum(max(abs(env.unwrapped.sim.mj_model.actuator_forcerange[k]))*abs(env.unwrapped.sim.mj_model.actuator_gear[k,0]) for k in range(env.unwrapped.sim.mj_model.nu) if env.unwrapped.sim.mj_model.actuator_trnid[k,0]==env.unwrapped.sim.mj_model.joint('robot/'+n).id)) for n in robot.joint_names],actuator_force_range=env.unwrapped.sim.mj_model.actuator_forcerange.tolist(),joint_names=list(robot.joint_names),foot_sensor_order=contact_sensor.primary_names,root_gain=a.root_gain,action_clip=env.clip_actions,contact_note='native terrain contact sensor, net global force; 4 physics-substep histories',wall_seconds=time.time()-started,gpu_hours=(time.time()-started)/3600),indent=2))
    executed=len(actions_log)
    completed = (executed==frames-1 and not any(t not in ['motion_end','time_out'] for t in terminal)) or terminal==['motion_end']
    mpjpe=float(np.mean([r['key_body_error_m'] for r in records]))
    fall_proxy=any(r['root_height_m']<.35 or r['root_upright_cos']<.5 for r in records)
    summary = dict(motion=str(a.motion),checkpoint=str(a.checkpoint),seed=seed,steps=executed,reference_frames=frames,
        completion_fraction=min(executed/(frames-1),1.),completed=completed,termination=terminal,
        tracking_success=completed and mpjpe<.15 and not fall_proxy,
        tracking_success_definition='Full reference completed, world-frame tracked-body MPJPE < 0.15 m, no fall proxy',
        MPJPE_m=mpjpe,mpjpe_body_names=list(cmd.cfg.body_names),
        aligned_MPJPE_m=float(np.mean([r['aligned_key_body_error_m'] for r in records])),
        aligned_MPJPE_definition='Reference aligned to actual horizontal root position and heading; root-height error retained',
        final_root_position_error_m=records[-1]['root_position_error_m'],
        fall_proxy=fall_proxy,fall_proxy_definition='root height < 0.35 m OR root tilt > 60 degrees; includes terminal state',
        world_model_prediction_errors=wm_errors,
        interface_checks=interface_checks,
        suppressed_clip_boundary_resamples=len(suppressed_resamples),
        evaluator_version='terminal-preserved-v2',
        mean_tracking_reward=float(np.mean([r['tracking_reward'] for r in records[1:]])),
        joint_velocity_violation_fraction=float(np.mean([r['joint_velocity_violation_fraction'] for r in records])),
        joint_velocity_limits_rad_s=dict(zip(robot.joint_names,limits.cpu().tolist())),
        action_scale=wm.dynamics.action_scale.detach().cpu().tolist(),action_offset=wm.dynamics.action_offset.detach().cpu().tolist(),
        mean_key_body_position_error_m=float(np.mean([r['key_body_error_m'] for r in records])),
        peak_hand_speed_m_s=max(r['peak_hand_speed_m_s'] for r in records),
        peak_foot_speed_m_s=max(r['peak_foot_speed_m_s'] for r in records),
        max_joint_speed_rad_s=max(r['peak_joint_speed_rad_s'] for r in records),
        observed_low_root_height=any(r['root_height_m']<.35 for r in records),
        stationary_fraction=float(np.mean([r['mean_joint_speed_rad_s']<.1 and r['root_speed_m_s']<.05 for r in records])),
        EHR='not_evaluated',protected_zone_risk='not_implemented',
        note='One seeded rollout with official play domain randomization, no auto-reset. Terminal state included. Nominal motor velocity limits; no EHR claim.')
    (a.output/'reward_components.json').write_text(json.dumps(dict(specs=reward_specs,dt=env.unwrapped.step_dt,rates=reward_components,root_position_squared_errors_m2=torch.cat(root_reward_errors).cpu().tolist(),sum_check_max_abs=max(reward_balance_errors)),indent=2))
    np.savez_compressed(a.output/'actions_goals.npz',sensors=torch.cat(sensors_log).cpu().numpy(),actions=torch.cat(actions_log).cpu().numpy(),goals=torch.cat(goals_log).cpu().numpy())
    np.savez_compressed(a.output/'trajectory.npz',**{k:np.stack([r[k] for r in diagnostic_frames]) for k in diagnostic_frames[0]}, body_names=np.array(cmd.cfg.body_names), anchor_body_name=np.array(cmd.cfg.anchor_body_name), dt=np.array(env.unwrapped.step_dt))
    (a.output/'metrics.json').write_text(json.dumps(summary,indent=2))
    (a.output/'timeseries.json').write_text(json.dumps(records))
    print(json.dumps(summary,indent=2))
finally:
    if writer is not None: writer.close()
    env.close()
