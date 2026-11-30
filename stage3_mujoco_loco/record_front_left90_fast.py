"""Diagnostic: continuous multi-direction incoming balls, no episode resets."""
import json, os, subprocess, sys
import numpy as np
from .simulation import ROOT
from .clean3_trial import Clean3Trial
from .geometry import rotation

base=ROOT/'artifacts/imported_checkpoints/clean3_usb'
out=base/'recordings_front_left90_speed16_40s';out.mkdir(parents=True,exist_ok=True)
angles=[0,20,-20,30,-30,10]
for n in (14999,19999,24999):
 t=Clean3Trial(base/'packages'/f'model_{n}',seed=20261130)
 # Rotate initial root orientation 90 degrees about world Z before setting target and ball.
 q=t.data.qpos[3:7].copy(); c=np.sqrt(.5)
 t.data.qpos[3:7]=[c*q[0]-c*q[3],c*q[1]-c*q[2],c*q[2]+c*q[1],c*q[3]+c*q[0]]
 t.mj.mj_forward(t.model,t.data);t.policy.refresh_sim();t.planner.height=float(t.policy.state_cmd.torso_pos_w[2])
 t.target_rng=np.random.default_rng(20261130)
 def set_forward_target():
  r=rotation(t.data.qpos[3:7]);yaw=np.arctan2(r[1,0],r[0,0]);forward=np.array([np.cos(yaw),np.sin(yaw)])
  t.target[:]=np.r_[t.data.qpos[:2]+6.*forward,.12]
 set_forward_target()
 events=[];qpos=[];modes=[];targets=[];served=0;last_serve=-1;move_at=None;serve_at=None;previous=t.planner.mode
 def launch(index,now):
  angle=angles[index%len(angles)];r=rotation(t.data.qpos[3:7]);yaw=np.arctan2(r[1,0],r[0,0]);theta=yaw+np.deg2rad(angle)
  radial=np.array([np.cos(theta),np.sin(theta)]);distance=1.5;speed=1.6
  # Keep LB planner/history behavior, then place the ball at the selected bearing.
  t.serve();anchor=t.data.xpos[t.torso,:2].copy()
  t.data.qpos[t.bqa:t.bqa+3]=[*list(anchor+distance*radial),.12]
  t.data.qvel[t.bva:t.bva+6]=[*list(-speed*radial),0,0,0,0]
  t.mj.mj_forward(t.model,t.data);t.policy.ball_history=None;t.policy.ball_counter=0;t.policy.refresh_sim()
  target_local=r.T @ (t.target-t.data.qpos[:3])
  events.append(dict(time=round(now,2),event='serve',target_lateral_robot_m=float(target_local[1]),bearing_deg=angle,distance_m=distance,speed_m_s=speed,position=t.data.qpos[t.bqa:t.bqa+3].tolist(),velocity=t.data.qvel[t.bva:t.bva+3].tolist(),target=t.target.tolist()))
 launch(0,0.);served=1;last_serve=0
 for step in range(2000):
  t.step();now=float(t.data.time)
  if previous=='tracking' and t.planner.mode=='locomotion':
   events.append(dict(time=round(now,2),event='tracking_finished'))
   if served<len(angles):move_at=step+200;serve_at=move_at+25
  previous=t.planner.mode
  # If a ball never triggers a kick, advance after eight seconds to cover other bearings.
  if move_at is None and served<len(angles) and step-last_serve>=375 and t.planner.mode!='tracking':
   move_at=step;serve_at=step+25
  if move_at is not None and step==move_at:
   set_forward_target()
   events.append(dict(time=round(now,2),event='target_moved',target=t.target.tolist()))
  if serve_at is not None and step==serve_at:
   launch(served,now);served+=1;last_serve=step;move_at=serve_at=None
  qpos.append(t.data.qpos.copy());modes.append(t.planner.mode);targets.append(t.target.copy())
 report=t.report();report.update(events=events,actual_serves=served,scope='Forward and front-side test; no robot reset.')
 (out/f'model_{n}_report.json').write_text(json.dumps(report,indent=2))
 traj=out/f'model_{n}_replay.npz';np.savez(traj,qpos=qpos,mode=modes,target=targets,dt=.02)
 subprocess.run([sys.executable,'-m','stage3_mujoco_loco.render_clean3_replay','--trajectory',str(traj),'--output',str(out/f'model_{n}_dual.mp4'),'--label',f'clean3 {(n+1)//1000}k left90 1.6mps','--dual'],check=True,env=dict(os.environ,MUJOCO_GL='egl'))
 print(n,'completed',served,'serves',t.planner.triggers,'triggers','fall',t.fall_time,flush=True)
