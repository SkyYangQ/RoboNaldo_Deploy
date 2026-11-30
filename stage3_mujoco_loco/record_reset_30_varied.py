"""Five independent 8-second trials, resetting physical state before each ball."""
import json,os,subprocess,sys
import numpy as np
from .simulation import ROOT
from .clean3_trial import Clean3Trial
from .geometry import rotation
base=ROOT/'artifacts/imported_checkpoints/clean3_usb'
out=base/'recordings_reset_30deg_varied_front_40s';out.mkdir(parents=True,exist_ok=True)
angles=[-25,-15,15,25,0]
velocity_offsets=[6,-5,5,-6,8]
for n in (14999,19999,24999):
 t=Clean3Trial(base/'packages'/f'model_{n}',seed=20261130)
 wall=t.model.geom('box_geom').id;t.model.geom_contype[wall]=0;t.model.geom_conaffinity[wall]=0
 t.target_rng=np.random.default_rng(20261130)
 qpos=[];modes=[];targets=[];rounds=[];reports=[]
 for index,angle in enumerate(angles):
  t.reset();r=rotation(t.data.qpos[3:7]);yaw=np.arctan2(r[1,0],r[0,0]);f=np.array([np.cos(yaw),np.sin(yaw)]);left=np.array([-np.sin(yaw),np.cos(yaw)])
  if index in (1,2):
   sign=-1 if index==1 else 1
   t.target[:]=np.r_[t.data.qpos[:2]+6.1237*f+sign*3.5355*left,.12]
  else:t.randomize_target()
  t.serve();theta=yaw+np.deg2rad(angle);radial=np.array([np.cos(theta),np.sin(theta)])
  vel_theta=theta+np.pi+np.deg2rad(velocity_offsets[index]);vel=.8*np.array([np.cos(vel_theta),np.sin(vel_theta)])
  anchor=t.data.xpos[t.torso,:2].copy();t.data.qpos[t.bqa:t.bqa+3]=np.r_[anchor+1.5*radial,.12];t.data.qvel[t.bva:t.bva+6]=np.r_[vel,0,0,0,0]
  t.mj.mj_forward(t.model,t.data);t.policy.ball_history=None;t.policy.ball_counter=0;t.policy.refresh_sim()
  target_world=t.target.copy()
  for _ in range(400):
   t.step();qpos.append(t.data.qpos.copy());modes.append(t.planner.mode);targets.append(t.target.copy());rounds.append(index+1)
  result=t.report();result.update(round=index+1,incoming_bearing_deg=angle,velocity_offset_deg=velocity_offsets[index],target=target_world.tolist());reports.append(result)
 traj=out/f'model_{n}_replay.npz';np.savez(traj,qpos=qpos,mode=modes,target=targets,round=rounds,dt=.02)
 (out/f'model_{n}_report.json').write_text(json.dumps(reports,indent=2))
 subprocess.run([sys.executable,'-m','stage3_mujoco_loco.render_clean3_replay','--trajectory',str(traj),'--output',str(out/f'model_{n}_dual.mp4'),'--label',f'clean3 {(n+1)//1000}k reset','--dual','--no-wall'],check=True,env=dict(os.environ,MUJOCO_GL='egl'))
 print(n,[(r['fall_time_s'],r['triggers']) for r in reports],flush=True)
