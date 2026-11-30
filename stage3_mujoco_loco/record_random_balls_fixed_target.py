"""Five independent 8-second trials, resetting physical state before each ball."""
import json,os,subprocess,sys
import numpy as np
from .simulation import ROOT
from .clean3_trial import Clean3Trial
from .geometry import rotation
base=ROOT/'artifacts/imported_checkpoints/clean3_usb'
out=base/'recordings_fixed_target_random_balls_40s';out.mkdir(parents=True,exist_ok=True)
sample_rng=np.random.default_rng(30518)
angles=sample_rng.uniform(-180,180,5)
distances=sample_rng.uniform(1.5,3.0,5)
velocity_angles=sample_rng.uniform(-180,180,5)
speeds=sample_rng.uniform(0.5,1.6,5)
for n in (14999,19999,24999):
 t=Clean3Trial(base/'packages'/f'model_{n}',seed=20261130)
 wall=t.model.geom('box_geom').id;t.model.geom_contype[wall]=0;t.model.geom_conaffinity[wall]=0
 t.target_rng=np.random.default_rng(20261130)
 qpos=[];modes=[];targets=[];rounds=[];reports=[]
 for index,angle in enumerate(angles):
  t.reset();r=rotation(t.data.qpos[3:7]);yaw=np.arctan2(r[1,0],r[0,0]);f=np.array([np.cos(yaw),np.sin(yaw)]);left=np.array([-np.sin(yaw),np.cos(yaw)])
  t.target[:]=[6.,0.,.12]
  t.serve();theta=yaw+np.deg2rad(angle);radial=np.array([np.cos(theta),np.sin(theta)])
  anchor=t.data.xpos[t.torso,:2].copy();t.data.qpos[t.bqa:t.bqa+3]=np.r_[anchor+distances[index]*radial,.12];velocity_yaw=yaw+np.deg2rad(velocity_angles[index]);velocity=speeds[index]*np.array([np.cos(velocity_yaw),np.sin(velocity_yaw)]);t.data.qvel[t.bva:t.bva+6]=np.r_[velocity,0,0,0,0]
  t.mj.mj_forward(t.model,t.data);t.policy.ball_history=None;t.policy.ball_counter=0;t.policy.refresh_sim()
  target_world=t.target.copy()
  for _ in range(400):
   t.step();qpos.append(t.data.qpos.copy());modes.append(t.planner.mode);targets.append(t.target.copy());rounds.append(index+1)
  result=t.report();result.update(round=index+1,ball_bearing_deg=float(angle),initial_ball_distance_m=float(distances[index]),initial_ball_speed_m_s=float(speeds[index]),velocity_bearing_deg=float(velocity_angles[index]),target=target_world.tolist());reports.append(result)
 traj=out/f'model_{n}_replay.npz';np.savez(traj,qpos=qpos,mode=modes,target=targets,round=rounds,dt=.02)
 (out/f'model_{n}_report.json').write_text(json.dumps(reports,indent=2))
 subprocess.run([sys.executable,'-m','stage3_mujoco_loco.render_clean3_replay','--trajectory',str(traj),'--output',str(out/f'model_{n}_dual.mp4'),'--label',f'clean3 {(n+1)//1000}k reset','--dual','--no-wall'],check=True,env=dict(os.environ,MUJOCO_GL='egl'))
 print(n,[(r['fall_time_s'],r['triggers']) for r in reports],flush=True)
