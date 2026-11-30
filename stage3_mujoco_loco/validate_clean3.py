"""Headless CPU diagnostic scenarios, no renderer or training-process changes."""
import argparse,json
from pathlib import Path
import numpy as np
from .clean3_trial import Clean3Trial
from .geometry import rotation
from .simulation import ROOT
p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
results=[]
previous_target=None
for name,seed,side in [(f'sampled_seed_{i}',i,None) for i in range(5)]+[('front_static',42,1),('rear_static',42,-1)]:
 t=Clean3Trial(a.package,seed)
 # Only recorded diagnostics randomize targets; interactive play stays manual.
 t._previous_target=previous_target
 t.randomize_target()
 previous_target=t.target.copy()
 if side is not None:
  heading=rotation(t.data.qpos[3:7])[:2,0];heading/=np.linalg.norm(heading)
  t.data.qpos[t.bqa:t.bqa+3]=np.r_[t.data.xpos[t.torso,:2]+side*heading,.12]
  t.data.qvel[t.bva:t.bva+6]=0
  t.mj.mj_forward(t.model,t.data);t.policy.reset_history()
 initial=t.data.qpos.copy();check=[];trajectory=[];modes=[];targets=[]
 for i in range(500):
  t.step();trajectory.append(t.data.qpos.copy());modes.append(t.planner.mode);targets.append(t.target.copy())
  if i%25==0:check.append(dict(time=float(t.data.time),root=t.data.qpos[:3].tolist(),mode=t.planner.phase,frame=t.planner.frame))
 result=t.report();result.update(scenario=name,seed=seed,initial_qpos=initial.tolist(),trace=check)
 results.append(result);(a.output/f'{name}.json').write_text(json.dumps(result,indent=2))
 print(name, 'fall',t.fall_time,'triggers',t.planner.triggers,'contact_steps',t.contact_steps,flush=True)
 # Save a trajectory for offline CPU rendering without repeating simulation.
 if name=='sampled_seed_0':
  np.savez(a.output/'sampled_seed_0_replay.npz',qpos=np.array(trajectory),mode=np.array(modes),target=np.array(targets),dt=.02)
# Switching must preserve all physical state; verify each direction.
t=Clean3Trial(a.package);q=t.data.qpos.copy();v=t.data.qvel.copy();t.select_mode('locomotion');np.testing.assert_array_equal(t.data.qpos,q);np.testing.assert_array_equal(t.data.qvel,v)
for _ in range(25):t.step()
q=t.data.qpos.copy();v=t.data.qvel.copy();t.select_mode('freekick');np.testing.assert_array_equal(t.data.qpos,q);np.testing.assert_array_equal(t.data.qvel,v)
for _ in range(25):t.step()
summary=dict(scenarios=results,switch_roundtrip_finite=True,scope='Seven 10-second diagnostics; any body contact is not a shot or goal. No success-rate claim.')
(a.output/'summary.json').write_text(json.dumps(summary,indent=2))
