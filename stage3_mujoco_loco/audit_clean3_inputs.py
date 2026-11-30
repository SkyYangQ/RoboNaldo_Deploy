"""Diagnostic only: capture policy inputs and compare post-kick goal handling."""
import json
import copy
from pathlib import Path
import numpy as np
from .clean3_trial import Clean3Trial
from .simulation import ROOT
out=ROOT/'artifacts/imported_checkpoints/clean3_usb/input_audit'
out.mkdir(exist_ok=True)
parts={'command':(0,58),'anchor_pos':(58,61),'anchor_ori':(61,67),'omega':(67,82),'q':(82,227),'dq':(227,372),'action_history':(372,517),'ball':(517,532),'target':(532,547)}
summary=[]
round_rng_states={}
for variant in ['baseline','hold_after_kick','training_respawn']:
 for n in ([4999,9999,14999,19999,24999] if variant=='baseline' else [24999]):
  t=Clean3Trial(ROOT/f'artifacts/imported_checkpoints/clean3_usb/packages/model_{n}',seed=20261130)
  t.target_rng=np.random.default_rng(20261130)
  update=t.planner.update
  def wrapped(*args,**kwargs):
   if variant=='training_respawn':kwargs['respawn']=t.policy.serve
   goal,ori=update(*args,**kwargs)
   if variant=='hold_after_kick' and t.planner.mode=='locomotion' and t.planner.stable_pos is not None:
    t.planner.goal=t.planner.stable_pos.copy();t.planner.ori=t.planner.stable_ori.copy()
   return t.planner.goal,t.planner.ori
  t.planner.update=wrapped
  for k in range(3):
   if variant=='baseline':
    round_rng_states[(n,k)]=copy.deepcopy(t.policy.rng.bit_generator.state)
   else:
    t.policy.rng.bit_generator.state=copy.deepcopy(round_rng_states[(n,k)])
   t.reset();t.randomize_target();t.serve()
   obs=[];actions=[];heights=[];modes=[];phases=[];goals=[];tilts=[]
   for i in range(500 if variant=='baseline' else 1500):
    t.step();obs.append(t.policy.last_obs.copy());actions.append(t.policy.last_action_il.copy())
    heights.append(t.data.qpos[2]);modes.append(t.planner.mode);phases.append(t.planner.phase);goals.append(t.planner.goal.copy())
    tilts.append(float(np.degrees(np.arccos(np.clip(t.planner.ori[2,2],-1,1)))))
   obs=np.array(obs);actions=np.array(actions)
   transitions=[i for i in range(1,len(phases)) if phases[i]!=phases[i-1]]
   fi=next((i for i,h in enumerate(heights) if h<.4),None)
   events=[]
   for i in sorted(set(transitions+([] if fi is None else [max(1,fi-25),fi,min(len(phases)-1,fi+25)]))):
    events.append(dict(time=round((i+1)*.02,2),phase=phases[i],previous=phases[i-1],height=heights[i],goal=goals[i].tolist(),goal_tilt=tilts[i],action_delta=float(abs(actions[i]-actions[i-1]).max()),terms={name:dict(delta_max=float(abs(obs[i,a:b]-obs[i-1,a:b]).max()),abs_max=float(abs(obs[i,a:b]).max())) for name,(a,b) in parts.items()}))
   name=f'{variant}_{n}_round{k+1}'
   np.savez_compressed(out/f'{name}.npz',obs=obs,actions=actions,height=heights,mode=modes,phase=phases,goal=goals,goal_tilt=tilts)
   record=dict(name=name,fall=t.fall_time,target=t.target.tolist(),events=events)
   summary.append(record)
   print(name,'fall',t.fall_time,'transitions',[(round((i+1)*.02,2),phases[i]) for i in transitions],flush=True)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
