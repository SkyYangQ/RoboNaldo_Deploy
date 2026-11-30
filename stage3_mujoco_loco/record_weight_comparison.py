"""Record matched multi-target rounds for the imported clean3 weight set."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .clean3_trial import Clean3Trial
from .simulation import ROOT

base=ROOT/'artifacts/imported_checkpoints/clean3_usb'
out=base/'recordings_dual_targets_hold'
out.mkdir(parents=True,exist_ok=True)
for iteration in (4999,9999,14999,19999,24999):
    trial=Clean3Trial(base/'packages'/f'model_{iteration}',seed=20261130)
    trial.target_rng=np.random.default_rng(20261130)
    qpos=[];modes=[];targets=[];rounds=[];reports=[]
    for round_index in range(3):
        trial.reset()
        trial.randomize_target()
        # Explicit launch for this recorded round only; interactive play stays manual.
        trial.serve()
        initial_ball=trial.data.qpos[trial.bqa:trial.bqa+3].copy()
        initial_velocity=trial.data.qvel[trial.bva:trial.bva+3].copy()
        for _ in range(500):
            trial.step()
            qpos.append(trial.data.qpos.copy())
            modes.append(trial.planner.mode)
            targets.append(trial.target.copy())
            rounds.append(round_index+1)
        report=trial.report()
        report.update(round=round_index+1,initial_ball=initial_ball.tolist(),initial_ball_velocity=initial_velocity.tolist())
        reports.append(report)
        print(f'{iteration}: round {round_index+1}/3 finished',flush=True)
    trajectory=out/f'model_{iteration}_replay.npz'
    np.savez(trajectory,qpos=qpos,mode=modes,target=targets,round=rounds,dt=.02)
    (out/f'model_{iteration}_report.json').write_text(json.dumps(reports,indent=2))
    subprocess.run([sys.executable,'-m','stage3_mujoco_loco.render_clean3_replay',
                    '--trajectory',str(trajectory),'--output',str(out/f'model_{iteration}_dual.mp4'),
                    '--label',f'clean3 {(iteration+1)//1000}k','--dual'],check=True,
                   env=dict(os.environ,MUJOCO_GL='egl'))
    print(f'{iteration}: video ready',flush=True)
