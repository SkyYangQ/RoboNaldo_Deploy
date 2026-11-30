"""Record consecutive kicks without resetting robot or physics between balls."""
import json, os, subprocess, sys
import numpy as np
from .simulation import ROOT
from .clean3_trial import Clean3Trial

base=ROOT/'artifacts/imported_checkpoints/clean3_usb'
out=base/'recordings_continuous_hold'
out.mkdir(parents=True,exist_ok=True)
for n in (9999,14999,19999,24999):
    t=Clean3Trial(base/'packages'/f'model_{n}',seed=20261130)
    t.target_rng=np.random.default_rng(20261130)
    t.randomize_target(); t.serve()
    events=[dict(time=0.,event='initial_manual_serve',target=t.target.tolist())]
    qpos=[];modes=[];targets=[];kick_end=None;move_at=None;serve_at=None;serves=1
    previous=t.planner.mode
    for step in range(1500):
        t.step()
        now=float(t.data.time)
        if previous=='tracking' and t.planner.mode=='locomotion':
            kick_end=now
            if serves<3:
                move_at=step+200
                serve_at=move_at+25
            events.append(dict(time=round(now,2),event='kick_tracking_finished'))
        previous=t.planner.mode
        if move_at is not None and step==move_at:
            t.randomize_target()
            events.append(dict(time=round(now,2),event='target_moved',target=t.target.tolist()))
        if serve_at is not None and step==serve_at:
            t.serve();serves+=1
            events.append(dict(time=round(now,2),event='manual_serve',number=serves))
            move_at=serve_at=None
        qpos.append(t.data.qpos.copy());modes.append(t.planner.mode);targets.append(t.target.copy())
    report=t.report();report.update(events=events,requested_serves=3,actual_serves=serves)
    (out/f'model_{n}_report.json').write_text(json.dumps(report,indent=2))
    trajectory=out/f'model_{n}_replay.npz'
    np.savez(trajectory,qpos=qpos,mode=modes,target=targets,dt=.02)
    subprocess.run([sys.executable,'-m','stage3_mujoco_loco.render_clean3_replay',
        '--trajectory',str(trajectory),'--output',str(out/f'model_{n}_dual.mp4'),
        '--label',f'clean3 {(n+1)//1000}k continuous','--dual'],check=True,env=dict(os.environ,MUJOCO_GL='egl'))
    print(n,'complete fall',t.fall_time,'serves',serves,'events',events,flush=True)
