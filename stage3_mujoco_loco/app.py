"""Command-line entry, viewer, rendering and Xbox interactions.

This module does not construct policy observations or change planner equations.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from .geometry import rotation
from .gamepad import Xbox
from .simulation import ROOT
from .switching import SwitchableTrial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--gamepad', action='store_true', help='Xbox control; starts paused and runs until closed.')
    parser.add_argument('--seconds', type=float, default=10, help='Simulation duration; GUI holds final state, R repeats.')
    parser.add_argument('--package', type=Path, default=ROOT/'Stage3_model_2000_10Hz_protocols')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/stage3_protocol_mujoco_loco')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    if args.headless:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    if (args.package / 'manifest.json').is_file():
        from .clean3_trial import Clean3Trial
        trial = Clean3Trial(args.package.resolve())
    else:
        trial = SwitchableTrial(args.package.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    steps = round(args.seconds*50)
    def save():
        result = trial.report()
        (args.output/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'trace'}, indent=2), flush=True)
    if args.headless:
        for _ in range(steps):
            trial.step()
        with trial.mj.Renderer(trial.model, height=480, width=640) as renderer:
            from PIL import Image
            cam = trial.mj.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0, 1, .5], 4, 135, -20
            renderer.update_scene(trial.data, camera=cam)
            Image.fromarray(renderer.render()).save(args.output/'preview.png')
        save()
    else:
        import mujoco.viewer
        pad = Xbox() if args.gamepad else None
        paused = args.gamepad
        reset_requested = [False]
        mode_requested = [None]
        def key(code):
            if code in (ord('R'), ord('r')):
                reset_requested[0] = True
            elif code in (ord('L'), ord('l')):
                mode_requested[0] = 'locomotion'
            elif code in (ord('F'), ord('f')):
                mode_requested[0] = 'freekick'
        with mujoco.viewer.launch_passive(trial.model, trial.data, key_callback=key) as viewer:
            viewer.cam.lookat[:], viewer.cam.distance = [0, 1, .5], 4
            viewer.cam.azimuth, viewer.cam.elevation = 135, -20
            print(f'MuJoCo {args.package.name}: R = reset, L = locomotion (stand), F = policy, close window = exit.', flush=True)
            if pad:
                print('Xbox: A pause/resume, X reset (paused), Menu restart, B locomotion, RB free-kick, LB serve, left stick move/aim, right stick turn, View exit. STARTS PAUSED.', flush=True)
            while viewer.is_running():
                start = time.monotonic()
                pressed, axes, connected = pad.poll() if pad else (set(), np.zeros(3), True)
                if pad and not connected:
                    paused = True
                if 4 in pressed:  # SDL BACK / Xbox View
                    break
                with viewer.lock():
                    if 0 in pressed:  # SDL A
                        paused = not paused
                        print('Paused' if paused else 'Running', flush=True)
                    if 2 in pressed or 6 in pressed:  # SDL X / START
                        trial.reset()
                        paused = 2 in pressed
                        print('Reset; paused' if paused else 'Reset; running', flush=True)
                    if 1 in pressed:  # SDL B
                        mode_requested[0] = 'locomotion'
                    if 10 in pressed:  # SDL RIGHTSHOULDER
                        mode_requested[0] = 'freekick'
                    if mode_requested[0] is not None:
                        trial.select_mode(mode_requested[0])
                        mode_requested[0] = None
                        paused = False
                    if 9 in pressed:  # SDL LEFTSHOULDER: existing serve operation
                        trial.serve()
                        paused = False
                    if trial.mode == 'locomotion':
                        trial.walk_command[:] = [-axes[1], -axes[0], -axes[2]]
                    if pad and trial.mode == 'freekick' and np.any(axes):
                        r = rotation(trial.data.qpos[3:7])
                        trial.target[:2] += (r @ np.array([-axes[1], -axes[0], 0]))[:2]*.02
                    if reset_requested[0]:
                        trial.reset()
                        reset_requested[0] = False
                        paused = bool(pad)
                    if not paused and (pad or trial.tick < steps):
                        trial.step()
                        if trial.tick % steps == 0:
                            save()
                    if pad:
                        viewer.user_scn.ngeom = 1
                        mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.array([.12, .12, .12]), trial.target,
                                            np.eye(3).reshape(-1), np.array([1., .2, .1, .8], dtype=np.float32))
                viewer.sync()
                time.sleep(max(0, .02-(time.monotonic()-start)))

