from .paths import DEPLOY_ROOT
"""Render a stored MuJoCo trajectory; no policy rollout or Isaac simulation."""
import argparse
from pathlib import Path
import numpy as np
import mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from .simulation import ROOT
from .colors import LOCOMOTION_RGBA, TRACKING_RGBA
p=argparse.ArgumentParser();p.add_argument('--trajectory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--label',default='clean3 10000');p.add_argument('--dual',action='store_true');p.add_argument('--no-wall',action='store_true');a=p.parse_args()
x=np.load(a.trajectory)
m=mujoco.MjModel.from_xml_path(str(DEPLOY_ROOT/'g1_description/scene_with_ball.xml'));d=mujoco.MjData(m)
ball=m.body('ball').id;wall=m.body('box').id;geoms=[i for i in range(m.ngeom) if m.geom_bodyid[i] not in (0,ball,wall)]
if a.no_wall:
 for i in range(m.ngeom):
  if m.geom_bodyid[i]==wall:m.geom_rgba[i,3]=0
# Older diagnostic trajectories used the fixed target but did not store it.
targets=x['target'] if 'target' in x else np.array([0.,6.,.12])
if targets.ndim==1: targets=np.repeat(targets[None],len(x['qpos']),axis=0)
ball_q=m.jnt_qposadr[m.body_jntadr[ball]]
round_ids=x['round'] if 'round' in x else np.ones(len(x['qpos']),dtype=int)
framing={}
for round_id in np.unique(round_ids):
 ids=np.flatnonzero(round_ids==round_id)
 # Keep the actor and target readable; do not zoom out for a departed ball.
 points=np.concatenate([x['qpos'][ids,:3],targets[ids],x['qpos'][ids[:1],ball_q:ball_q+3]])
 lo=points.min(axis=0);hi=points.max(axis=0)
 center=(lo+hi)/2;center[2]=.5
 radius=max(2.5,float(np.linalg.norm(hi-lo)/2)+.5)
 distance=max(9.,radius/np.sin(np.deg2rad(m.vis.global_.fovy/2)))*1.05
 framing[round_id]=(center,distance)
cam=mujoco.MjvCamera();cam.azimuth=135;cam.elevation=-25
with mujoco.Renderer(m,height=480,width=640) as renderer,imageio.get_writer(a.output,fps=25,codec='libx264',quality=7) as writer:
 for i in range(0,len(x['qpos']),2):
  d.qpos[:]=x['qpos'][i];mujoco.mj_forward(m,d)
  mode=str(x['mode'][i]);m.geom_rgba[geoms]=TRACKING_RGBA if mode=='tracking' else LOCOMOTION_RGBA
  cam.lookat[:],cam.distance=framing[round_ids[i]]
  frames=[]
  for angle in ([135,225] if a.dual else [135]):
   cam.azimuth=angle
   renderer.update_scene(d,camera=cam)
   scene=renderer.scene
   mujoco.mjv_initGeom(scene.geoms[scene.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                      np.array([.2,.2,.2]),targets[i],np.eye(3).reshape(-1),
                      np.array([1.,.15,.1,1.],dtype=np.float32))
   scene.ngeom+=1
   frame=Image.fromarray(renderer.render());draw=ImageDraw.Draw(frame)
   # Small screen-space target label, independent of MuJoCo's large default font.
   view=scene.camera[0]
   eye=(scene.camera[0].pos+scene.camera[1].pos)/2
   delta=targets[i]-eye
   forward=np.asarray(view.forward);up=np.asarray(view.up)
   right=np.cross(forward,up);depth=np.dot(delta,forward)
   if depth>0:
    focal=240/np.tan(np.deg2rad(m.vis.global_.fovy/2))
    px=320+focal*np.dot(delta,right)/depth
    py=240-focal*np.dot(delta,up)/depth
    draw.text((px,py-18),'TARGET',font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12),fill='white',stroke_width=1,stroke_fill='black')
   draw.rectangle((0,0,640,24),fill='black');draw.text((8,5),f'{a.label} | {i*.02:.2f}s | {mode} | round {round_ids[i]} | view {angle}',fill='white')
   frames.append(np.asarray(frame))
  writer.append_data(np.concatenate(frames,axis=1))
print(a.output)
