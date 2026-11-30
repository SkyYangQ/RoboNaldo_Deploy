# Stage3 MuJoCo loco

从原工作目录 scripts/stage3_mujoco_loco 迁入的开发版本，包含推理、权重导出、手柄控制、双视角回放及实验录制脚本。
机器人模型、FreeKick 接口、独立 LocoMode 从本 Git 仓库加载。

已包含 30k MuJoCo 导出包：`packages/model_29999/`（约 2.8 MiB）。
包含 ONNX 策略、动作参考和配套配置，不包含原始训练 `.pt`。

在仓库根目录运行（本机现有 Python 环境）：

```bash
PYTHONNOUSERSITE=1 /home/yang/RoboNaldo/.envs/robonaldo/bin/python \
  stage3_mujoco_loco/play.py --gamepad \
  --package stage3_mujoco_loco/packages/model_29999
```

A 暂停/继续；B 独立手动行走（黄色）；RB 策略内部行走/射门（橙色/白色）；LB 手动发球。
射后保持支撑目标，手动发球后恢复追球。交互仿真中目标由用户调节。

模型包通过 --package 指定，也可切换到其他导出包路径。
其他机器安装下述依赖后，可将上述 Python 路径替换为自己的 Python。
录制脚本沿用原实验布局：
数据根目录默认是本仓库的父目录，可通过 ROBONALDO_DATA_ROOT 环境变量修改；
其中 artifacts/imported_checkpoints/clean3_usb 存放权重包及生成的视频。

导出示例：

```bash
python -m stage3_mujoco_loco.export_clean3 --checkpoint /path/model.pt --output /path/new_package
```

导出依赖与权重匹配的配置、动作及源代码快照，参见 export_clean3.py。
运行依赖 MuJoCo、NumPy、ONNX Runtime、PyTorch、PyYAML；导出另需 ONNX，视频需 imageio、imageio-ffmpeg、Pillow。
历史实验说明见 LEGACY_NOTES.md，其中路径保留原记录，不是新入口。
