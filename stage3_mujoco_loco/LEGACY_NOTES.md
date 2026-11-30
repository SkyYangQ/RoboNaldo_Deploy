# 我们的独立版本

原版保留在 `../stage3_mujoco/`，后续改动只在本目录。默认输出独立到 `artifacts/stage3_protocol_mujoco_loco/`。模型包和 Deploy 行走权重继续共用，未复制或修改权重。

# Stage 3 MuJoCo 代码阅读与修改指南

此目录是 `Stage3_model_2000_10Hz_protocols` 的独立 MuJoCo 适配层。
本次整理仅改变代码组织，不调整模型权重、观测协议或控制算法。
原交付包及其中依赖 Isaac Lab 的参考源码保持原样，作为核对依据。

## 从哪里读起

| 文件 | 负责什么 | 适合修改的内容 |
| --- | --- | --- |
| `simulation.py` | 加载 G1 场景、构造观测、ONNX 推理、PD 执行 | 初始球位、目标点、发球速度、关节映射 |
| `perception.py` | 10 Hz 球检测、历史缓存、球速估计与外推 | 传感器接口；注意保持采样协议 |
| `commands.py` | adapted command 与 kick timing | 追球参考位置、触发几何、踢后稳定 |
| `settings.py` | 时序和规划参数的默认值 | 起脚帧、预测窗、触发半径、锚点偏移等 |
| `gamepad.py` | SDL 语义按键、连接检测、摇杆死区 | 手柄读取与连接处理 |
| `app.py` | 命令行、窗口、手柄操作绑定、截图和报告 | 按键功能、相机、显示 |
| `geometry.py` | 四元数转旋转矩阵 | 坐标变换工具，四元数为 wxyz |
| `tests/test_protocol.py` | 协议边界测试 | 检测保持、外推、起脚门限和阶段边界 |

原入口 `scripts/play_stage3_protocol_mujoco_loco.py` 保留，启动命令不变。
`Trial`、`Xbox`、`rotation`、`ROOT` 仍可从旧入口导入。

## 每个控制步的顺序

先读 `simulation.py` 的 `Trial.step()`：

1. 读取 pelvis、torso 和球的当前仿真状态。
2. `BallDetection.update()`：到采样时刻才更新球检测和球速；返回给规划器的球位置可外推。
3. `CommandPlanner.update()`：先更新参考动作时钟，再生成适配后的锚点位置与朝向。
4. `Trial.build_observation()`：按交付包规范拼成 547 维 float32 观测。
5. `Trial.apply_policy()`：ONNX 输出 29 维动作，转换为目标关节角，执行四个物理步。
6. `Trial.record_step()`：记录高度、球速、参考帧等诊断数据。

策略控制为 50 Hz，物理为 200 Hz，球检测为 10 Hz。

## locomotion 与射门怎么衔接

这里使用同一个 actor，没有独立的行走策略切换，也没有添加 mode 输入。
`CommandPlanner.phase` 仅方便阅读和诊断，不进入神经网络。

- `approach`：参考帧保持在 0。adapted anchor 的水平位置由当前躯干位置向球偏移，朝向根据球方向生成。
- `kick`：预测球在 0.46 秒内进入偏置锚点周围 0.25 米区域，且球低于 0.75 米时，参考帧跳到 250，随后逐控制步前进。
- `stabilize`：参考帧大于 300 后，位置使用起脚时记录的支撑锚点；朝向锁存进入稳定阶段时的参考动作朝向。

位置适配主要在 `adapt_anchor()`；起脚条件主要在 `update_timing()`。
射门目标点还会单独进入 actor 观测，适配锚点的朝向并不是简单地朝向射门目标。

## 两种历史、两种重置

球历史包含 5 次独立检测，只有每 5 个控制步才移动一个槽位。
每次检测在当时的 pelvis 坐标系下记录，旧样本不会随机器人移动重新变换。
控制频率上的关节、动作、角速度和目标历史则每步更新。
规划器使用外推球位置，不会把外推位置写入 actor 的球历史。

- `Trial.reset()`：完整重置机器人、球、参考时钟、历史和上一动作。
- `Trial.serve()`：发新球并重置规划器；机器人、上一动作、历史和全局检测节拍保留。

这也意味着，发球使球瞬移后，下次检测的差分球速可能出现尖峰。本次为保持行为一致，没有更改该逻辑。

## 明确保留、尚未修正的地方

原参考代码的 booster 先计算 `ball_velocity - anchor_velocity`，随后
`_ball_circle_min_distance()` 又减一次 anchor velocity。因此适配层保留
`ball_velocity - 2 * anchor_velocity`。这存在重复扣除速度的疑点，不能在整理时
直接改成一次减法，否则可能改变既有模型的起脚行为。应作为单独的对比实验处理。

MuJoCo 适配层在参考动作结尾停留于最后一帧，等待手动发球或重置；没有照搬
Isaac Lab 的整套 episode 超时、奖励计算和自动重采样。当前不是完整训练环境，
也不是连续五球演示的精确复现。

`settings.py` 的默认值对应当前 model_2000，修改后会改变模型输入分布。
模型维度、关节顺序、限幅仍以交付包 `policy/contract.json` 和
`policy/sim_interface.json` 为依据；当前适配层不支持任意模型协议。

## 运行与验证

在 `/home/yang/RoboNaldo` 下执行：

```bash
# Xbox，启动后暂停：A 继续；X 重置并暂停；Menu 重置并开始；RB 发球
PYTHONNOUSERSITE=1 .envs/robonaldo/bin/python scripts/play_stage3_protocol_mujoco_loco.py --gamepad

# 10 秒无窗口测试与截图
PYTHONNOUSERSITE=1 .envs/robonaldo/bin/python scripts/play_stage3_protocol_mujoco_loco.py --headless --seconds 10

# 协议边界测试
PYTHONNOUSERSITE=1 PYTHONPATH=scripts .envs/robonaldo/bin/python -m unittest discover -s scripts/stage3_mujoco_loco/tests -v
```

本次重构前记录了静止球、运动球、重复发球三个场景，各 500 控制步。
重构后逐步对比 qpos/qvel、原始动作、参考帧和球历史，全部精确相同。
证据位于 `artifacts/stage3_refactor/comparison.json`，原入口备份和基线数组也在该目录。
这是重构等价性检查，不代表运动球射门成功率测试。

## 2026-11-29：增加手动独立 locomotion 切换

入口仍是本目录原适配层，射门 `Trial`、`commands.py`、`perception.py`、`settings.py` 未改。
新增 `switching.py` 包装原 Trial，按需加载 Deploy 的
`policy/loco_mode/LocoMode.py` 及其 YAML 指定的成熟独立行走权重。
这不是新增自动 MultiMode Planner，也不使用刚创建的 ScoreMultiMode 适配。

```bash
cd /home/yang/RoboNaldo
PYTHONNOUSERSITE=1 .envs/robonaldo/bin/python scripts/play_stage3_protocol_mujoco_loco.py --gamepad
```

当前按键（替代上文旧 RB 发球绑定）：

- B：进入独立 locomotion，并继续仿真。左摇杆前后控制前后速度，左右控制横移；右摇杆左右控制转向；居中请求零速度。
- RB / R1：切回原 free-kick 策略，并继续仿真。左摇杆恢复调节射门目标。
- LB / L1：原来的发球操作，不切换策略。
- A：暂停/继续；X：完整重置并暂停；Menu：完整重置并开始；View：退出。
- 键盘 L：独立 locomotion（零速度站立）；F：切回 free-kick；R：完整重置。

启动和完整重置默认仍为 free-kick。切换不重置机器人或球的物理状态。
从 locomotion 回 free-kick 时重启参考时钟、球检测历史和上一动作缓存；
当前已处于 free-kick 再按 RB 不重复清空。原发球规则、触发参数和奖励无修改。
本次没有增加动作插值；运动中直接切换的稳定性需实际观察，不能保证不跌倒。

Deploy 原行走配置的前后速度范围不对称，封装将摇杆中位映射为实际零速度，
避免原线性映射使中位变为0.15 m/s。其他行走网络、PD及动作处理调用原 LocoMode。

验证记录：`artifacts/stage3_protocol_mujoco/switching_validation.json`。

### 2026-11-29 行走输入修正

左摇杆只控制平移，右摇杆水平轴控制转向（SDL RIGHTX），匹配 Deploy 的操作分工。修正 locomotion 力矩上限的重复关节重排：该数组已是 motor 顺序，不再按网络顺序重排。仅修改 loco 副本，原版未动。

## clean3 10000 模型包（2026-11-30）

已增加独立 clean3 协议路径：传入含 manifest.json 的导出包时加载 Clean3Trial；不传 --package 时继续使用原 model_2000。没有覆盖原射门权重。

```bash
cd /home/yang/RoboNaldo
PYTHONNOUSERSITE=1 .envs/robonaldo/bin/python scripts/play_stage3_protocol_mujoco_loco.py --gamepad --package /home/yang/RoboNaldo/artifacts/imported_checkpoints/clean3_10000/mujoco_package
```

B 仍是 Deploy 独立 locomotion；RB 进入 clean3 MultiMode（网络内部按 Planner 自动行走→射门→稳定→行走），因此 RB 不是立即强制起脚。切换保持机器人与球的物理状态。LB 按 clean3 配置重新发球；左摇杆在 B 模式控制平移，右摇杆左右转向；RB 模式左摇杆调节目标。参考关键帧240，触发窗口0.4s/0.25m，参数来自交接包实际 env.yaml。

新增文件：export_clean3.py 导出；clean3_policy.py/clean3_planner.py 构造匹配的547维观测与切换逻辑；clean3_trial.py 连接现有手柄接口；validate_clean3.py 运行CPU诊断；render_clean3_replay.py 离线渲染轨迹。交接包中的 multi_mode_mdp.py、mdp/commands.py、mdp/observations.py 与本机参照源码逐字相同；manifest 记录交接包源文件哈希。使用包内参考动作和实际训练配置，weights_only=True 加载 checkpoint。

验证：ONNX/PyTorch 64组输入最大误差2.86e-6；5种随机种子发球+前方静态球+后方静态球，共7个10秒场景，全部状态有限，无pelvis低于0.4m事件，最低高度范围0.673～0.711m。每场触发2～3次射门，检测到任意机器人部位与球接触；这不是进球成功率，也不能认定都是有效脚部射门。B/RB往返切换不瞬移，原目录SHA256仍与保存快照一致。

结果：`/home/yang/RoboNaldo/artifacts/imported_checkpoints/clean3_10000/mujoco_validation/summary.json`。
视频：同目录 `clean3_10000_mujoco.mp4`，seed0实测轨迹，10秒640×480/25fps，黄色locomotion（含射后稳定）、白色tracking。仿真CPU运行；视频仅对保存的轨迹做EGL渲染，不运行Isaac或修改训练进程。

边界：当前使用 Deploy MJCF 平地接触物理、固定射门目标[0,6,.12]、干净观测/无随机lidar stale、均匀参考关键帧抽样，未恢复训练失败采样统计和整套Isaac奖励/终止规则。当前验证仅说明这套适配下短程运行正常，不证明完整sim-to-sim迁移成功或真机可用。CPU软件EGL尝试失败，回放最终使用可用的硬件EGL生成。

## 2026-11-30 模式颜色

实时界面与新渲染回放统一：独立 B locomotion、clean3 内部 locomotion（含射后稳定）为橙色 RGBA=(1,0.4,0,1)，tracking/射门为白色。由 colors.py 定义。已生成的旧视频不随代码更新改变颜色。原版目录未修改。

## U盘 clean3 5k～25k 对比（2026-11-30）

已从 writable/clean3_video_weights_5k_25k 复制五个权重到 artifacts/imported_checkpoints/clean3_usb，校验全部SHA256；与10k交接包的任务YAML、源码改动、观测补丁、动作文件哈希一致，复用其推理配置。model_9999与此前model_10000单独保留，不混称同一个权重。

每个权重运行相同7场×10秒，5个发球seed及前后静态球。五个模型全部7/7未出现pelvis<0.4m，全部7/7有任意身体触球，B/RB切换测试通过。最低pelvis高度依次0.691、0.686、0.664、0.643、0.644m；不能据此排名射门成功率或认定后期更好。详情与视频见 artifacts/imported_checkpoints/clean3_usb/validation，汇总comparison.json。

启动例子（25k）：

```bash
cd /home/yang/RoboNaldo
PYTHONNOUSERSITE=1 .envs/robonaldo/bin/python scripts/play_stage3_protocol_mujoco_loco.py --gamepad --package /home/yang/RoboNaldo/artifacts/imported_checkpoints/clean3_usb/packages/model_24999
```

将末尾替换为model_4999、model_9999、model_14999、model_19999可选其他保存点。新视频和界面使用橙色locomotion/白色tracking。

### 交互发球与颜色（2026-11-30）

clean3 启动/重置时只放置静止球，射后稳定结束也不再自动重置或发球。
LB 保留手动发球；射后模式切换和稳定时长保持不变。
B 独立手动 locomotion 为黄色；RB 策略内部 locomotion 为橙色，射门为白色。
这些修改需重启仿真生效；此前录制的视频使用的是当时的自动发球行为。

录制回放使用远景固定镜头：根据整个轨迹中的机器人、球及 target 范围取景，
红色球形标记并标注 TARGET。新轨迹逐帧存储 target；旧 clean3 诊断轨迹
未保存 target 时沿用其固定目标 [0, 6, 0.12]。不会改变策略观测或物理状态。

仅录制诊断（validate_clean3）在每个回合开始前随机 Target：相对机器人当前位置的世界坐标
X 偏移 [-4, 4] 米、Y 偏移 [4, 8] 米，高度 0.12 米；连续目标至少相隔 2.5 米。
回合内不自动移动 target，录制保存真实 target 轨迹。交互仿真不随机 target，
LB 只发球，目标由用户通过原手柄操作调整。旧轨迹回放不伪改 target。

2026-11-30：clean3 射后持续保持支撑位置和朝向，不自动追已踢远的球；
按 LB 手动发球后释放保持状态并恢复追球。完整重置和手动切换策略会重置规划器。
此项是 MuJoCo 交互逻辑，与训练时 2 秒后自动发球的逻辑不同。
