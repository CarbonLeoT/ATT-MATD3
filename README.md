# ATT-MATD3

基于 ROS 2 Humble、Gazebo Classic 11 和 PyTorch 的多机器人导航强化学习项目。当前实现了 **ATT-MATD3（Multi-Agent Attention TD3）**：结合按智能体独立建模的注意力模块（`MultiAgentAttentionBlock`）、Twin Critics 截断双 Q、目标策略平滑与延迟 Actor/Target 更新，配合确定性 Gazebo 步进控制与渐进课程学习，用于 `map1` 三机器人协同导航与避障。

## 核心架构与改进

- **ATT-MATD3 算法（`start_reinforcement_learning/maddpg_algorithm/`）**
  - **防饱和 Actor 设计**：隐藏层加入 `LayerNorm`，输出层采用 `uniform(-3e-3, 3e-3)` 小权重初始化，并在 Actor 损失中加入 pre-tanh 正则项，避免 `tanh` 输出饱和。
  - **Twin Critic + 注意力融合**：Critic 为每个智能体提供独立观测/动作 token 编码，经多头自注意力聚合后接入双 Q 网络（`q1_q2`），结合目标动作噪声平滑（target policy smoothing）、延迟 Actor/Target 更新（默认 `update_actor_interval:=2`）、按智能体独立 `dones[:, i]` 掩码及梯度裁剪。
  - **探索与热身策略**：线性噪声衰减（`expl_decay_steps`）、训练初期纯随机热身采样（默认 `warmup_steps:=3000`），移除早期近距离强制随机接管逻辑。
- **确定性 Gazebo 步进与传感器同步（`libgz_stepper.so` + `env_logic/logic.py`）**
  - 新增 C++ Gazebo Transport 插件客户端 `src/start_rl_environment/src/gz_stepper.cpp`（编译为 `libgz_stepper.so`），通过 `GazeboControl` 调用 `WorldControl::multi_step`，默认每步精确推进 `50` 个物理子步（`physics_step_size:=0.002`、`step_sim_duration:=0.10`）。
  - `_wait_for_step_sensors` 与 `_wait_for_post_reset_sensors` 在每步和每次环境重置后同步校验各机器人的 `/odom` 与 `/scan` 时间戳（含异步射线传感器 1-tick 微步补偿），保证仿真步长稳定在 `~0.100s`。
- **URDF / 雷达 / 复位稳定性（`start_rl_environment/`）**
  - `robot_core.xacro` 新增后支撑万向轮（`rear_caster_wheel`），`gazebo_control.xacro` 将最大轮矩与轮加速度调整为 `max_wheel_torque=20`、`max_wheel_acceleration=3.0`，`lidar.xacro` 将雷达抬高至 `z=0.25` 并设为 `25 Hz`，消除起步抬头及雷达误扫车身导致的第 1 步假碰撞。
  - `restart_environment.py` 在 `SetEntityState` 复位时清零线速度与角速度，支持 3 阶段难度递增课程（`curriculum:=true`）以及基于固定种子的 Stage 3 确定性评测布局。
- **工程与记录优化**
  - 采用 NumPy 向量化 `covermap` 更新、`O(1)` CSV 追加写入（`simulation_records.csv`）与周期性 `.xlsx` 导出。
  - 同时保存定期检查点（`checkpoint_dir/robot/`）与最佳表现检查点（`checkpoint_dir/best/robot/`），并在 `log_dir/{training,evaluation}/summary.json` 记录完整汇总统计。

## 环境与构建

- 系统依赖：Ubuntu 22.04、ROS 2 Humble、Gazebo Classic 11、`colcon`、`tmux`
- Python 环境：Python 3.10、`uv`、CUDA 版 PyTorch（支持 GPU 优先及 CPU 回退）

若系统使用项目根目录的 `.deps/sysroot`（内含预置 ROS 2 / Gazebo 依赖）与 `.venv`，在构建和运行前统一加载环境变量：

```bash
source .deps/env.sh
colcon build --symlink-install \
  --cmake-args -DCMAKE_PREFIX_PATH=/home/hyx/tt/sim/ATT-MATD3/.deps/sysroot/usr
source install/setup.bash
```

> 若使用系统级 `/opt/ros/humble`，可按常规方式 `source /opt/ros/humble/setup.bash && uv venv --python /usr/bin/python3 --system-site-packages && uv sync` 后运行 `colcon build --symlink-install`。`source .deps/env.sh` 亦会设置 `PYTHONDONTWRITEBYTECODE=1`，避免污染仓库中的 `__pycache__`。

## 运行训练

**终端 1**，启动仿真环境与三台机器人（默认 `gui:=false`、`real_time_update_rate=0`、`max_step_size=0.002`）：

```bash
source .deps/env.sh
source install/setup.bash
ros2 launch start_rl_environment main.launch.py \
  map_number:=1 robot_number:=3 seed:=0 gui:=false
```

等待 `/set_entity_state` 服务与 `/my_bot{0,1,2}/{odom,scan}` 话题就绪后，在 **终端 2** 启动 ATT-MATD3 3,000 回合完整训练（已对齐 `start_learning.launch.py` 默认超参）：

```bash
source .deps/env.sh
source install/setup.bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  map_number:=1 robot_number:=3 evaluate:=false \
  num_episodes:=3000 max_steps:=400 batch_size:=256 buffer_size:=200000 seed:=0 \
  actor_lr:=0.0001 critic_lr:=0.0003 gamma:=0.98 tau:=0.005 fc1:=256 fc2:=256 \
  learning_interval:=1 gradient_updates:=1 update_actor_interval:=2 \
  warmup_steps:=3000 step_sim_duration:=0.10 physics_step_size:=0.002 \
  curriculum:=true save_interval:=50 image_save_interval:=100 expl_decay_steps:=80000 \
  checkpoint_dir:=data/models/att_matd3_3000 \
  log_dir:=data/tensor/att_matd3_3000 \
  record_dir:=data/records/att_matd3_3000 \
  image_dir:=data/images/att_matd3_3000
```

短时 GPU 验证（250 回合小规模验证示例）：

```bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  map_number:=1 robot_number:=3 evaluate:=false \
  num_episodes:=250 max_steps:=350 batch_size:=256 buffer_size:=100000 seed:=0 \
  actor_lr:=0.0001 critic_lr:=0.0003 gamma:=0.98 tau:=0.005 fc1:=256 fc2:=256 \
  learning_interval:=1 gradient_updates:=1 update_actor_interval:=2 \
  warmup_steps:=1000 step_sim_duration:=0.10 physics_step_size:=0.002 \
  curriculum:=true save_interval:=50 image_save_interval:=25 expl_decay_steps:=25000 \
  checkpoint_dir:=data/models/matd3_val \
  log_dir:=data/tensor/matd3_val \
  record_dir:=data/records/matd3_val \
  image_dir:=data/images/matd3_val
```

## 独立评测与输出

重启干净的仿真进程后，将 `checkpoint_dir` 指向训练产物目录（例如 `data/models/att_matd3_3000/best`）运行独立评测：

```bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  map_number:=1 robot_number:=3 evaluate:=true \
  num_episodes:=20 max_steps:=400 seed:=0 \
  fc1:=256 fc2:=256 step_sim_duration:=0.10 physics_step_size:=0.002 \
  curriculum:=true image_save_interval:=2 \
  checkpoint_dir:=data/models/att_matd3_3000/best \
  log_dir:=data/tensor/att_matd3_3000_eval \
  record_dir:=data/records/att_matd3_3000_eval \
  image_dir:=data/images/att_matd3_3000_eval
```

评测模式关闭动作探索噪声，不写入经验回放池也不执行梯度更新（`learn_steps == 0`），并在 `curriculum:=true` 下固定评估最具挑战性的 Stage 3 场景。

训练与评测产物位置：
- **模型检查点**：`checkpoint_dir/robot/` 与 `checkpoint_dir/best/robot/`（包含各智能体 `agent_*_actor`、`agent_*_critic` 及其 target 权重）
- **汇总统计**：`log_dir/{training,evaluation}/summary.json`
- **TensorBoard 曲线**：`log_dir/`（运行 `tensorboard --logdir data/tensor` 查看）
- **轨迹与日志**：`record_dir/simulation_records.csv`、`record_dir/simulation_records.xlsx` 及 `image_dir/image*.png`

## 测试

运行包内单元测试与代码规范检查（`flake8` / `pep257` / 算法与环境回归测试）：

```bash
source .deps/env.sh
source install/setup.bash
colcon test
colcon test-result --verbose
```
