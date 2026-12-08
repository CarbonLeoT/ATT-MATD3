# ATT-MATD3

基于 ROS 2 Humble、Gazebo Classic 11 和 PyTorch 的多机器人协同导航强化学习项目，实现了 **ATT-MATD3**（Per-Agent 注意力 + Twin Critic + 目标平滑与延迟更新），并配备 `libgz_stepper.so` 确定性物理步进、防抬头 URDF/雷达稳定化及 3 阶段课程学习。

## 环境与构建

系统要求 Ubuntu 22.04、ROS 2 Humble、Gazebo Classic 11、`uv` 与 CUDA 版 PyTorch（支持 GPU 优先）。

- **标准 ROS 2 环境**：
```bash
source /opt/ros/humble/setup.bash
uv venv --python /usr/bin/python3 --system-site-packages && uv sync
colcon build --symlink-install
source install/setup.bash
```

- **本机 `.deps/sysroot` 环境**：
```bash
source .deps/env.sh
colcon build --symlink-install --cmake-args -DCMAKE_PREFIX_PATH="$PWD/.deps/sysroot/usr"
source install/setup.bash
```

## 快速运行

**1. 启动 Gazebo 仿真（无界面默认）**：
```bash
ros2 launch start_rl_environment main.launch.py map_number:=1 robot_number:=3 seed:=0 gui:=false
```

**2. 启动 3,000 轮训练**（默认超参已内置，支持断点与最优检查点保存）：
```bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  checkpoint_dir:=data/models/att_matd3_3000 \
  log_dir:=data/tensor/att_matd3_3000 \
  record_dir:=data/records/att_matd3_3000 \
  image_dir:=data/images/att_matd3_3000
```

**3. 启动独立评测**（重启干净仿真后运行，`learn_steps = 0`，固定评测 Stage 3）：
```bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  evaluate:=true num_episodes:=100 max_steps:=400 seed:=0 \
  checkpoint_dir:=data/models/att_matd3_3000
```

**4. 运行测试**：
```bash
colcon test && colcon test-result --verbose
```

## 输出与实测参考

- **输出目录**：权重保存在 `checkpoint_dir/{robot,best/robot}/`；汇总指标在 `log_dir/{training,evaluation}/summary.json`；训练曲线用 `tensorboard --logdir data/tensor` 查看；轨迹图与表格在 `image_dir/` 与 `record_dir/simulation_records.{csv,xlsx}`。
- **实测表现（`map1`，三机器人）**：3,000 轮训练末 100 轮成功率 `74%`（`sim_dt ≈ 0.100s`）；100 轮 Stage 3 独立评测（`d_min = 5.0m`）最终权重 `robot/` 成功率 **`69%`**、平均奖励 `+10.40`。
