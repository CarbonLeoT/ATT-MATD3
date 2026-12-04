# ATT-MATD3

基于 ROS 2 Humble、Gazebo Classic 和 PyTorch 的三机器人导航强化学习项目。当前有效算法是带集中式 Critic 的 MADDPG；仓库中的双 Critic 和 Attention 代码尚未启用。

## 环境

- Ubuntu 22.04、ROS 2 Humble、Gazebo Classic 11、colcon
- Python 3.10、uv
- CUDA 12.8 版 PyTorch 2.8.0（也支持 CPU，但默认优先使用 GPU）

安装 ROS 依赖后，在项目根目录创建 Python 环境：

```bash
source /opt/ros/humble/setup.bash
uv venv --python /usr/bin/python3 --system-site-packages
uv sync
```

构建工作空间：

```bash
source .venv/bin/activate
colcon build --symlink-install
source install/setup.bash
```

## 运行

终端 1，启动地图和三台机器人；无界面服务器模式为默认：

```bash
ros2 launch start_rl_environment main.launch.py map_number:=1 robot_number:=3
```

终端 2，启动默认 3000 回合训练：

```bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  map_number:=1 robot_number:=3
```

短时 GPU 验证可覆盖训练参数：

```bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  num_episodes:=2 max_steps:=100 batch_size:=32 buffer_size:=1000 \
  learning_interval:=10 save_interval:=1 \
  checkpoint_dir:=data/models/smoke log_dir:=data/tensor/smoke
```

模型保存在 `checkpoint_dir/robot/`。每个智能体都有 Actor、Critic、目标 Actor 和目标 Critic 文件。

启动独立评测前重新启动仿真，然后运行：

```bash
ros2 launch start_reinforcement_learning start_learning.launch.py \
  evaluate:=true num_episodes:=1 max_steps:=100 \
  checkpoint_dir:=data/models/smoke log_dir:=data/tensor/smoke
```

评测模式关闭动作探索、跳过经验池和梯度更新，并从上述目录加载模型。训练与评测均支持 `seed` 参数，默认值为 0。

训练输出包括 `data/tensor/` 下的 TensorBoard 事件、`data/simulation_records.xlsx` 和 `image/` 下的轨迹图。查看曲线：

```bash
uv run tensorboard --logdir data/tensor
```

测试：

```bash
colcon test
colcon test-result --verbose
```
