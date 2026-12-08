from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    defaults = {
        'map_number': '1',
        'robot_number': '3',
        'evaluate': 'false',
        'num_episodes': '3000',
        'max_steps': '400',
        'batch_size': '256',
        'buffer_size': '200000',
        'seed': '0',
        'actor_lr': '0.0001',
        'critic_lr': '0.0003',
        'gamma': '0.98',
        'tau': '0.005',
        'fc1': '256',
        'fc2': '256',
        'learning_interval': '1',
        'gradient_updates': '1',
        'update_actor_interval': '2',
        'warmup_steps': '3000',
        'step_sim_duration': '0.10',
        'physics_step_size': '0.002',
        'curriculum': 'true',
        'expl_decay_steps': '80000',
        'save_interval': '50',
        'image_save_interval': '50',
        'time_delta': '0.0',
        'checkpoint_dir': 'data/models/maddpg',
        'log_dir': 'data/tensor',
        'record_dir': 'data',
        'image_dir': 'image',
    }
    declarations = [
        DeclareLaunchArgument(name, default_value=default)
        for name, default in defaults.items()
    ]
    maddpg_node = Node(
        package='start_reinforcement_learning',
        executable='run_maddpg',
        name='maddpg_node',
        parameters=[
            {name: LaunchConfiguration(name) for name in defaults}
        ],
        output='screen',
    )
    return LaunchDescription(declarations + [maddpg_node])
