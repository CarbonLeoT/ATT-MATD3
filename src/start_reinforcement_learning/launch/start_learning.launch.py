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
        'max_steps': '500',
        'batch_size': '2000',
        'buffer_size': '1000000',
        'seed': '0',
        'learning_interval': '100',
        'gradient_updates': '1',
        'save_interval': '10',
        'time_delta': '0.3',
        'checkpoint_dir': 'data/models/maddpg',
        'log_dir': 'data/tensor',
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
