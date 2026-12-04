import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    robot_name = LaunchConfiguration('robot_name')
    robot_name_prefix = LaunchConfiguration('robot_name_prefix')
    package_path = get_package_share_directory('start_rl_environment')
    xacro_file = os.path.join(
        package_path, 'description', 'robot.urdf.xacro')
    if not os.path.exists(xacro_file):
        raise FileNotFoundError(f'Robot URDF does not exist: {xacro_file}')
    robot_description = xacro.process_file(xacro_file).toxml()

    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_entity',
        namespace=robot_name,
        arguments=[
            '-topic', 'robot_description',
            '-entity', robot_name,
            '-robot_namespace', robot_name,
            '-x', LaunchConfiguration('x'),
            '-y', LaunchConfiguration('y'),
            '-z', LaunchConfiguration('z'),
            '-Y', LaunchConfiguration('rotation'),
        ],
        output='screen')
    robot_state_publisher = Node(
        name='robot_state_publisher',
        namespace=robot_name,
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'frame_prefix': robot_name_prefix,
            'robot_description': robot_description,
            'use_sim_time': use_sim_time,
        }])

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Use simulation time'),
        robot_state_publisher,
        spawn_entity,
    ])
