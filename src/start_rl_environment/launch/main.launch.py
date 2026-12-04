import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    package_name = 'start_rl_environment'
    package_launch = os.path.join(
        get_package_share_directory(package_name), 'launch')

    map_number_arg = DeclareLaunchArgument(
        'map_number', default_value='1',
        description='Number of the map to be launched')
    robot_number_arg = DeclareLaunchArgument(
        'robot_number', default_value='3',
        description='Number of robots to be launched')
    gui_arg = DeclareLaunchArgument(
        'gui', default_value='false', description='Start the Gazebo client')
    seed_arg = DeclareLaunchArgument(
        'seed', default_value='0', description='Robot spawn random seed')

    start_world = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_launch, 'start_world.launch.py')),
        launch_arguments={
            'map_number': LaunchConfiguration('map_number'),
            'robot_number': LaunchConfiguration('robot_number'),
            'gui': LaunchConfiguration('gui'),
        }.items())
    start_robots = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_launch, 'start_robots.launch.py')),
        launch_arguments={
            'map_number': LaunchConfiguration('map_number'),
            'robot_number': LaunchConfiguration('robot_number'),
            'seed': LaunchConfiguration('seed'),
        }.items())

    return LaunchDescription([
        map_number_arg,
        robot_number_arg,
        gui_arg,
        seed_arg,
        start_world,
        start_robots,
    ])
