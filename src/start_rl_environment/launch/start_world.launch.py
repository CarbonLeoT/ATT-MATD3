import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)


def generate_launch_description():
    package_share = get_package_share_directory('start_rl_environment')
    map_name = PythonExpression([
        "'map", LaunchConfiguration('map_number'), ".world'"
    ])
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('gazebo_ros'),
            'launch',
            'gazebo.launch.py')),
        launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'verbose': LaunchConfiguration('verbose'),
        }.items())

    return LaunchDescription([
        DeclareLaunchArgument('map_number', default_value='1'),
        AppendEnvironmentVariable(
            'GAZEBO_MODEL_PATH', os.path.join(package_share, 'models')),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('verbose', default_value='true'),
        DeclareLaunchArgument(
            'world',
            default_value=PathJoinSubstitution([
                package_share, 'worlds', map_name
            ]),
            description='SDF world file'),
        gazebo,
    ])
