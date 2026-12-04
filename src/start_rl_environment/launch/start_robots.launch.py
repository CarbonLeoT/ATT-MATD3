import math
import os

import numpy as np
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import TextSubstitution
from simple_launch import SimpleLauncher


sl = SimpleLauncher()
sl.declare_arg('map_number', default_value=1)
sl.declare_arg('robot_number', default_value=3)
sl.declare_arg('seed', default_value=0)


def gen_robot_list(number_of_robots, map_number, seed=0):
    map1_locations = [
        [-0.6, -8, math.pi / 4],
        [1.8, -8, 3 * math.pi / 4],
        [1.8, -1, 5 * math.pi / 4],
        [-0.6, -1, -math.pi / 4],
        [-0.94, -5.1, 0],
        [1.94, -5.1, -math.pi],
        [0.47, -3.02, -math.pi / 2],
    ]
    map2_locations = [
        [9.2, -3, 3 * math.pi / 4],
        [9.2, -1.07, -3 * math.pi / 4],
        [-0.55, -1.2, -math.pi / 4],
        [-0.8, -10.2, math.pi / 4],
        [-0.93, -5.1, 0],
        [1.93, -5.1, math.pi],
        [1.53, -9.9, 3 * math.pi / 4],
    ]
    locations = map1_locations if map_number == 1 else map2_locations
    indices = np.random.default_rng(seed).choice(
        len(locations), number_of_robots, replace=False)

    robots = []
    for index in indices:
        x, y, rotation = locations[index]
        number = len(robots)
        robots.append({
            'name': f'my_bot{number}',
            'x_pose': x,
            'y_pose': y,
            'z_pose': 0.3,
            'rotation': rotation,
        })
    return robots


def launch_setup():
    package_name = 'start_rl_environment'
    package_path = get_package_share_directory(package_name)
    xacro_file = os.path.join(
        package_path, 'description', 'robot.urdf.xacro')
    robots = gen_robot_list(
        sl.arg('robot_number'), sl.arg('map_number'), sl.arg('seed'))

    for robot in robots:
        sl.include(
            package_name,
            'spawn_robots.launch.py',
            'launch/',
            launch_arguments={
                'robot_urdf': xacro_file,
                'x': TextSubstitution(text=str(robot['x_pose'])),
                'y': TextSubstitution(text=str(robot['y_pose'])),
                'z': TextSubstitution(text=str(robot['z_pose'])),
                'robot_name': robot['name'],
                'robot_name_prefix': robot['name'] + '/',
                'robot_namespace': 'my_bot_ns' + robot['name'][-1],
                'use_sim_time': 'true',
                'rotation': TextSubstitution(
                    text=str(robot['rotation'])),
            }.items())
    return sl.launch_description()


generate_launch_description = sl.launch_description(
    opaque_function=launch_setup)
