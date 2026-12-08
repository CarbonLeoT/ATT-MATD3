import math
import os

from ament_index_python.packages import get_package_share_directory
from gazebo_msgs.srv import DeleteEntity, SetEntityState, SpawnEntity
from geometry_msgs.msg import Point, Pose, Quaternion, Twist
import numpy as np
import rclpy
from rclpy.node import Node


MAP1_BOUNDS = (-3.7, 3.7, -8.7, -1.3)
MAP1_OBSTACLES = ((-2.0, -2.0), (0.0, -5.0), (3.0, -7.0))
MAP1_OBSTACLE_CLEARANCE = 1.35
MIN_ROBOT_CLEARANCE = 1.4

STAGE_CONFIG = {
    1: (2.0, 4.0, True),
    2: (3.0, 6.5, False),
    3: (4.5, 9.5, False),
}


def _pose_from_xy_yaw(x, y, yaw, z=0.06):
    return Pose(
        position=Point(x=float(x), y=float(y), z=float(z)),
        orientation=Quaternion(
            x=0.0, y=0.0,
            z=math.sin(yaw / 2.0),
            w=math.cos(yaw / 2.0)))


def _is_valid_point(x, y, obstacles, min_obs_dist,
                    existing_points=(), min_other_dist=0.0):
    for ox, oy in obstacles:
        if math.hypot(x - ox, y - oy) < min_obs_dist:
            return False
    for px, py in existing_points:
        if math.hypot(x - px, y - py) < min_other_dist:
            return False
    return True


def sample_map1_layout(number_of_robots, curriculum_stage=3,
                       evaluate=False, eval_episode_idx=0, rng=None):
    if rng is None:
        if evaluate:
            rng = np.random.default_rng(10000 + int(eval_episode_idx))
        else:
            rng = np.random.default_rng()

    stage = 3 if evaluate else int(curriculum_stage)
    d_min, d_max, aim_at_goal = STAGE_CONFIG.get(stage, STAGE_CONFIG[3])
    if evaluate:
        d_min = 5.0

    x_min, x_max, y_min, y_max = MAP1_BOUNDS
    for _ in range(80):
        gx = float(rng.uniform(x_min, x_max))
        gy = float(rng.uniform(y_min, y_max))
        if not _is_valid_point(
                gx, gy, MAP1_OBSTACLES, MAP1_OBSTACLE_CLEARANCE):
            continue

        robot_points = []
        for _ in range(250):
            if len(robot_points) >= number_of_robots:
                break
            rx = float(rng.uniform(x_min, x_max))
            ry = float(rng.uniform(y_min, y_max))
            dist_to_goal = math.hypot(gx - rx, gy - ry)
            if not (d_min <= dist_to_goal <= d_max):
                continue
            if _is_valid_point(
                    rx, ry, MAP1_OBSTACLES, MAP1_OBSTACLE_CLEARANCE,
                    existing_points=robot_points,
                    min_other_dist=MIN_ROBOT_CLEARANCE):
                robot_points.append((rx, ry))

        if len(robot_points) == number_of_robots:
            robot_poses = []
            for rx, ry in robot_points:
                if aim_at_goal:
                    yaw = math.atan2(gy - ry, gx - rx) + float(
                        rng.uniform(-math.pi / 2.0, math.pi / 2.0))
                else:
                    yaw = float(rng.uniform(-math.pi, math.pi))
                robot_poses.append(_pose_from_xy_yaw(rx, ry, yaw, z=0.06))
            goal_pose = _pose_from_xy_yaw(gx, gy, 0.0, z=0.0)
            return robot_poses, goal_pose

    fallback_goal = (3.5, -1.5)
    fallback_robots = [
        (-3.5, -8.5), (-3.5, -5.0), (-1.5, -8.5),
        (1.0, -8.5), (1.5, -3.5), (-3.5, -1.5), (3.5, -4.0),
    ]
    robot_poses = [
        _pose_from_xy_yaw(
            rx, ry, math.atan2(fallback_goal[1] - ry, fallback_goal[0] - rx),
            z=0.06)
        for rx, ry in fallback_robots[:number_of_robots]
    ]
    goal_pose = _pose_from_xy_yaw(
        fallback_goal[0], fallback_goal[1], 0.0, z=0.0)
    return robot_poses, goal_pose


class RestartEnvironment():
    def __init__(self, number_of_robots=3, map_number=1):
        self.number_of_robots = number_of_robots
        self.map_number = map_number
        self.set_model_pose = SetModelPose()
        self.true = True

        map1_robot_pose1 = _pose_from_xy_yaw(-3.5, -8.0, math.pi / 4, z=0.06)
        map1_robot_pose2 = _pose_from_xy_yaw(-2.0, -7.0, math.pi / 4, z=0.06)
        map1_robot_pose3 = _pose_from_xy_yaw(-0.5, -8.0, math.pi / 4, z=0.06)
        map1_robot_pose4 = _pose_from_xy_yaw(1.0, -8.2, math.pi / 4, z=0.06)
        map1_robot_pose5 = _pose_from_xy_yaw(-3.5, -4.5, 0.0, z=0.06)
        map1_robot_pose6 = _pose_from_xy_yaw(1.5, -3.5, -math.pi / 4, z=0.06)
        map1_robot_pose7 = _pose_from_xy_yaw(3.5, -3.5, math.pi, z=0.06)

        map2_robot_pose1 = _pose_from_xy_yaw(9.2, -3.0, 3 * math.pi / 4, z=0.5)
        map2_robot_pose2 = _pose_from_xy_yaw(
            9.2, -1.07, -3 * math.pi / 4, z=0.5)
        map2_robot_pose3 = _pose_from_xy_yaw(-0.55, -1.2, -math.pi / 4, z=0.5)
        map2_robot_pose4 = _pose_from_xy_yaw(-0.8, -10.2, math.pi / 4, z=0.5)
        map2_robot_pose5 = _pose_from_xy_yaw(-0.93, -5.1, 0.0, z=0.5)
        map2_robot_pose6 = _pose_from_xy_yaw(1.93, -5.1, math.pi, z=0.5)
        map2_robot_pose7 = _pose_from_xy_yaw(
            1.53, -9.9, 3 * math.pi / 4, z=0.5)

        map1_safe_spots = [
            _pose_from_xy_yaw(-9.0 - 2.0 * i, -1.0 - 2.0 * i, 0.0, z=0.06)
            for i in range(max(7, number_of_robots))
        ]
        map2_safe_spots = [
            Pose(position=Point(x=-8.5, y=8.7 - float(i), z=0.06))
            for i in range(max(7, number_of_robots))
        ]

        map1_random_goal_poses = [
            Pose(position=Point(x=3.5, y=-1.5, z=0.0)),
            Pose(position=Point(x=3.5, y=-2.0, z=0.0)),
            Pose(position=Point(x=3.2, y=-1.8, z=0.0)),
            Pose(position=Point(x=3.5, y=-2.5, z=0.0)),
        ]
        map2_random_goal_poses = [
            Pose(position=Point(x=7.2, y=-1.53, z=0.0)),
            Pose(position=Point(x=-4.69, y=-1.93, z=0.0)),
            Pose(position=Point(x=1.31, y=-2.4, z=0.0)),
            Pose(position=Point(x=0.55, y=-5.98, z=0.0)),
            Pose(position=Point(x=0.57, y=-8.35, z=0.0)),
        ]

        map1_random_robot_poses = [
            map1_robot_pose1, map1_robot_pose2, map1_robot_pose3,
            map1_robot_pose4, map1_robot_pose5, map1_robot_pose6,
            map1_robot_pose7,
        ]
        map2_random_robot_poses = [
            map2_robot_pose1, map2_robot_pose2, map2_robot_pose3,
            map2_robot_pose4, map2_robot_pose5, map2_robot_pose6,
            map2_robot_pose7,
        ]

        if str(map_number) == '1':
            poses = map1_random_robot_poses
            self.map_safe_spots = map1_safe_spots
            self.selected_goal_poses = map1_random_goal_poses
        else:
            poses = map2_random_robot_poses
            self.map_safe_spots = map2_safe_spots
            self.selected_goal_poses = map2_random_goal_poses

        indices = np.random.choice(len(poses), number_of_robots, False)
        self.selected_robot_poses = [poses[i] for i in indices]
        self.goal_pose_index = int(
            np.random.choice(len(self.selected_goal_poses)))
        self.current_goal_pose = self.selected_goal_poses[self.goal_pose_index]

    def sample_episode_layout(self, curriculum_stage=3, evaluate=False,
                              eval_episode_idx=0):
        if str(self.map_number) == '1':
            robot_poses, goal_pose = sample_map1_layout(
                self.number_of_robots,
                curriculum_stage=curriculum_stage,
                evaluate=evaluate,
                eval_episode_idx=eval_episode_idx)
            self.selected_robot_poses = robot_poses
            self.current_goal_pose = goal_pose
        goal_xy = (
            self.current_goal_pose.position.x,
            self.current_goal_pose.position.y)
        return self.selected_robot_poses, goal_xy

    def move_goal_to_current(self):
        self.set_model_pose.send_request('goal_box', self.current_goal_pose)
        return (
            self.current_goal_pose.position.x,
            self.current_goal_pose.position.y)

    def move_goal(self):
        current_index = self.goal_pose_index
        while current_index == self.goal_pose_index:
            current_index = int(
                np.random.choice(len(self.selected_goal_poses)))
        self.goal_pose_index = current_index
        self.current_goal_pose = self.selected_goal_poses[self.goal_pose_index]
        self.set_model_pose.get_logger().info('%%%%%%%%% Moving Goal %%%%%%%%%')
        return self.move_goal_to_current()

    def spawn_goal(self):
        spawn_goal = Spawn_Entity()
        spawn_request = SpawnEntity.Request()
        goal_sdf_path = os.path.join(
            get_package_share_directory('start_rl_environment'),
            'models', 'goal_box', 'model.sdf')
        spawn_request.name = 'goal_box'
        with open(goal_sdf_path, 'r', encoding='utf-8') as sdf_file:
            spawn_request.xml = sdf_file.read()
        spawn_request.robot_namespace = 'goal_box'
        spawn_request.initial_pose = self.current_goal_pose

        try:
            spawn_goal.send_request(spawn_request)
        except RuntimeError as error:
            if 'already exists' not in str(error):
                raise
            self.set_model_pose.send_request('goal_box', self.current_goal_pose)
        return (
            self.current_goal_pose.position.x,
            self.current_goal_pose.position.y)

    def delete_goal(self):
        delete_goal = Delete_Entity()
        delete_request = DeleteEntity.Request()
        delete_request.name = 'cylinder_g'
        delete_goal.send_request(delete_request)

    def reset_robots(self):
        set_bots = self.set_model_pose
        for i in range(self.number_of_robots):
            name = 'my_bot' + str(i)
            set_bots.send_request(name, self.map_safe_spots[i])
        for i in range(self.number_of_robots):
            name = 'my_bot' + str(i)
            set_bots.send_request(name, self.selected_robot_poses[i])


class SetModelPose(Node):
    def __init__(self):
        super().__init__('set_model_pose')
        self.cli = self.create_client(
            srv_type=SetEntityState, srv_name='/set_entity_state')
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /set_entity_state service...')

    def send_request(self, model_name, poseee):
        req = SetEntityState.Request()
        req.state.name = model_name
        req.state.pose = poseee
        req.state.twist = Twist()
        req.state.reference_frame = 'world'
        self.future = self.cli.call_async(req)

        rclpy.spin_until_future_complete(self, self.future)
        result = self.future.result()
        if result is None or not result.success:
            raise RuntimeError(f'Failed to set pose for {model_name}')


class Spawn_Entity(Node):
    def __init__(self):
        super().__init__('Spawn_Entity', namespace='ss')
        self.cli = self.create_client(
            srv_type=SpawnEntity, srv_name='/spawn_entity')
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('service not available, waiting again...')

    def send_request(self, req):
        self.future = self.cli.call_async(req)
        self.get_logger().info('%%%%%%%%%% Spawning Goal %%%%%%%%%%')
        rclpy.spin_until_future_complete(self, self.future)
        result = self.future.result()
        if result is None or not result.success:
            raise RuntimeError(f'Failed to spawn goal: {result}')
        self.destroy_node()


class Delete_Entity(Node):
    def __init__(self):
        super().__init__('Delete_Entity')
        self.cli = self.create_client(
            srv_type=DeleteEntity, srv_name='/delete_entity')
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('service not available, waiting again...')

    def send_request(self, req):
        self.future = self.cli.call_async(req)
        self.get_logger().info('deleting')
        rclpy.spin_until_future_complete(self, self.future)
        self.destroy_node()
