from collections import deque
import csv
import math
import os
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from squaternion import Quaternion  # type: ignore

from start_reinforcement_learning.env_logic.restart_environment import (
    RestartEnvironment,
)


class Env():
    def __init__(self, number_of_robots=3, map_number=1, max_steps=400,
                 data_dir='data', image_dir='image', gazebo_control=None,
                 step_sim_duration=0.10, physics_step_size=0.002,
                 curriculum=True, evaluate=False, image_save_interval=50):
        self.number_of_robots = number_of_robots
        self.map_number = map_number
        self.gazebo_control = gazebo_control
        self.step_sim_duration = float(step_sim_duration)
        self.physics_step_size = float(physics_step_size)
        self.step_physics_ticks = max(
            1, int(round(self.step_sim_duration / self.physics_step_size)))
        self.curriculum = bool(curriculum)
        self.evaluate = bool(evaluate)
        self.image_save_interval = max(1, int(image_save_interval))
        self.curriculum_stage = 1 if (self.curriculum and not self.evaluate) else 3
        self.recent_successes = deque(maxlen=40)
        self.last_step_sim_dt = 0.0

        self.restart_environment = RestartEnvironment(
            self.number_of_robots, self.map_number)

        self.sensor_executor = SingleThreadedExecutor()
        self.cmd_vel_publisher_list = [None] * self.number_of_robots
        self.odometry_subscriber_list = [None] * self.number_of_robots
        self.scan_subscriber_list = [None] * self.number_of_robots
        for i in range(self.number_of_robots):
            self.cmd_vel_publisher_list[i] = PublishCMD_VEL(i)
            odom_sub = ReadOdom(i)
            scan_sub = ReadScan(i)
            self.odometry_subscriber_list[i] = odom_sub
            self.scan_subscriber_list[i] = scan_sub
            self.sensor_executor.add_node(odom_sub)
            self.sensor_executor.add_node(scan_sub)

        self.logger = Logger()

        self.single_robot_ray_space = 36
        self.individual_robot_action_space = 2
        self.additional_observation_space_per_robot = 2
        self.single_robot_observation_space = (
            self.single_robot_ray_space
            + self.individual_robot_action_space
            + self.additional_observation_space_per_robot)
        self.total_robot_observation_space = [
            self.single_robot_observation_space
            for _ in range(self.number_of_robots)
        ]

        self.initGoal = True
        self.current_goal_location = []
        self.current_scan_data = 0

        self.step_counter = 0
        self.reached_goal_counter = 0
        self.total_goal_counter = 0
        self.MAX_STEPS = max_steps

        self.current_angular_velocity = np.zeros(self.number_of_robots)
        self.current_linear_velocity = np.zeros(self.number_of_robots)
        self.current_pose_x = np.zeros(self.number_of_robots)
        self.current_pose_y = np.zeros(self.number_of_robots)
        self.current_orientation_x = np.zeros(self.number_of_robots)
        self.current_orientation_y = np.zeros(self.number_of_robots)
        self.current_orientation_z = np.zeros(self.number_of_robots)
        self.current_orientation_w = np.zeros(self.number_of_robots)
        self.current_observations = np.zeros(self.number_of_robots)
        self.distance = np.zeros(self.number_of_robots)

        self.max_linear_vel = 0.60
        self.min_linear_vel = 0.0
        self.max_angular_vel = 1.0
        self.min_angular_vel = -1.0

        self.trajectories = {i: [] for i in range(self.number_of_robots)}

        self.folder_data_path = data_dir
        os.makedirs(self.folder_data_path, exist_ok=True)
        self.csv_path = os.path.join(
            self.folder_data_path, 'simulation_records.csv')
        self.excel_path = os.path.join(
            self.folder_data_path, 'simulation_records.xlsx')

        self.episode = 0
        self._episode_recorded = True
        self.rewards = 0.0
        self.coverage = 0.0
        self.collisions = 0
        self.steps = 0
        self.goals = 0
        self.coverageRewards = 0.0
        self.velocityRewards = 0.0
        self.coveragePenaltys = 0.0
        self.distanceRewards = 0.0

        self.goalReward = 25.0
        self.collisionReward = -25.0
        self.teamGoalBonus = 5.0
        self.coverageReward = 0.0
        self.velocityReward = 0.0
        self.coveragePenalty = 0.0
        self.distanceReward = 4.0
        self.obstaclePenaltyWeight = 0.5
        self.obstacleSafeRange = 0.85
        self.collisionRange = 0.35
        self.timePenalty = 0.02
        self.angularPenaltyWeight = 0.01

        self.mapfactor = 100
        self.map_x = 10 * self.mapfactor
        self.map_y = 10 * self.mapfactor
        self.covermap = np.zeros((self.map_y, self.map_x), dtype=np.uint8)
        self._cover_radius = int(0.4 * self.mapfactor)
        grid = np.arange(-self._cover_radius, self._cover_radius + 1)
        gx, gy = np.meshgrid(grid, grid)
        self._cover_disk_mask = (gx ** 2 + gy ** 2) <= (self._cover_radius ** 2)

        self.coveragerad = 1.0
        self.coverage_1 = 0.0
        self.coverage_2 = 0.0

        self.folder_image_path = image_dir
        os.makedirs(self.folder_image_path, exist_ok=True)

    def x_tran(self, x):
        return int((x + 5) * self.mapfactor)

    def y_tran(self, y):
        return int((y) * -1 * self.mapfactor)

    def observation_space(self):
        return self.total_robot_observation_space

    def action_space(self):
        return self.individual_robot_action_space

    def map_action_to_velocities(self, linear_action, angular_action):
        a0 = float(np.clip(linear_action, -1.0, 1.0))
        a1 = float(np.clip(angular_action, -1.0, 1.0))
        linear_vel = (
            self.min_linear_vel
            + 0.5 * (a0 + 1.0) * (self.max_linear_vel - self.min_linear_vel))
        angular_vel = a1 * self.max_angular_vel
        return float(linear_vel), float(angular_vel)

    def normalize_observations(self, scans):
        idx = self.single_robot_ray_space
        lin_scale = max(self.max_linear_vel, 1e-6)
        ang_scale = max(self.max_angular_vel, 1e-6)
        for i in range(self.number_of_robots):
            obs = scans[i]
            obs[:idx] = np.clip(obs[:idx] / 3.5, 0.0, 1.0)
            obs[idx] = float(np.clip(obs[idx] / lin_scale, 0.0, 1.0))
            obs[idx + 1] = float(np.clip(obs[idx + 1] / ang_scale, -1.0, 1.0))
            obs[idx + 2] = float(np.clip(obs[idx + 2] / 14.0, 0.0, 1.0))
            obs[idx + 3] = float(np.clip(obs[idx + 3] / math.pi, -1.0, 1.0))
        return scans

    def getGoalDistace(self):
        closest_distance_to_goal = math.inf
        for i in range(self.number_of_robots):
            ith_robots_distance = round(math.hypot(
                self.current_goal_location[0] - self.current_pose_x[i],
                self.current_goal_location[1] - self.current_pose_y[i]), 2)
            if ith_robots_distance < closest_distance_to_goal:
                closest_distance_to_goal = ith_robots_distance
        return closest_distance_to_goal

    def resize_lidar(self, scan):
        ray_scan = np.asarray(scan.ranges, dtype=np.float32)
        expected_size = self.single_robot_ray_space * 10
        if ray_scan.size != expected_size:
            raise ValueError(
                f'Expected {expected_size} lidar rays, got {ray_scan.size}')
        range_max = float(scan.range_max)
        if not np.isfinite(range_max) or range_max <= 0:
            range_max = 3.5
        ray_scan = np.nan_to_num(
            ray_scan, nan=0.0, posinf=range_max, neginf=0.0)
        ray_scan = np.clip(ray_scan, 0.0, range_max)
        observation = np.zeros(
            self.single_robot_observation_space, dtype=np.float32)
        observation[:self.single_robot_ray_space] = ray_scan.reshape(
            self.single_robot_ray_space, 10).min(axis=1)
        return observation

    def _publish_current_cmd_vel(self):
        for i in range(self.number_of_robots):
            desired_vel_cmd = Twist()
            desired_vel_cmd.linear.x = float(self.current_linear_velocity[i])
            desired_vel_cmd.angular.z = float(self.current_angular_velocity[i])
            publisher = self.cmd_vel_publisher_list[i]
            publisher.cmd_vel = desired_vel_cmd
            publisher.pub_vel()

    def reset_cmd_vel(self, sleep_time=0.01):
        self.current_linear_velocity.fill(0.0)
        self.current_angular_velocity.fill(0.0)
        self._publish_current_cmd_vel()
        if sleep_time > 0:
            time.sleep(sleep_time)

    def hasCollided(self, scan_range, robot_number):
        min_range = getattr(self, 'collisionRange', 0.35)
        if min_range > np.min(scan_range[:self.single_robot_ray_space]) > 0.0:
            self.collisions += 1
            return True
        return False

    def hasReachedGoal(self, scan_range, robot_number):
        dis_to_goal = round(math.hypot(
            self.current_goal_location[0] - self.current_pose_x[robot_number],
            self.current_goal_location[1] - self.current_pose_y[robot_number]),
            2)
        if dis_to_goal < self.coveragerad:
            self.goals += 1
            return True
        return False

    def getRewards(self, scan_range):
        robotRewards = []
        ray_space = self.single_robot_ray_space
        obs_weight = getattr(self, 'obstaclePenaltyWeight', 0.5)
        obs_safe = getattr(self, 'obstacleSafeRange', 0.85)
        coll_range = getattr(self, 'collisionRange', 0.35)
        time_pen = getattr(self, 'timePenalty', 0.02)
        ang_pen_weight = getattr(self, 'angularPenaltyWeight', 0.01)

        for i in range(self.number_of_robots):
            min_laser = float(np.min(scan_range[i][:ray_space]))
            new_distance = self.calculate_goal_distance(i)
            progress_reward = self.distanceReward * (
                self.distance[i] - new_distance)
            self.distanceRewards += progress_reward

            obstacle_penalty = 0.0
            if min_laser < obs_safe:
                denom = max(obs_safe - coll_range, 1e-3)
                ratio = min(1.0, max(0.0, (obs_safe - min_laser) / denom))
                obstacle_penalty = -obs_weight * (ratio ** 2)

            step_cost = -time_pen - ang_pen_weight * abs(
                float(self.current_angular_velocity[i]))
            current_reward = round(
                progress_reward + obstacle_penalty + step_cost, 5)
            current_reward = float(np.clip(current_reward, -2.0, 2.0))
            robotRewards.append(current_reward)
            self.distance[i] = new_distance
        return robotRewards

    def handleReturnValues(self, robotScans, robotRewards, robotDones,
                           truncated, info):
        robot_observations = {}
        robot_rewards = {}
        robot_dones = {}
        robot_truncated = {}
        for i, val in enumerate(robotScans):
            robot_observations['robot' + str(i)] = val
        for i, val in enumerate(robotRewards):
            robot_rewards['robot' + str(i)] = val
        for i, val in enumerate(robotDones):
            robot_dones['robot' + str(i)] = val
        for i, val in enumerate(truncated):
            robot_truncated['robot' + str(i)] = val
        return (
            robot_observations, robot_rewards, robot_dones,
            robot_truncated, info)

    @staticmethod
    def message_stamp(message):
        if message is None:
            return None
        return message.header.stamp.sec, message.header.stamp.nanosec

    @staticmethod
    def stamp_to_sec(stamp):
        if stamp is None:
            return None
        return float(stamp[0]) + float(stamp[1]) * 1e-9

    def wait_for_message(self, subscriber, attribute, previous_stamp=None):
        deadline = time.monotonic() + 10.0
        while True:
            message = getattr(subscriber, attribute)
            stamp = self.message_stamp(message)
            if message is not None and (
                    previous_stamp is None or stamp > previous_stamp):
                return message
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f'Timed out waiting for fresh {attribute} message')
            rclpy.spin_once(subscriber, timeout_sec=0.05)

    def drain_subscriber(self, subscriber, attribute):
        while True:
            previous_stamp = self.message_stamp(getattr(subscriber, attribute))
            rclpy.spin_once(subscriber, timeout_sec=0)
            current_stamp = self.message_stamp(getattr(subscriber, attribute))
            if current_stamp == previous_stamp:
                return

    def drain_sensors(self):
        unchanged = 0
        for _ in range(64):
            prev = (
                [self.message_stamp(s.odom) for s in self.odometry_subscriber_list],
                [self.message_stamp(s.scan) for s in self.scan_subscriber_list],
            )
            self.sensor_executor.spin_once(timeout_sec=0.0)
            curr = (
                [self.message_stamp(s.odom) for s in self.odometry_subscriber_list],
                [self.message_stamp(s.scan) for s in self.scan_subscriber_list],
            )
            if curr == prev:
                unchanged += 1
                if unchanged >= 2:
                    return
            else:
                unchanged = 0

    def _wait_for_step_sensors(self, prev_odom_times, prev_scan_times):
        wait_start = time.monotonic()
        deadline = wait_start + 10.0
        last_nudge = wait_start
        odom_offset = max(0.01, self.step_sim_duration - 0.025)
        scan_offset = max(0.01, self.step_sim_duration - 0.045)
        while True:
            odom_times = [
                self.stamp_to_sec(self.message_stamp(s.odom))
                for s in self.odometry_subscriber_list
            ]
            scan_times = [
                self.stamp_to_sec(self.message_stamp(s.scan))
                for s in self.scan_subscriber_list
            ]
            odom_ok = all(
                odom_t is not None and (
                    prev_o is None or odom_t >= prev_o + odom_offset
                )
                for odom_t, prev_o in zip(odom_times, prev_odom_times)
            )
            if odom_ok:
                min_odom_t = min(odom_times)
                scan_ok = all(
                    scan_t is not None
                    and (prev_s is None or scan_t >= prev_s + scan_offset)
                    and scan_t >= min_odom_t - 0.050
                    for scan_t, prev_s in zip(scan_times, prev_scan_times)
                )
            else:
                scan_ok = False
            if odom_ok and scan_ok:
                return
            now = time.monotonic()
            if odom_ok and now - last_nudge >= 0.015:
                self.gazebo_control.step_world(1)
                last_nudge = now
            elif not odom_ok and now - last_nudge >= 0.5:
                self.gazebo_control.step_world(10)
                last_nudge = now
            if now >= deadline:
                raise TimeoutError(
                    'Timed out waiting for deterministic step sensors '
                    f'(prev_odom={prev_odom_times}, odom={odom_times}, '
                    f'prev_scan={prev_scan_times}, scan={scan_times})')
            self.sensor_executor.spin_once(timeout_sec=0.002)

    def _wait_for_post_reset_sensors(self, target_poses, pre_odom_stamps):
        if self.gazebo_control is not None:
            self.gazebo_control.step_world(30)
        last_step_at = time.monotonic()
        deadline = last_step_at + 10.0
        landed_stamps = [None] * self.number_of_robots
        ready = [False] * self.number_of_robots
        while True:
            for i in range(self.number_of_robots):
                if ready[i]:
                    continue
                odom_msg = self.odometry_subscriber_list[i].odom
                scan_msg = self.scan_subscriber_list[i].scan
                if odom_msg is None or scan_msg is None:
                    continue
                odom_stamp = self.message_stamp(odom_msg)
                if landed_stamps[i] is None:
                    if (pre_odom_stamps[i] is not None
                            and odom_stamp <= pre_odom_stamps[i]):
                        continue
                    dx = odom_msg.pose.pose.position.x - target_poses[i].position.x
                    dy = odom_msg.pose.pose.position.y - target_poses[i].position.y
                    if math.hypot(dx, dy) < 0.25:
                        landed_stamps[i] = odom_stamp
                if landed_stamps[i] is not None:
                    scan_stamp = self.message_stamp(scan_msg)
                    if scan_stamp >= landed_stamps[i]:
                        min_ray = float(np.min(
                            self.resize_lidar(scan_msg)[:self.single_robot_ray_space]))
                        if min_ray >= self.collisionRange:
                            ready[i] = True
            if all(ready):
                return
            now = time.monotonic()
            if (self.gazebo_control is not None
                    and now - last_step_at >= 0.15):
                self.gazebo_control.step_world(10)
                last_step_at = now
            if now >= deadline:
                actual = [
                    (
                        round(s.odom.pose.pose.position.x, 2),
                        round(s.odom.pose.pose.position.y, 2),
                    ) if s.odom is not None else None
                    for s in self.odometry_subscriber_list
                ]
                target = [
                    (round(p.position.x, 2), round(p.position.y, 2))
                    for p in target_poses
                ]
                self.logger.log(
                    f'Reset wait timeout; actual={actual}, target={target}')
                return
            self.sensor_executor.spin_once(timeout_sec=0.005)

    def _apply_odom_message(self, i, odom_data):
        self.current_pose_x[i] = odom_data.pose.pose.position.x
        self.current_pose_y[i] = odom_data.pose.pose.position.y
        self.current_orientation_x[i] = odom_data.pose.pose.orientation.x
        self.current_orientation_y[i] = odom_data.pose.pose.orientation.y
        self.current_orientation_z[i] = odom_data.pose.pose.orientation.z
        self.current_orientation_w[i] = odom_data.pose.pose.orientation.w

    def _read_cached_odom(self):
        for i, subscriber in enumerate(self.odometry_subscriber_list):
            if subscriber.odom is not None:
                self._apply_odom_message(i, subscriber.odom)

    def _read_cached_scans(self):
        return [
            self.resize_lidar(subscriber.scan)
            for subscriber in self.scan_subscriber_list
        ]

    def updateRobotPosition(self, previous_stamps=None):
        for i in range(self.number_of_robots):
            odom_subscriber = self.odometry_subscriber_list[i]
            previous_stamp = (
                None if previous_stamps is None else previous_stamps[i])
            odom_data = self.wait_for_message(
                odom_subscriber, 'odom', previous_stamp)
            self._apply_odom_message(i, odom_data)

    def read_robot_scans(self, previous_stamps=None):
        robot_scans = []
        for i in range(self.number_of_robots):
            scan_subscriber = self.scan_subscriber_list[i]
            previous_stamp = (
                None if previous_stamps is None else previous_stamps[i])
            data = self.wait_for_message(
                scan_subscriber, 'scan', previous_stamp)
            robot_scans.append(self.resize_lidar(data))
        return robot_scans

    def calculate_goal_distance(self, robot_index):
        return round(math.hypot(
            self.current_goal_location[0] - self.current_pose_x[robot_index],
            self.current_goal_location[1] - self.current_pose_y[robot_index]),
            5)

    def calculate_goal_direction(self, robot_index):
        quaternion = Quaternion(
            self.current_orientation_w[robot_index],
            self.current_orientation_x[robot_index],
            self.current_orientation_y[robot_index],
            self.current_orientation_z[robot_index],
        )
        euler = quaternion.to_euler(degrees=False)
        angle = round(euler[2], 4)
        skew_x = self.current_goal_location[0] - self.current_pose_x[robot_index]
        skew_y = self.current_goal_location[1] - self.current_pose_y[robot_index]
        target_angle = math.atan2(skew_y, skew_x)
        return (target_angle - angle + np.pi) % (2 * np.pi) - np.pi

    def addVelocitiesToObs(self, scans):
        for i in range(self.number_of_robots):
            index = self.single_robot_ray_space
            scans[i][index] = round(self.current_linear_velocity[i], 4)
            scans[i][index + 1] = round(self.current_angular_velocity[i], 4)
            scans[i][index + 2] = round(self.calculate_goal_distance(i), 4)
            scans[i][index + 3] = round(self.calculate_goal_direction(i), 4)
        return scans

    def end_of_episode_functions(self, robot_scans):
        self.addVelocitiesToObs(robot_scans)
        self.normalize_observations(robot_scans)
        self.reset_cmd_vel(sleep_time=0.0)

    def append_to_csv(self, record):
        file_exists = (
            os.path.exists(self.csv_path)
            and os.path.getsize(self.csv_path) > 0)
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(record.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)

    def export_excel(self):
        if not os.path.exists(self.csv_path):
            return
        df = pd.read_csv(self.csv_path)
        with pd.ExcelWriter(
                self.excel_path, mode='w', engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Simulation Data')

    def _stamp_covermap_circle(self, x_world, y_world):
        cx = self.x_tran(x_world)
        cy = self.y_tran(y_world)
        r = self._cover_radius
        x0, x1 = max(0, cx - r), min(self.map_x, cx + r + 1)
        y0, y1 = max(0, cy - r), min(self.map_y, cy + r + 1)
        if x0 >= x1 or y0 >= y1:
            return
        mx0, mx1 = x0 - (cx - r), x1 - (cx - r)
        my0, my1 = y0 - (cy - r), y1 - (cy - r)
        self.covermap[y0:y1, x0:x1][
            self._cover_disk_mask[my0:my1, mx0:mx1]] = 1

    def _save_trajectory_image(self):
        pixels = np.empty((self.map_y, self.map_x, 3), dtype=np.uint8)
        pixels[:] = (246, 251, 239)
        pixels[self.covermap == 1] = (122, 203, 196)
        img = Image.fromarray(pixels)
        draw = ImageDraw.Draw(img)

        cylinker_x = [-2, 0, 3]
        cylinker_y = [-2, -5, -7]
        for cx_val, cy_val in zip(cylinker_x, cylinker_y):
            px = self.x_tran(cx_val)
            py = self.y_tran(cy_val)
            r = 0.5 * self.mapfactor
            draw.ellipse(
                (px - r, py - r, px + r, py + r),
                outline='black', width=2000)

        if self.current_goal_location:
            gx = self.x_tran(self.current_goal_location[0])
            gy = self.y_tran(self.current_goal_location[1])
            r = self.coveragerad * self.mapfactor
            draw.ellipse(
                (gx - r, gy - r, gx + r, gy + r),
                outline='orange', width=2000)

        colors = ['red', 'green', 'blue', 'purple', 'brown', 'cyan', 'magenta']
        for i in range(self.number_of_robots):
            trajectory = self.trajectories[i]
            color = colors[i % len(colors)]
            for j in range(len(trajectory) - 1):
                x1, y1 = trajectory[j]
                x2, y2 = trajectory[j + 1]
                draw.line(
                    (self.x_tran(x1), self.y_tran(y1),
                     self.x_tran(x2), self.y_tran(y2)),
                    fill=color, width=2)
            if trajectory:
                xs, ys = trajectory[0]
                px, py = self.x_tran(xs), self.y_tran(ys)
                draw.ellipse(
                    (px - 15, py - 15, px + 15, py + 15),
                    outline=color, width=100)

        save_path = os.path.join(
            self.folder_image_path, f'image{self.episode}.png')
        img.save(save_path)

    def _update_curriculum(self):
        if not self.curriculum or self.evaluate:
            return
        self.recent_successes.append(1 if self.goals > 0 else 0)
        if (self.curriculum_stage == 1
                and len(self.recent_successes) >= 30
                and float(np.mean(self.recent_successes)) >= 0.45):
            self.curriculum_stage = 2
            self.recent_successes.clear()
            self.logger.log(
                f'Curriculum promoted to stage 2 after episode {self.episode}')
        elif (self.curriculum_stage == 2
                and len(self.recent_successes) >= 30
                and float(np.mean(self.recent_successes)) >= 0.45):
            self.curriculum_stage = 3
            self.recent_successes.clear()
            self.logger.log(
                f'Curriculum promoted to stage 3 after episode {self.episode}')

    def record_episode(self):
        if self.episode < 1 or self._episode_recorded:
            return
        self._episode_recorded = True
        self.steps = self.step_counter
        new_record = {
            'Episode': self.episode,
            'Stage': self.curriculum_stage,
            'Rewards': round(self.rewards, 4),
            'Collisions': self.collisions,
            'Steps': self.steps,
            'Goals Reached': self.goals,
            'velocityRewards': round(self.velocityRewards, 4),
            'distanceRewards': round(self.distanceRewards, 4),
        }
        self.append_to_csv(new_record)
        if (self.evaluate or self.episode == 1
                or self.episode % self.image_save_interval == 0):
            self._save_trajectory_image()
        self._update_curriculum()

    def step(self, action):
        if self.gazebo_control is not None:
            self.drain_sensors()
            prev_odom_times = [
                self.stamp_to_sec(self.message_stamp(s.odom))
                for s in self.odometry_subscriber_list
            ]
            prev_scan_times = [
                self.stamp_to_sec(self.message_stamp(s.scan))
                for s in self.scan_subscriber_list
            ]
            valid_times = [t for t in prev_odom_times if t is not None]
            start_sim_time = max(valid_times) if valid_times else 0.0
        else:
            for subscriber in self.odometry_subscriber_list:
                self.drain_subscriber(subscriber, 'odom')
            for subscriber in self.scan_subscriber_list:
                self.drain_subscriber(subscriber, 'scan')
            odom_stamps = [
                self.message_stamp(s.odom)
                for s in self.odometry_subscriber_list
            ]
            scan_stamps = [
                self.message_stamp(s.scan)
                for s in self.scan_subscriber_list
            ]

        for i in range(self.number_of_robots):
            name = 'robot' + str(i)
            lin_vel, ang_vel = self.map_action_to_velocities(
                action[name][0], action[name][1])
            self.current_linear_velocity[i] = lin_vel
            self.current_angular_velocity[i] = ang_vel
        self._publish_current_cmd_vel()

        if self.gazebo_control is not None:
            time.sleep(0.001)
            self.gazebo_control.step_world(self.step_physics_ticks)
            self._wait_for_step_sensors(prev_odom_times, prev_scan_times)
            self.drain_sensors()
            self._read_cached_odom()
            robot_scans = self._read_cached_scans()
            new_times = [
                self.stamp_to_sec(self.message_stamp(s.odom))
                for s in self.odometry_subscriber_list
                if s.odom is not None
            ]
            if new_times and valid_times:
                self.last_step_sim_dt = max(
                    0.0, max(new_times) - start_sim_time)
        else:
            self.updateRobotPosition(odom_stamps)
            robot_scans = self.read_robot_scans(scan_stamps)

        self.step_counter += 1
        for i in range(self.number_of_robots):
            x = self.current_pose_x[i]
            y = self.current_pose_y[i]
            self._stamp_covermap_circle(x, y)
            if -5 <= x <= 5 and -10 <= y <= 0:
                self.trajectories[i].append((x, y))

        rewards = self.getRewards(robot_scans)
        dones = [False] * self.number_of_robots
        truncated = [False] * self.number_of_robots
        collided = np.full(self.number_of_robots, False)
        reached_goal = np.full(self.number_of_robots, False)
        for i in range(self.number_of_robots):
            collided[i] = self.hasCollided(robot_scans[i], i)
            if not collided[i]:
                reached_goal[i] = self.hasReachedGoal(robot_scans[i], i)

        for idx in np.nonzero(reached_goal)[0]:
            rewards[idx] += self.goalReward
            dones[idx] = True
        if any(reached_goal):
            for idx in range(self.number_of_robots):
                if not reached_goal[idx] and not collided[idx]:
                    rewards[idx] += self.teamGoalBonus
            self.reached_goal_counter += 1
            self.total_goal_counter += 1
        for idx in np.nonzero(collided)[0]:
            rewards[idx] += self.collisionReward
            dones[idx] = True

        if self.step_counter >= self.MAX_STEPS:
            truncated = [True] * self.number_of_robots

        self.rewards += float(np.sum(rewards)) / self.number_of_robots
        info = {
            'goals': reached_goal.tolist(),
            'collisions': collided.tolist(),
        }
        if any(dones) or any(truncated):
            self.end_of_episode_functions(robot_scans)
        else:
            self.addVelocitiesToObs(robot_scans)
            self.normalize_observations(robot_scans)
        return self.handleReturnValues(
            robot_scans, rewards, dones, truncated, info)

    def reset(self):
        self.record_episode()
        self.episode += 1
        self._episode_recorded = False

        self.rewards = 0.0
        self.coverage = 0.0
        self.collisions = 0
        self.steps = 0
        self.goals = 0
        self.coverageRewards = 0.0
        self.velocityRewards = 0.0
        self.coveragePenaltys = 0.0
        self.distanceRewards = 0.0
        self.coverage_1 = 0.0
        self.coverage_2 = 0.0
        self.covermap.fill(0)
        self.step_counter = 0
        self.trajectories = {i: [] for i in range(self.number_of_robots)}

        if self.gazebo_control is not None and not self.initGoal:
            self.gazebo_control.pause_gazebo()

        if str(self.map_number) == '1':
            target_poses, _ = self.restart_environment.sample_episode_layout(
                curriculum_stage=self.curriculum_stage,
                evaluate=self.evaluate,
                eval_episode_idx=max(0, self.episode - 1))
        else:
            target_poses = self.restart_environment.selected_robot_poses

        if self.initGoal:
            self.current_goal_location = self.restart_environment.spawn_goal()
            self.initGoal = False
            if self.gazebo_control is not None:
                self.gazebo_control.pause_gazebo()
        elif str(self.map_number) == '1':
            self.current_goal_location = (
                self.restart_environment.move_goal_to_current())
        elif self.reached_goal_counter > 50:
            self.logger.log(
                f'Found Goal: {self.total_goal_counter} times')
            self.current_goal_location = self.restart_environment.move_goal()
            self.reached_goal_counter = 0

        self.drain_sensors()
        pre_odom_stamps = [
            self.message_stamp(s.odom) for s in self.odometry_subscriber_list
        ]
        self.restart_environment.reset_robots()
        self.reset_cmd_vel(sleep_time=0.0)
        time.sleep(0.001)
        self._wait_for_post_reset_sensors(target_poses, pre_odom_stamps)

        self.drain_sensors()
        self._read_cached_odom()
        resized_scans = self._read_cached_scans()

        self.goal_distance = self.getGoalDistace()
        obs = self.addVelocitiesToObs(resized_scans)
        self.normalize_observations(obs)

        robot_observations = {
            f'robot{i}': val for i, val in enumerate(obs)
        }
        self.distance = np.array([
            self.calculate_goal_distance(i)
            for i in range(self.number_of_robots)
        ])
        return robot_observations


class PublishCMD_VEL(Node):
    def __init__(self, robot_number):
        super().__init__('PublishCMD_VEL' + str(robot_number))
        topic_name = '/my_bot' + str(robot_number) + '/cmd_vel'
        self.cmd_vel_publisher = self.create_publisher(
            Twist, topic_name, 10)
        self.cmd_vel = Twist()

    def pub_vel(self):
        self.cmd_vel_publisher.publish(self.cmd_vel)


class ReadOdom(Node):
    def __init__(self, robot_number):
        super().__init__('ReadOdom' + str(robot_number))
        topic_name = '/my_bot' + str(robot_number) + '/odom'
        self.subscriber = self.create_subscription(
            Odometry, topic_name, self.odom_callback, 10)
        self.odom = None

    def odom_callback(self, data):
        self.odom = data


class ReadScan(Node):
    def __init__(self, robot_number):
        super().__init__('ReadScan' + str(robot_number))
        topic_name = '/my_bot' + str(robot_number) + '/scan'
        self.subscriber = self.create_subscription(
            LaserScan, topic_name, self.scan_callback,
            qos_profile=qos_profile_sensor_data)
        self.scan = None

    def scan_callback(self, data):
        self.scan = data


class Logger(Node):
    def __init__(self):
        super().__init__('logger')

    def log(self, string):
        self.get_logger().info(string)
