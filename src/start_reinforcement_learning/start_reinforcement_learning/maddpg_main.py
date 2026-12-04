import json
import os
import time

import numpy as np
import rclpy
import torch
from rclpy.node import Node
from std_srvs.srv import Empty
from torch.utils.tensorboard import SummaryWriter

from start_reinforcement_learning.env_logic.logic import Env
from start_reinforcement_learning.maddpg_algorithm.buffer import (
    MultiAgentReplayBuffer,
)
from start_reinforcement_learning.maddpg_algorithm.maddpg import MADDPG


def obs_list_to_state_vector(observation):
    return np.concatenate(observation)


class MADDPGNode(Node):
    def __init__(self, gazebo_control):
        super().__init__('maddpg_node')

        self.gazebo_control = gazebo_control
        map_number = self.declare_parameter('map_number', 1).value
        robot_number = self.declare_parameter('robot_number', 3).value
        self.evaluate = self.declare_parameter('evaluate', False).value
        num_episodes = self.declare_parameter('num_episodes', 3000).value
        max_steps = self.declare_parameter('max_steps', 500).value
        batch_size = self.declare_parameter('batch_size', 256).value
        buffer_size = self.declare_parameter(
            'buffer_size', 200000).value
        seed = self.declare_parameter('seed', 0).value
        actor_lr = self.declare_parameter('actor_lr', 1e-3).value
        critic_lr = self.declare_parameter('critic_lr', 1e-3).value
        gamma = self.declare_parameter('gamma', 0.99).value
        tau = self.declare_parameter('tau', 0.005).value
        learning_interval = self.declare_parameter(
            'learning_interval', 1).value
        gradient_updates = self.declare_parameter('gradient_updates', 1).value
        save_interval = self.declare_parameter('save_interval', 10).value
        time_delta = self.declare_parameter('time_delta', 0.0).value
        checkpoint_dir = self.declare_parameter(
            'checkpoint_dir', 'data/models/maddpg').value
        log_dir = self.declare_parameter('log_dir', 'data/tensor').value
        record_dir = self.declare_parameter('record_dir', 'data').value
        image_dir = self.declare_parameter('image_dir', 'image').value

        if num_episodes < 1 or max_steps < 1 or batch_size < 1:
            raise ValueError(
                'num_episodes, max_steps and batch_size must be positive')
        if buffer_size < batch_size:
            raise ValueError(
                'buffer_size must be greater than or equal to batch_size')
        if learning_interval < 1 or gradient_updates < 1 or save_interval < 1:
            raise ValueError(
                'learning_interval, gradient_updates and save_interval must be positive')
        if time_delta < 0:
            raise ValueError('time_delta must not be negative')
        if actor_lr <= 0 or critic_lr <= 0:
            raise ValueError('actor_lr and critic_lr must be positive')
        if not 0 <= gamma <= 1 or not 0 <= tau <= 1:
            raise ValueError('gamma and tau must be between 0 and 1')

        checkpoint_dir = os.path.abspath(os.path.expanduser(checkpoint_dir))
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        mode = 'evaluation' if self.evaluate else 'training'
        self.writer = SummaryWriter(log_dir=os.path.join(log_dir, mode))
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(
            f'Mode: {mode}; map: {map_number}; robots: {robot_number}; '
            f'device: {device}; episodes: {num_episodes}; '
            f'max steps: {max_steps}; batch size: {batch_size}; '
            f'learning interval: {learning_interval}; '
            f'gradient updates: {gradient_updates}; '
            f'actor lr: {actor_lr}; critic lr: {critic_lr}; '
            f'gamma: {gamma}; tau: {tau}; time delta: {time_delta}')
        if device.type == 'cuda':
            self.get_logger().info(
                f'CUDA device: {torch.cuda.get_device_name(0)}')

        env = Env(
            robot_number, map_number, max_steps=max_steps,
            data_dir=record_dir, image_dir=image_dir)
        n_agents = env.number_of_robots
        actor_dims = env.observation_space()
        critic_dims = sum(actor_dims)
        n_actions = env.action_space()

        maddpg_agents = MADDPG(
            actor_dims, critic_dims, n_agents, n_actions,
            fc1=800, fc2=600, gamma=gamma, tau=tau,
            alpha=actor_lr, beta=critic_lr, scenario='robot',
            chkpt_dir=checkpoint_dir, node_logger=self,
            log_dir=os.path.join(log_dir, mode))
        memory = None if self.evaluate else MultiAgentReplayBuffer(
            buffer_size, critic_dims, actor_dims, n_actions, n_agents,
            batch_size=batch_size)

        if self.evaluate:
            maddpg_agents.load_checkpoint()
            self.get_logger().info(f'Loaded checkpoints from {checkpoint_dir}')

        total_steps = 0
        score_history = []
        episode_steps_history = []
        goal_history = []
        collision_history = []
        learn_step_counter = 0
        update_actor_interval = 1
        started_at = time.perf_counter()

        for episode in range(num_episodes):
            self.gazebo_control.unpause_gazebo()
            obs = env.reset()
            list_obs = list(obs.values())
            score = 0.0
            terminal = [False] * n_agents
            episode_step = 0

            while not any(terminal):
                actions = maddpg_agents.choose_action(
                    obs, evaluate=self.evaluate)
                obs_, reward, done, truncated, _ = env.step(
                    actions)
                list_done = list(done.values())
                list_reward = list(reward.values())
                list_actions = list(actions.values())
                list_obs_ = list(obs_.values())
                list_trunc = list(truncated.values())
                terminal = [d or t for d, t in zip(list_done, list_trunc)]

                if not self.evaluate:
                    state = obs_list_to_state_vector(list_obs)
                    state_ = obs_list_to_state_vector(list_obs_)
                    memory.store_transition(
                        list_obs, state, list_actions, list_reward,
                        list_obs_, state_, list_done)
                    if total_steps % learning_interval == 0:
                        self.gazebo_control.pause_gazebo()
                        for _ in range(gradient_updates):
                            if maddpg_agents.learn(
                                    memory, learn_step_counter,
                                    update_actor_interval) != 0:
                                learn_step_counter += 1
                        self.gazebo_control.unpause_gazebo()

                obs = obs_
                list_obs = list_obs_
                score += sum(list_reward)
                total_steps += 1
                episode_step += 1
                time.sleep(time_delta)

            mean_reward = score / robot_number
            episode_goals = env.goals
            episode_collisions = env.collisions
            self.writer.add_scalar('reward', mean_reward, episode)
            self.writer.add_scalar('episode_steps', episode_step, episode)
            self.writer.add_scalar('goals', episode_goals, episode)
            self.writer.add_scalar('collisions', episode_collisions, episode)
            score_history.append(mean_reward)
            episode_steps_history.append(episode_step)
            goal_history.append(episode_goals)
            collision_history.append(episode_collisions)
            avg_score = np.mean(score_history[-10:])
            self.get_logger().info(
                f'{mode} episode {episode + 1}/{num_episodes}: '
                f'reward {mean_reward:.3f}, average {avg_score:.3f}, '
                f'steps {episode_step}, goals {episode_goals}, '
                f'collisions {episode_collisions}, '
                f'learn steps {learn_step_counter}')

            if not self.evaluate and (
                    (episode + 1) % save_interval == 0
                    or episode + 1 == num_episodes):
                maddpg_agents.save_checkpoint()
                self.get_logger().info(
                    'Saved checkpoints to '
                    f'{os.path.join(checkpoint_dir, "robot")}')

        elapsed = time.perf_counter() - started_at
        summary = {
            'mode': mode,
            'algorithm': 'MADDPG',
            'episodes': num_episodes,
            'max_steps': max_steps,
            'batch_size': batch_size,
            'buffer_size': buffer_size,
            'learning_interval': learning_interval,
            'gradient_updates': gradient_updates,
            'actor_lr': actor_lr,
            'critic_lr': critic_lr,
            'gamma': gamma,
            'tau': tau,
            'time_delta': time_delta,
            'seed': seed,
            'device': str(device),
            'mean_reward': float(np.mean(score_history)),
            'mean_reward_last_100': float(np.mean(score_history[-100:])),
            'mean_episode_steps': float(np.mean(episode_steps_history)),
            'success_rate': float(np.mean(np.array(goal_history) > 0)),
            'success_rate_last_100': float(
                np.mean(np.array(goal_history[-100:]) > 0)),
            'collision_rate': float(np.mean(np.array(collision_history) > 0)),
            'collision_rate_last_100': float(
                np.mean(np.array(collision_history[-100:]) > 0)),
            'total_env_steps': total_steps,
            'learn_steps': learn_step_counter,
            'wall_time_seconds': elapsed,
            'cuda_peak_memory_bytes': (
                torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0),
        }
        summary_path = os.path.join(log_dir, mode, 'summary.json')
        with open(summary_path, 'w', encoding='utf-8') as summary_file:
            json.dump(summary, summary_file, indent=2)
            summary_file.write('\n')
        self.writer.flush()
        self.writer.close()
        self.get_logger().info(
            f'{mode.capitalize()} summary: mean reward {summary["mean_reward"]:.3f}, '
            f'success rate {summary["success_rate"]:.3f}, '
            f'collision rate {summary["collision_rate"]:.3f}, '
            f'mean steps {summary["mean_episode_steps"]:.1f}, '
            f'elapsed {elapsed:.1f}s')
        self.get_logger().info(f'{mode.capitalize()} completed')


class GazeboControl(Node):
    def __init__(self):
        super().__init__('gazebo_control')
        self.pause_client = self.create_client(Empty, '/pause_physics')
        self.unpause_client = self.create_client(Empty, '/unpause_physics')

    def call_service(self, client):
        while not client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service not available, waiting again...')
        request = Empty.Request()
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        if future.result() is None:
            raise RuntimeError(f'Service call failed: {future.exception()}')

    def pause_gazebo(self):
        self.call_service(self.pause_client)

    def unpause_gazebo(self):
        self.call_service(self.unpause_client)


def main(args=None):
    rclpy.init(args=args)
    gazebo_control = None
    node = None
    try:
        gazebo_control = GazeboControl()
        node = MADDPGNode(gazebo_control)
    finally:
        if node is not None:
            node.destroy_node()
        if gazebo_control is not None:
            gazebo_control.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
