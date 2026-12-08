from collections import deque
import ctypes
import json
import os
import time

from ament_index_python.packages import get_package_prefix
import numpy as np
import rclpy
from rclpy.node import Node
import torch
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
        max_steps = self.declare_parameter('max_steps', 400).value
        batch_size = self.declare_parameter('batch_size', 256).value
        buffer_size = self.declare_parameter('buffer_size', 200000).value
        seed = self.declare_parameter('seed', 0).value
        actor_lr = self.declare_parameter('actor_lr', 1e-4).value
        critic_lr = self.declare_parameter('critic_lr', 3e-4).value
        gamma = self.declare_parameter('gamma', 0.98).value
        tau = self.declare_parameter('tau', 0.005).value
        fc1 = self.declare_parameter('fc1', 256).value
        fc2 = self.declare_parameter('fc2', 256).value
        learning_interval = self.declare_parameter(
            'learning_interval', 1).value
        gradient_updates = self.declare_parameter('gradient_updates', 1).value
        update_actor_interval = self.declare_parameter(
            'update_actor_interval', 2).value
        warmup_steps = self.declare_parameter('warmup_steps', 3000).value
        step_sim_duration = self.declare_parameter(
            'step_sim_duration', 0.10).value
        physics_step_size = self.declare_parameter(
            'physics_step_size', 0.002).value
        curriculum = self.declare_parameter('curriculum', True).value
        expl_decay_steps = self.declare_parameter(
            'expl_decay_steps', 80000).value
        save_interval = self.declare_parameter('save_interval', 50).value
        image_save_interval = self.declare_parameter(
            'image_save_interval', 50).value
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
        if (learning_interval < 1 or gradient_updates < 1
                or save_interval < 1 or update_actor_interval < 1):
            raise ValueError(
                'learning_interval, gradient_updates, update_actor_interval '
                'and save_interval must be positive')
        if (time_delta < 0 or warmup_steps < 0
                or step_sim_duration <= 0 or physics_step_size <= 0):
            raise ValueError(
                'time_delta and warmup_steps must be >= 0; '
                'step_sim_duration and physics_step_size must be > 0')
        if actor_lr <= 0 or critic_lr <= 0:
            raise ValueError('actor_lr and critic_lr must be positive')
        if not 0 <= gamma <= 1 or not 0 <= tau <= 1:
            raise ValueError('gamma and tau must be between 0 and 1')

        checkpoint_dir = os.path.abspath(os.path.expanduser(checkpoint_dir))
        best_checkpoint_dir = os.path.join(checkpoint_dir, 'best')
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        mode = 'evaluation' if self.evaluate else 'training'
        self.writer = SummaryWriter(log_dir=os.path.join(log_dir, mode))
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(
            f'Mode: {mode}; algorithm: ATT-MATD3; map: {map_number}; '
            f'robots: {robot_number}; device: {device}; '
            f'episodes: {num_episodes}; max steps: {max_steps}; '
            f'batch size: {batch_size}; warmup: {warmup_steps}; '
            f'actor lr: {actor_lr}; critic lr: {critic_lr}; '
            f'gamma: {gamma}; tau: {tau}; step_sim_dt: {step_sim_duration}; '
            f'curriculum: {curriculum}')
        if device.type == 'cuda':
            self.get_logger().info(
                f'CUDA device: {torch.cuda.get_device_name(0)}')

        env = Env(
            robot_number, map_number, max_steps=max_steps,
            data_dir=record_dir, image_dir=image_dir,
            gazebo_control=self.gazebo_control,
            step_sim_duration=step_sim_duration,
            physics_step_size=physics_step_size,
            curriculum=curriculum, evaluate=self.evaluate,
            image_save_interval=image_save_interval)
        n_agents = env.number_of_robots
        actor_dims = env.observation_space()
        critic_dims = sum(actor_dims)
        n_actions = env.action_space()

        maddpg_agents = MADDPG(
            actor_dims, critic_dims, n_agents, n_actions,
            fc1=fc1, fc2=fc2, gamma=gamma, tau=tau,
            alpha=actor_lr, beta=critic_lr, scenario='robot',
            chkpt_dir=checkpoint_dir, node_logger=self,
            log_dir=os.path.join(log_dir, mode),
            expl_decay_steps=expl_decay_steps)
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
        stage_history = []
        sim_dt_history = []
        learn_step_counter = 0
        started_at = time.perf_counter()

        tracked_stage = env.curriculum_stage
        stage_success_window = deque(maxlen=30)
        stage_reward_window = deque(maxlen=30)
        best_stage = 0
        best_success_rate = -1.0
        best_reward = -float('inf')

        def write_summary():
            elapsed = time.perf_counter() - started_at
            summary = {
                'mode': mode,
                'algorithm': 'ATT-MATD3',
                'episodes_completed': len(score_history),
                'episodes': num_episodes,
                'max_steps': max_steps,
                'batch_size': batch_size,
                'buffer_size': buffer_size,
                'warmup_steps': warmup_steps,
                'learning_interval': learning_interval,
                'gradient_updates': gradient_updates,
                'update_actor_interval': update_actor_interval,
                'actor_lr': actor_lr,
                'critic_lr': critic_lr,
                'gamma': gamma,
                'tau': tau,
                'fc1': fc1,
                'fc2': fc2,
                'step_sim_duration': step_sim_duration,
                'physics_step_size': physics_step_size,
                'curriculum': curriculum,
                'final_curriculum_stage': env.curriculum_stage,
                'time_delta': time_delta,
                'seed': seed,
                'device': str(device),
                'mean_reward': float(np.mean(score_history)),
                'mean_reward_last_100': float(np.mean(score_history[-100:])),
                'mean_episode_steps': float(np.mean(episode_steps_history)),
                'mean_step_sim_dt': (
                    float(np.mean(sim_dt_history)) if sim_dt_history else 0.0),
                'success_rate': float(np.mean(np.array(goal_history) > 0)),
                'success_rate_last_50': float(
                    np.mean(np.array(goal_history[-50:]) > 0)),
                'success_rate_last_100': float(
                    np.mean(np.array(goal_history[-100:]) > 0)),
                'collision_rate': float(
                    np.mean(np.array(collision_history) > 0)),
                'collision_rate_last_100': float(
                    np.mean(np.array(collision_history[-100:]) > 0)),
                'total_env_steps': total_steps,
                'learn_steps': learn_step_counter,
                'best_model_stage': best_stage,
                'best_model_success_rate': best_success_rate,
                'wall_time_seconds': elapsed,
                'cuda_peak_memory_bytes': (
                    torch.cuda.max_memory_allocated()
                    if device.type == 'cuda' else 0),
            }
            summary_path = os.path.join(log_dir, mode, 'summary.json')
            tmp_path = summary_path + '.tmp'
            with open(tmp_path, 'w', encoding='utf-8') as summary_file:
                json.dump(summary, summary_file, indent=2)
                summary_file.write('\n')
            os.replace(tmp_path, summary_path)
            return summary

        for episode in range(num_episodes):
            obs = env.reset()
            ep_stage = env.curriculum_stage
            list_obs = list(obs.values())
            score = 0.0
            terminal = [False] * n_agents
            episode_step = 0
            ep_dts = []

            while not any(terminal):
                is_warmup = (not self.evaluate) and (total_steps < warmup_steps)
                actions = maddpg_agents.choose_action(
                    obs, evaluate=self.evaluate, random_action=is_warmup)
                obs_, reward, done, truncated, _ = env.step(actions)
                if env.last_step_sim_dt > 0:
                    ep_dts.append(env.last_step_sim_dt)
                    sim_dt_history.append(env.last_step_sim_dt)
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
                    if (not is_warmup) and (total_steps % learning_interval == 0):
                        for _ in range(gradient_updates):
                            if maddpg_agents.learn(
                                    memory, learn_step_counter,
                                    update_actor_interval) != 0:
                                learn_step_counter += 1

                obs = obs_
                list_obs = list_obs_
                score += sum(list_reward)
                total_steps += 1
                episode_step += 1
                if time_delta > 0:
                    time.sleep(time_delta)

            mean_reward = score / robot_number
            episode_goals = env.goals
            episode_collisions = env.collisions
            env.record_episode()

            mean_dt = float(np.mean(ep_dts)) if ep_dts else 0.0
            noise_std = maddpg_agents.agents[0].noise_std_dev
            score_history.append(mean_reward)
            episode_steps_history.append(episode_step)
            goal_history.append(episode_goals)
            collision_history.append(episode_collisions)
            stage_history.append(ep_stage)

            avg_score = float(np.mean(score_history[-10:]))
            sr50 = float(np.mean(np.array(goal_history[-50:]) > 0))
            self.writer.add_scalar('reward', mean_reward, episode)
            self.writer.add_scalar('episode_steps', episode_step, episode)
            self.writer.add_scalar('goals', episode_goals, episode)
            self.writer.add_scalar('collisions', episode_collisions, episode)
            self.writer.add_scalar('curriculum_stage', ep_stage, episode)
            self.writer.add_scalar('mean_step_sim_dt', mean_dt, episode)
            self.writer.add_scalar('noise_std', noise_std, episode)
            self.writer.add_scalar('success_rate_last_50', sr50, episode)

            self.get_logger().info(
                f'{mode} episode {episode + 1}/{num_episodes} '
                f'[stage {ep_stage}]: reward {mean_reward:.3f}, '
                f'avg10 {avg_score:.3f}, sr50 {sr50:.2f}, '
                f'steps {episode_step}, goals {episode_goals}, '
                f'collisions {episode_collisions}, '
                f'sim_dt {mean_dt:.3f}s, noise {noise_std:.3f}, '
                f'learn steps {learn_step_counter}')

            if not self.evaluate:
                if ep_stage != tracked_stage:
                    tracked_stage = ep_stage
                    stage_success_window.clear()
                    stage_reward_window.clear()
                stage_success_window.append(1 if episode_goals > 0 else 0)
                stage_reward_window.append(mean_reward)

                if len(stage_success_window) >= 10:
                    cur_sr = float(np.mean(stage_success_window))
                    cur_rew = float(np.mean(stage_reward_window))
                    improved = (
                        best_stage == 0
                        or (ep_stage > best_stage and cur_sr > 0.0)
                        or (ep_stage == best_stage and (
                            cur_sr > best_success_rate
                            or (cur_sr == best_success_rate
                                and cur_rew > best_reward))))
                    if improved:
                        best_stage = ep_stage
                        best_success_rate = cur_sr
                        best_reward = cur_rew
                        maddpg_agents.save_checkpoint(
                            chkpt_dir=best_checkpoint_dir)
                        self.get_logger().info(
                            f'Saved best checkpoint (stage {best_stage}, '
                            f'sr30 {best_success_rate:.2f}, '
                            f'rew30 {best_reward:.2f}) to '
                            f'{os.path.join(best_checkpoint_dir, "robot")}')

            if ((episode + 1) % save_interval == 0
                    or episode + 1 == num_episodes):
                if not self.evaluate:
                    maddpg_agents.save_checkpoint()
                    self.get_logger().info(
                        'Saved checkpoints to '
                        f'{os.path.join(checkpoint_dir, "robot")}')
                env.export_excel()
                write_summary()
                self.writer.flush()

        summary = write_summary()
        self.writer.flush()
        self.writer.close()
        self.get_logger().info(
            f'{mode.capitalize()} summary: '
            f'mean reward {summary["mean_reward"]:.3f}, '
            f'success rate {summary["success_rate"]:.3f}, '
            f'sr_last_100 {summary["success_rate_last_100"]:.3f}, '
            f'collision rate {summary["collision_rate"]:.3f}, '
            f'mean steps {summary["mean_episode_steps"]:.1f}, '
            f'elapsed {summary["wall_time_seconds"]:.1f}s')
        self.get_logger().info(f'{mode.capitalize()} completed')


class GazeboControl:
    def __init__(self):
        try:
            prefix = get_package_prefix('start_rl_environment')
            lib_path = os.path.join(prefix, 'lib', 'libgz_stepper.so')
        except Exception:
            lib_path = 'libgz_stepper.so'
        if not os.path.exists(lib_path):
            lib_path = 'libgz_stepper.so'
        self._lib = ctypes.CDLL(lib_path)
        self._lib.gz_stepper_init.argtypes = []
        self._lib.gz_stepper_init.restype = ctypes.c_int
        self._lib.gz_stepper_pause.argtypes = [ctypes.c_int]
        self._lib.gz_stepper_pause.restype = ctypes.c_int
        self._lib.gz_stepper_multi_step.argtypes = [ctypes.c_uint]
        self._lib.gz_stepper_multi_step.restype = ctypes.c_int
        self._lib.gz_stepper_shutdown.argtypes = []
        self._lib.gz_stepper_shutdown.restype = None

        rc = self._lib.gz_stepper_init()
        if rc != 0:
            raise RuntimeError(f'gz_stepper_init failed with code {rc}')

    def pause_gazebo(self):
        rc = self._lib.gz_stepper_pause(1)
        if rc != 0:
            raise RuntimeError(f'gz_stepper_pause(1) failed with code {rc}')

    def unpause_gazebo(self):
        rc = self._lib.gz_stepper_pause(0)
        if rc != 0:
            raise RuntimeError(f'gz_stepper_pause(0) failed with code {rc}')

    def step_world(self, num_steps):
        rc = self._lib.gz_stepper_multi_step(int(num_steps))
        if rc != 0:
            raise RuntimeError(
                f'gz_stepper_multi_step({num_steps}) failed with code {rc}')

    def shutdown(self):
        self._lib.gz_stepper_shutdown()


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
            gazebo_control.shutdown()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
