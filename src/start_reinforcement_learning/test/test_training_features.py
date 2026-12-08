import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from start_reinforcement_learning.env_logic.logic import Env
from start_reinforcement_learning.env_logic.restart_environment import (
    MAP1_BOUNDS,
    MAP1_OBSTACLE_CLEARANCE,
    MAP1_OBSTACLES,
    MIN_ROBOT_CLEARANCE,
    sample_map1_layout,
)
from start_reinforcement_learning.maddpg_algorithm.agent import Agent
from start_reinforcement_learning.maddpg_algorithm.buffer import (
    MultiAgentReplayBuffer,
)
from start_reinforcement_learning.maddpg_algorithm.maddpg import MADDPG
from start_reinforcement_learning.maddpg_algorithm.networks import (
    ActorNetwork,
    CriticNetwork,
)


def test_actor_checkpoint_round_trip(tmp_path):
    network = ActorNetwork(1e-3, 40, 16, 12, 2, 'actor', str(tmp_path))
    state = torch.randn(3, 40, device=network.device)
    network.save_checkpoint()

    with torch.no_grad():
        expected = network(state)
        for parameter in network.parameters():
            parameter.zero_()
        network.load_checkpoint()
        actual = network(state)

    torch.testing.assert_close(actual, expected)


def test_evaluation_action_is_deterministic(tmp_path):
    agent = Agent(
        actor_dims=40, critic_dims=40, n_actions=2, n_agents=1,
        agent_idx=0, chkpt_dir=str(tmp_path), fc1=16, fc2=12,
        log_dir=str(tmp_path))
    observation = np.linspace(0.0, 1.0, 40, dtype=np.float32)
    exploration = agent.random_action_prob
    noise = agent.noise_std_dev

    first = agent.choose_action(observation, evaluate=True)
    second = agent.choose_action(observation, evaluate=True)

    np.testing.assert_array_equal(first, second)
    assert agent.random_action_prob == exploration
    assert agent.noise_std_dev == noise


def test_maddpg_keeps_actor_actions_continuous(tmp_path):
    algorithm = MADDPG(
        [40], 40, 1, 2, fc1=16, fc2=12,
        chkpt_dir=str(tmp_path), log_dir=str(tmp_path))

    class FixedActor:
        def choose_action(self, observation, evaluate=False):
            return np.array([0.8, -0.2], dtype=np.float32)

    algorithm.agents = [FixedActor()]
    actions = algorithm.choose_action({'robot0': np.zeros(40)})

    np.testing.assert_allclose(actions['robot0'], [0.8, -0.2])


def test_critic_step_excludes_actor_loss_gradients(tmp_path):
    np.random.seed(0)
    torch.manual_seed(0)
    algorithm = MADDPG(
        [4], 4, 1, 2, fc1=8, fc2=6, gamma=0.9,
        chkpt_dir=str(tmp_path), log_dir=str(tmp_path),
        grad_clip=1e6)
    memory = MultiAgentReplayBuffer(4, 4, [4], 2, 1, 4)
    for index in range(4):
        observation = np.full(4, index + 1, dtype=np.float32)
        action = np.array([0.25, -0.5], dtype=np.float32)
        memory.store_transition(
            [observation], observation, [action], [0.0],
            [observation], observation, [True])

    agent = algorithm.agents[0]
    device = agent.actor.device
    states = torch.as_tensor(
        memory.state_memory, dtype=torch.float32, device=device)
    actions = torch.as_tensor(
        memory.actor_action_memory[0], dtype=torch.float32, device=device)
    agent.critic.optimizer.zero_grad()
    q1, q2 = agent.critic.q1_q2(states, actions)
    zeros = torch.zeros(4, device=device)
    (F.mse_loss(q1.reshape(-1), zeros)
     + F.mse_loss(q2.reshape(-1), zeros)).backward()
    expected = [
        parameter.grad.clone() for parameter in agent.critic.parameters()
    ]
    agent.critic.optimizer.zero_grad()

    captured = []
    original_step = agent.critic.optimizer.step

    def capture_step():
        captured.extend([
            parameter.grad.clone() for parameter in agent.critic.parameters()
        ])
        return original_step()

    agent.critic.optimizer.step = capture_step
    assert algorithm.learn(memory, 0, 1) != 0

    assert len(captured) == len(expected)
    for actual, expected_gradient in zip(captured, expected):
        torch.testing.assert_close(actual, expected_gradient)


def test_large_distance_progress_is_not_erased():
    env = Env.__new__(Env)
    env.number_of_robots = 1
    env.single_robot_ray_space = 36
    env.velocityReward = 0
    env.distanceReward = 4.0
    env.velocityRewards = 0
    env.distanceRewards = 0
    env.current_linear_velocity = np.zeros(1)
    env.current_angular_velocity = np.zeros(1)
    env.current_goal_location = (0.0, 0.0)
    env.current_pose_x = np.zeros(1)
    env.current_pose_y = np.zeros(1)
    env.distance = np.array([2.0])

    rewards = env.getRewards(np.full((1, 40), 2.0, dtype=np.float32))

    assert rewards[0] > 0


def test_goal_direction_at_goal_is_finite():
    env = Env.__new__(Env)
    env.current_goal_location = (1.0, 2.0)
    env.current_pose_x = np.array([1.0])
    env.current_pose_y = np.array([2.0])
    env.current_orientation_w = np.array([1.0])
    env.current_orientation_x = np.array([0.0])
    env.current_orientation_y = np.array([0.0])
    env.current_orientation_z = np.array([0.0])

    assert env.calculate_goal_direction(0) == 0.0


def test_lidar_resize_handles_invalid_ranges():
    env = Env.__new__(Env)
    env.single_robot_ray_space = 36
    env.single_robot_observation_space = 40
    ranges = np.ones(360, dtype=np.float32)
    ranges[:10] = np.inf
    ranges[10:20] = np.nan
    scan = SimpleNamespace(ranges=ranges, range_max=3.5)

    observation = env.resize_lidar(scan)

    assert observation.shape == (40,)
    assert observation.dtype == np.float32
    assert np.isfinite(observation).all()
    assert observation[0] == 3.5
    assert observation[1] == 0.0
    assert observation[2] == 1.0
    assert np.all(observation[36:] == 0.0)


def test_lidar_resize_rejects_unexpected_ray_count():
    env = Env.__new__(Env)
    env.single_robot_ray_space = 36
    env.single_robot_observation_space = 40
    scan = SimpleNamespace(ranges=np.ones(35), range_max=3.5)

    with pytest.raises(ValueError, match='Expected 360 lidar rays'):
        env.resize_lidar(scan)


def test_soft_update_allows_zero_tau(tmp_path):
    agent = Agent(
        actor_dims=40, critic_dims=40, n_actions=2, n_agents=1,
        agent_idx=0, chkpt_dir=str(tmp_path), fc1=16, fc2=12,
        log_dir=str(tmp_path))
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.fill_(1.0)
        for parameter in agent.target_actor.parameters():
            parameter.zero_()

    agent.update_network_parameters(tau=0.0)

    for parameter in agent.target_actor.parameters():
        assert torch.count_nonzero(parameter) == 0


def test_multiagent_learning_can_run_repeatedly(tmp_path):
    algorithm = MADDPG(
        [4, 4], 8, 2, 2, fc1=8, fc2=6,
        chkpt_dir=str(tmp_path), log_dir=str(tmp_path))
    memory = MultiAgentReplayBuffer(4, 8, [4, 4], 2, 2, 4)
    for index in range(4):
        observations = [
            np.full(4, index + 1, dtype=np.float32),
            np.full(4, index + 2, dtype=np.float32),
        ]
        state = np.concatenate(observations)
        actions = [
            np.array([0.25, -0.5], dtype=np.float32),
            np.array([-0.75, 0.5], dtype=np.float32),
        ]
        memory.store_transition(
            observations, state, actions, [0.0, 0.1],
            observations, state, [False, False])

    assert algorithm.learn(memory, 0, 2) == 1
    assert algorithm.learn(memory, 1, 2) == 1


def test_observation_normalization_bounds():
    env = Env.__new__(Env)
    env.number_of_robots = 2
    env.single_robot_ray_space = 36
    env.max_linear_vel = 0.60
    env.max_angular_vel = 1.0

    scans = [np.zeros(40, dtype=np.float32) for _ in range(2)]
    scans[0][:36] = 3.5
    scans[0][36:] = [0.60, 1.0, 14.0, math.pi]
    scans[1][:36] = 0.35
    scans[1][36:] = [0.0, -1.0, 0.0, -math.pi]

    env.normalize_observations(scans)

    np.testing.assert_allclose(scans[0][:36], 1.0)
    np.testing.assert_allclose(scans[0][36:], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(scans[1][:36], 0.1)
    np.testing.assert_allclose(scans[1][36:], [0.0, -1.0, 0.0, -1.0], atol=1e-6)


def test_direct_velocity_mapping():
    env = Env.__new__(Env)
    env.min_linear_vel = 0.0
    env.max_linear_vel = 0.60
    env.max_angular_vel = 1.0

    assert env.map_action_to_velocities(-1.0, -1.0) == pytest.approx((0.0, -1.0))
    assert env.map_action_to_velocities(0.0, 0.5) == pytest.approx((0.30, 0.5))
    assert env.map_action_to_velocities(1.0, 1.0) == pytest.approx((0.60, 1.0))


def test_actor_remains_unsaturated_during_learning(tmp_path):
    np.random.seed(7)
    torch.manual_seed(7)
    algorithm = MADDPG(
        [40, 40, 40], 120, 3, 2, fc1=256, fc2=256,
        alpha=1e-4, beta=3e-4, chkpt_dir=str(tmp_path), log_dir=str(tmp_path))
    memory = MultiAgentReplayBuffer(512, 120, [40, 40, 40], 2, 3, 64)

    rng = np.random.default_rng(7)
    for _ in range(128):
        obs = [rng.uniform(0.0, 1.0, size=40).astype(np.float32) for _ in range(3)]
        obs_ = [rng.uniform(0.0, 1.0, size=40).astype(np.float32) for _ in range(3)]
        acts = [rng.uniform(-1.0, 1.0, size=2).astype(np.float32) for _ in range(3)]
        rews = [float(rng.uniform(-1.0, 1.0)) for _ in range(3)]
        memory.store_transition(
            obs, np.concatenate(obs), acts, rews,
            obs_, np.concatenate(obs_), [False, False, False])

    for step in range(100):
        algorithm.learn(memory, step, update_actor_interval=2)

    test_obs = torch.rand(128, 40, device=algorithm.agents[0].actor.device)
    with torch.no_grad():
        for agent in algorithm.agents:
            act, pre = agent.actor.forward_with_preact(test_obs)
            assert pre.abs().mean().item() < 3.0
            assert (act.abs() > 0.98).float().mean().item() < 0.2


def test_twin_attention_critic_does_not_mix_batch(tmp_path):
    for n_agents in (1, 3):
        critic = CriticNetwork(
            3e-4, 40 * n_agents, 64, 64, n_agents, 2,
            f'critic_{n_agents}', str(tmp_path))
        critic.eval()
        s = torch.randn(4, 40 * n_agents, device=critic.device)
        a = torch.randn(4, 2 * n_agents, device=critic.device)
        with torch.no_grad():
            q1_a, q2_a = critic.q1_q2(s, a)
            s_mod = s.clone()
            a_mod = a.clone()
            s_mod[1:] += 5.0
            a_mod[1:] *= -1.0
            q1_b, q2_b = critic.q1_q2(s_mod, a_mod)
        torch.testing.assert_close(q1_a[0], q1_b[0])
        torch.testing.assert_close(q2_a[0], q2_b[0])


def test_per_agent_done_masking_preserves_healthy_teammate_q(
        tmp_path, monkeypatch):
    torch.manual_seed(0)
    algorithm = MADDPG(
        [4, 4], 8, 2, 2, fc1=16, fc2=16, gamma=0.9,
        chkpt_dir=str(tmp_path), log_dir=str(tmp_path))
    for agent in algorithm.agents:
        with torch.no_grad():
            agent.target_critic.q1_net.q.weight.zero_()
            agent.target_critic.q1_net.q.bias.fill_(2.0)
            agent.target_critic.q2_net.q.weight.zero_()
            agent.target_critic.q2_net.q.bias.fill_(2.0)

    memory = MultiAgentReplayBuffer(4, 8, [4, 4], 2, 2, 4)
    for _ in range(4):
        obs = [np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32)]
        act = [np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)]
        memory.store_transition(
            obs, np.concatenate(obs), act, [0.0, 0.0],
            obs, np.concatenate(obs), [True, False])

    seen_targets = []
    orig_mse = F.mse_loss

    def spy_mse(input_t, target_t, *args, **kwargs):
        seen_targets.append(target_t.detach().clone())
        return orig_mse(input_t, target_t, *args, **kwargs)

    monkeypatch.setattr(F, 'mse_loss', spy_mse)
    assert algorithm.learn(memory, 0, 2) == 1
    assert len(seen_targets) == 4
    assert torch.all(seen_targets[0] == 0.0)
    assert torch.all(seen_targets[2] != 0.0)


def test_exploration_decay_hits_min_at_exact_steps(tmp_path):
    agent = Agent(
        actor_dims=40, critic_dims=40, n_actions=2, n_agents=1,
        agent_idx=0, chkpt_dir=str(tmp_path), fc1=16, fc2=12,
        noise_std_dev=0.35, expl_min=0.08, expl_decay_steps=100,
        log_dir=str(tmp_path))
    obs = np.zeros(40, dtype=np.float32)

    for _ in range(50):
        agent.choose_action(obs, evaluate=False)
    assert agent.noise_std_dev == pytest.approx(0.215, abs=1e-5)

    for _ in range(50):
        agent.choose_action(obs, evaluate=False)
    assert agent.noise_std_dev == pytest.approx(0.08, abs=1e-5)

    agent.choose_action(obs, evaluate=False)
    assert agent.noise_std_dev == pytest.approx(0.08, abs=1e-5)


def test_map1_layout_sampler_respects_clearances():
    x_min, x_max, y_min, y_max = MAP1_BOUNDS
    for stage in (1, 2, 3):
        for ep in range(30):
            poses, goal_pose = sample_map1_layout(
                3, curriculum_stage=stage, evaluate=(stage == 3 and ep < 10),
                eval_episode_idx=ep)
            gx, gy = goal_pose.position.x, goal_pose.position.y
            assert x_min <= gx <= x_max and y_min <= gy <= y_max
            for ox, oy in MAP1_OBSTACLES:
                assert math.hypot(gx - ox, gy - oy) >= MAP1_OBSTACLE_CLEARANCE
            pts = [(p.position.x, p.position.y) for p in poses]
            assert len(pts) == 3
            for i, (rx, ry) in enumerate(pts):
                assert x_min <= rx <= x_max and y_min <= ry <= y_max
                for ox, oy in MAP1_OBSTACLES:
                    assert math.hypot(
                        rx - ox, ry - oy) >= MAP1_OBSTACLE_CLEARANCE
                for j in range(i + 1, len(pts)):
                    assert math.hypot(
                        rx - pts[j][0],
                        ry - pts[j][1]) >= MIN_ROBOT_CLEARANCE
