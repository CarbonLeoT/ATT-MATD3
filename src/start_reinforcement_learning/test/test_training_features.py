from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from start_reinforcement_learning.env_logic.logic import Env
from start_reinforcement_learning.maddpg_algorithm.agent import Agent
from start_reinforcement_learning.maddpg_algorithm.buffer import MultiAgentReplayBuffer
from start_reinforcement_learning.maddpg_algorithm.maddpg import MADDPG
from start_reinforcement_learning.maddpg_algorithm.networks import ActorNetwork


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
        chkpt_dir=str(tmp_path), log_dir=str(tmp_path))
    memory = MultiAgentReplayBuffer(4, 4, [4], 2, 1, 4)
    for index in range(4):
        observation = np.full(4, index + 1, dtype=np.float32)
        action = np.array([0.25, -0.5], dtype=np.float32)
        memory.store_transition(
            [observation], observation, [action], [0.0],
            [observation], observation, [True])

    agent = algorithm.agents[0]
    device = agent.actor.device
    states = torch.as_tensor(memory.state_memory, dtype=torch.float32, device=device)
    actions = torch.as_tensor(
        memory.actor_action_memory[0], dtype=torch.float32, device=device)
    agent.critic.optimizer.zero_grad()
    current_Q = agent.critic(states, actions).reshape(-1)
    F.mse_loss(current_Q, torch.zeros(4, device=device)).backward()
    expected = [parameter.grad.clone() for parameter in agent.critic.parameters()]
    agent.critic.optimizer.zero_grad()

    captured = []
    original_step = agent.critic.optimizer.step

    def capture_step():
        captured.extend([
            parameter.grad.clone() for parameter in agent.critic.parameters()])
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
    env.distanceReward = 20
    env.velocityRewards = 0
    env.distanceRewards = 0
    env.current_linear_velocity = np.zeros(1)
    env.current_angular_velocity = np.zeros(1)
    env.current_goal_location = (0.0, 0.0)
    env.current_pose_x = np.zeros(1)
    env.current_pose_y = np.zeros(1)
    env.distance = np.array([2.0])

    rewards = env.getRewards(np.ones((1, 40), dtype=np.float32))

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

    assert algorithm.learn(memory, 0, 1) == 1
    assert algorithm.learn(memory, 1, 1) == 1
