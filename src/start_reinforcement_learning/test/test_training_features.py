import numpy as np
import torch

from start_reinforcement_learning.maddpg_algorithm.agent import Agent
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
