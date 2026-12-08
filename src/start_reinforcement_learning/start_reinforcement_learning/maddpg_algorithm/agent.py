import os

import numpy as np
import torch as T
from torch.utils.tensorboard import SummaryWriter

from start_reinforcement_learning.maddpg_algorithm.networks import (
    ActorNetwork,
    CriticNetwork,
)


class Agent:
    def __init__(self, actor_dims, critic_dims, n_actions, n_agents, agent_idx,
                 chkpt_dir, alpha=1e-4, beta=3e-4, fc1=256, fc2=256,
                 gamma=0.98, tau=0.005, noise_std_dev=0.35, expl_min=0.08,
                 expl_decay_steps=80000, node_logger=None,
                 log_dir='data/tensor'):
        self.gamma = gamma
        self.tau = tau
        self.n_actions = n_actions
        self.agent_name = f'agent_{agent_idx}'
        self.initial_noise_std_dev = float(noise_std_dev)
        self.noise_std_dev = float(noise_std_dev)
        self.expl_min = float(expl_min)
        self.expl_decay_steps = max(1, int(expl_decay_steps))
        self.random_action_prob = 0.0
        self.writer = SummaryWriter(
            log_dir=os.path.join(log_dir, self.agent_name))
        self.logger = node_logger

        self.actor = ActorNetwork(
            alpha, actor_dims, fc1, fc2, n_actions,
            chkpt_dir=chkpt_dir, name=self.agent_name + '_actor')
        self.target_actor = ActorNetwork(
            alpha, actor_dims, fc1, fc2, n_actions,
            chkpt_dir=chkpt_dir, name=self.agent_name + '_target_actor')

        self.critic = CriticNetwork(
            beta, critic_dims, fc1, fc2, n_agents, n_actions,
            chkpt_dir=chkpt_dir, name=self.agent_name + '_critic')
        self.target_critic = CriticNetwork(
            beta, critic_dims, fc1, fc2, n_agents, n_actions,
            chkpt_dir=chkpt_dir, name=self.agent_name + '_target_critic')

        self.update_network_parameters(tau=1)

    def choose_action(self, observation, evaluate=False, random_action=False):
        if evaluate:
            state = T.tensor(
                observation[np.newaxis, :], dtype=T.float32,
                device=self.actor.device)
            with T.no_grad():
                action = self.actor.forward(state)
            return action.detach().cpu().numpy()[0]

        if random_action:
            return np.random.uniform(
                -1.0, 1.0, size=self.n_actions).astype(np.float32)

        decay = (
            self.initial_noise_std_dev - self.expl_min) / self.expl_decay_steps
        self.noise_std_dev = max(self.expl_min, self.noise_std_dev - decay)

        state = T.tensor(
            observation[np.newaxis, :], dtype=T.float32,
            device=self.actor.device)
        with T.no_grad():
            actions = self.actor.forward(state)
            noise = T.randn_like(actions) * self.noise_std_dev
            action = T.clamp(actions + noise, -1.0, 1.0)
        return action.cpu().numpy()[0]

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau
        self._soft_update_network_parameters(
            self.actor, self.target_actor, tau)
        self._soft_update_network_parameters(
            self.critic, self.target_critic, tau)

    def _soft_update_network_parameters(self, src, dest, tau):
        with T.no_grad():
            for param, target in zip(src.parameters(), dest.parameters()):
                target.copy_(tau * param + (1 - tau) * target)

    def save_models(self, chkpt_dir=None):
        self.actor.save_checkpoint(chkpt_dir=chkpt_dir)
        self.target_actor.save_checkpoint(chkpt_dir=chkpt_dir)
        self.critic.save_checkpoint(chkpt_dir=chkpt_dir)
        self.target_critic.save_checkpoint(chkpt_dir=chkpt_dir)

    def load_models(self, chkpt_dir=None):
        self.actor.load_checkpoint(chkpt_dir=chkpt_dir)
        self.target_actor.load_checkpoint(chkpt_dir=chkpt_dir)
        self.critic.load_checkpoint(chkpt_dir=chkpt_dir)
        self.target_critic.load_checkpoint(chkpt_dir=chkpt_dir)
