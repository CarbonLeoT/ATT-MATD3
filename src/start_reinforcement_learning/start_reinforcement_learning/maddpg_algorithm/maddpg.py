import os
import time

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from start_reinforcement_learning.maddpg_algorithm.agent import Agent  # type: ignore


class MADDPG:
    def __init__(self, actor_dims, critic_dims, n_agents, n_actions,
                 scenario='robot', alpha=0.01, beta=0.01, fc1=512,
                 fc2=512, gamma=0.7, tau=0.01, chkpt_dir='tmp/maddpg/',
                 node_logger=None, log_dir='data/tensor'):
        self.agents = []
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.logger = node_logger
        self.writer = SummaryWriter(log_dir=os.path.join(log_dir, 'algorithm'))
        chkpt_dir = os.path.join(chkpt_dir, scenario)
        for agent_idx in range(self.n_agents):
            self.agents.append(Agent(
                actor_dims[agent_idx], critic_dims, n_actions, n_agents,
                agent_idx, alpha=alpha, beta=beta, chkpt_dir=chkpt_dir,
                fc1=fc1, fc2=fc2, gamma=gamma, tau=tau,
                node_logger=self.logger, log_dir=log_dir))

    def save_checkpoint(self):
        for agent in self.agents:
            agent.save_models()

    def load_checkpoint(self):
        for agent in self.agents:
            agent.load_models()

    def choose_action(self, raw_obs, evaluate=False):
        actions = {}
        for agent_id, agent in zip(raw_obs, self.agents):
            actions[agent_id] = agent.choose_action(
                raw_obs[agent_id], evaluate=evaluate)
        return actions

    def learn(self, memory, learn_step_counter, update_actor_interval):
        if not memory.ready():
            return 0

        start_time = time.perf_counter()
        actor_states, states, actions, rewards, \
            actor_new_states, states_, dones = memory.sample_buffer()
        device = self.agents[0].actor.device

        states = torch.as_tensor(states, dtype=torch.float32, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        states_ = torch.as_tensor(states_, dtype=torch.float32, device=device)
        dones = torch.as_tensor(dones, dtype=torch.bool, device=device)
        old_actions = torch.cat([
            torch.as_tensor(action, dtype=torch.float32, device=device)
            for action in actions
        ], dim=1)

        with torch.no_grad():
            new_actions = torch.cat([
                agent.target_actor(torch.as_tensor(
                    actor_new_states[agent_idx], dtype=torch.float32,
                    device=device))
                for agent_idx, agent in enumerate(self.agents)
            ], dim=1)

        critic_losses = []
        actor_losses = []
        target_values = []
        update_actor = learn_step_counter % update_actor_interval == 0
        for agent_idx, agent in enumerate(self.agents):
            with torch.no_grad():
                target_Q = agent.target_critic(states_, new_actions).reshape(-1)
                target_Q = target_Q.masked_fill(dones.any(dim=1), 0.0)
                target = rewards[:, agent_idx] + agent.gamma * target_Q

            current_Q = agent.critic(states, old_actions).reshape(-1)
            critic_loss = F.mse_loss(current_Q, target)
            agent.critic.optimizer.zero_grad()
            critic_loss.backward()
            agent.critic.optimizer.step()
            critic_losses.append(critic_loss.detach())
            target_values.append(target.mean())

            if update_actor:
                current_actions = []
                for actor_idx, actor_agent in enumerate(self.agents):
                    actor_state = torch.as_tensor(
                        actor_states[actor_idx], dtype=torch.float32,
                        device=device)
                    current_actions.append(actor_agent.actor(actor_state))
                mu = torch.cat(current_actions, dim=1)
                for parameter in agent.critic.parameters():
                    parameter.requires_grad_(False)
                actor_loss = -agent.critic(states, mu).mean()
                agent.actor.optimizer.zero_grad()
                actor_loss.backward()
                agent.actor.optimizer.step()
                for parameter in agent.critic.parameters():
                    parameter.requires_grad_(True)
                actor_losses.append(actor_loss.detach())

            agent.update_network_parameters()

        self.writer.add_scalar(
            'critic loss', torch.stack(critic_losses).mean(), learn_step_counter)
        if actor_losses:
            self.writer.add_scalar(
                'actor loss', torch.stack(actor_losses).mean(), learn_step_counter)
        self.writer.add_scalar(
            'Q', torch.stack(target_values).mean(), learn_step_counter)
        self.writer.add_scalar(
            'learn time', time.perf_counter() - start_time, learn_step_counter)
        return 1
