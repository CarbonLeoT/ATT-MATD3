import os
import time

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from start_reinforcement_learning.maddpg_algorithm.agent import Agent  # type: ignore


class MADDPG:
    def __init__(self, actor_dims, critic_dims, n_agents, n_actions,
                 scenario='robot', alpha=1e-4, beta=3e-4, fc1=256,
                 fc2=256, gamma=0.98, tau=0.005, chkpt_dir='tmp/maddpg/',
                 node_logger=None, log_dir='data/tensor',
                 policy_noise=0.2, noise_clip=0.5, preact_reg=1e-3,
                 grad_clip=1.0, noise_std_dev=0.35, expl_min=0.08,
                 expl_decay_steps=80000):
        self.agents = []
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.scenario = scenario
        self.logger = node_logger
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.preact_reg = float(preact_reg)
        self.grad_clip = float(grad_clip)
        self.writer = SummaryWriter(log_dir=os.path.join(log_dir, 'algorithm'))
        chkpt_dir = os.path.join(chkpt_dir, scenario)
        for agent_idx in range(self.n_agents):
            self.agents.append(Agent(
                actor_dims[agent_idx], critic_dims, n_actions, n_agents,
                agent_idx, alpha=alpha, beta=beta, chkpt_dir=chkpt_dir,
                fc1=fc1, fc2=fc2, gamma=gamma, tau=tau,
                noise_std_dev=noise_std_dev, expl_min=expl_min,
                expl_decay_steps=expl_decay_steps,
                node_logger=self.logger, log_dir=log_dir))

    def save_checkpoint(self, chkpt_dir=None):
        target_dir = None if chkpt_dir is None else os.path.join(
            chkpt_dir, self.scenario)
        for agent in self.agents:
            agent.save_models(chkpt_dir=target_dir)

    def load_checkpoint(self, chkpt_dir=None):
        target_dir = None if chkpt_dir is None else os.path.join(
            chkpt_dir, self.scenario)
        for agent in self.agents:
            agent.load_models(chkpt_dir=target_dir)

    def choose_action(self, raw_obs, evaluate=False, random_action=False):
        actions = {}
        for agent_id, agent in zip(raw_obs, self.agents):
            if random_action:
                actions[agent_id] = agent.choose_action(
                    raw_obs[agent_id], evaluate=evaluate, random_action=True)
            else:
                actions[agent_id] = agent.choose_action(
                    raw_obs[agent_id], evaluate=evaluate)
        return actions

    def learn(self, memory, learn_step_counter, update_actor_interval=2):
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
            target_next_actions = []
            for agent_idx, agent in enumerate(self.agents):
                next_obs = torch.as_tensor(
                    actor_new_states[agent_idx], dtype=torch.float32,
                    device=device)
                next_act = agent.target_actor(next_obs)
                noise = (torch.randn_like(next_act) * self.policy_noise).clamp(
                    -self.noise_clip, self.noise_clip)
                target_next_actions.append((next_act + noise).clamp(-1.0, 1.0))
            new_actions = torch.cat(target_next_actions, dim=1)

        critic_losses = []
        actor_losses = []
        target_values = []
        preact_abs_means = []
        sat_fracs = []
        update_actor = (learn_step_counter + 1) % update_actor_interval == 0
        for agent_idx, agent in enumerate(self.agents):
            with torch.no_grad():
                target_q1, target_q2 = agent.target_critic.q1_q2(
                    states_, new_actions)
                target_Q = torch.min(target_q1, target_q2).reshape(-1)
                target_Q = target_Q.masked_fill(dones[:, agent_idx], 0.0)
                target = rewards[:, agent_idx] + agent.gamma * target_Q

            current_q1, current_q2 = agent.critic.q1_q2(states, old_actions)
            critic_loss = (
                F.mse_loss(current_q1.reshape(-1), target)
                + F.mse_loss(current_q2.reshape(-1), target))
            agent.critic.optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                agent.critic.parameters(), self.grad_clip)
            agent.critic.optimizer.step()
            critic_losses.append(critic_loss.detach())
            target_values.append(target.mean())

            if update_actor:
                actor_state = torch.as_tensor(
                    actor_states[agent_idx], dtype=torch.float32,
                    device=device)
                mu_i, pre_act_i = agent.actor.forward_with_preact(actor_state)
                joint_actions = old_actions.clone()
                start_col = agent_idx * self.n_actions
                joint_actions[:, start_col:start_col + self.n_actions] = mu_i
                for parameter in agent.critic.parameters():
                    parameter.requires_grad_(False)
                q_val = agent.critic(states, joint_actions).mean()
                preact_penalty = self.preact_reg * (pre_act_i ** 2).mean()
                actor_loss = -q_val + preact_penalty
                agent.actor.optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    agent.actor.parameters(), self.grad_clip)
                agent.actor.optimizer.step()
                for parameter in agent.critic.parameters():
                    parameter.requires_grad_(True)
                actor_losses.append(actor_loss.detach())
                preact_abs_means.append(pre_act_i.detach().abs().mean())
                sat_fracs.append((mu_i.detach().abs() > 0.98).float().mean())

                agent.update_network_parameters()

        self.writer.add_scalar(
            'critic loss', torch.stack(critic_losses).mean(), learn_step_counter)
        if actor_losses:
            self.writer.add_scalar(
                'actor loss', torch.stack(actor_losses).mean(), learn_step_counter)
            self.writer.add_scalar(
                'pre_act_abs_mean',
                torch.stack(preact_abs_means).mean(), learn_step_counter)
            self.writer.add_scalar(
                'action_sat_frac',
                torch.stack(sat_fracs).mean(), learn_step_counter)
        self.writer.add_scalar(
            'Q', torch.stack(target_values).mean(), learn_step_counter)
        self.writer.add_scalar(
            'noise_std', self.agents[0].noise_std_dev, learn_step_counter)
        self.writer.add_scalar(
            'learn time', time.perf_counter() - start_time, learn_step_counter)
        return 1
