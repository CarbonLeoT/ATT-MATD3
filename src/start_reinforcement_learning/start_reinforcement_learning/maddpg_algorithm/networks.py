import os

import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def _save_state_dict(module, chkpt_file):
    os.makedirs(os.path.dirname(chkpt_file), exist_ok=True)
    temporary_file = chkpt_file + '.tmp'
    T.save(module.state_dict(), temporary_file)
    os.replace(temporary_file, chkpt_file)


def _load_state_dict(module, chkpt_file):
    module.load_state_dict(
        T.load(chkpt_file, map_location=module.device, weights_only=True))


class MultiAgentAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=2):
        super().__init__()
        heads = num_heads if embed_dim % num_heads == 0 else 1
        self.attn = nn.MultiheadAttention(
            embed_dim, heads, batch_first=True)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, tokens):
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return self.ln(tokens + attn_out)


class _CriticBranch(nn.Module):
    def __init__(self, input_dims, fc1_dims, fc2_dims, n_agents, n_actions):
        super().__init__()
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.use_attention = (n_agents >= 1) and (input_dims % n_agents == 0)
        if self.use_attention:
            self.obs_dim = input_dims // n_agents
            token_dim = min(128, fc1_dims)
            num_heads = 2 if token_dim % 2 == 0 else 1
            self.token_encoder = nn.Sequential(
                nn.Linear(self.obs_dim + n_actions, token_dim),
                nn.LayerNorm(token_dim),
                nn.ReLU(),
            )
            self.attention = MultiAgentAttentionBlock(
                token_dim, num_heads=num_heads)
            head_in_dim = n_agents * token_dim
        else:
            head_in_dim = input_dims + n_agents * n_actions

        self.fc1 = nn.Linear(head_in_dim, fc1_dims)
        self.ln1 = nn.LayerNorm(fc1_dims)
        self.fc2 = nn.Linear(fc1_dims, fc2_dims)
        self.ln2 = nn.LayerNorm(fc2_dims)
        self.q = nn.Linear(fc2_dims, 1)

    def forward(self, s, a):
        if self.use_attention:
            batch_size = s.shape[0]
            s_agents = s.view(batch_size, self.n_agents, self.obs_dim)
            a_agents = a.view(batch_size, self.n_agents, self.n_actions)
            tokens = self.token_encoder(T.cat([s_agents, a_agents], dim=-1))
            tokens = self.attention(tokens)
            x = tokens.reshape(batch_size, -1)
        else:
            x = T.cat([s, a], dim=1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        return self.q(x)


class CriticNetwork(nn.Module):
    def __init__(self, beta, input_dims, fc1_dims, fc2_dims,
                 n_agents, n_actions, name, chkpt_dir):
        super().__init__()
        self.name = name
        self.chkpt_file = os.path.join(chkpt_dir, name)
        self.q1_net = _CriticBranch(
            input_dims, fc1_dims, fc2_dims, n_agents, n_actions)
        self.q2_net = _CriticBranch(
            input_dims, fc1_dims, fc2_dims, n_agents, n_actions)

        self.optimizer = optim.Adam(self.parameters(), lr=beta)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def q1_q2(self, s, a):
        return self.q1_net(s, a), self.q2_net(s, a)

    def forward(self, s, a):
        return self.q1_net(s, a)

    def save_checkpoint(self, chkpt_dir=None):
        path = (
            self.chkpt_file if chkpt_dir is None
            else os.path.join(chkpt_dir, self.name))
        _save_state_dict(self, path)

    def load_checkpoint(self, chkpt_dir=None):
        path = (
            self.chkpt_file if chkpt_dir is None
            else os.path.join(chkpt_dir, self.name))
        _load_state_dict(self, path)


class ActorNetwork(nn.Module):
    def __init__(self, alpha, input_dims, fc1_dims, fc2_dims,
                 n_actions, name, chkpt_dir):
        super().__init__()
        self.name = name
        self.chkpt_file = os.path.join(chkpt_dir, name)

        self.layer_1 = nn.Linear(input_dims, fc1_dims)
        self.ln_1 = nn.LayerNorm(fc1_dims)
        self.layer_2 = nn.Linear(fc1_dims, fc2_dims)
        self.ln_2 = nn.LayerNorm(fc2_dims)
        self.layer_3 = nn.Linear(fc2_dims, n_actions)
        nn.init.uniform_(self.layer_3.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.layer_3.bias, -3e-3, 3e-3)

        self.tanh = nn.Tanh()
        self.optimizer = optim.Adam(self.parameters(), lr=alpha)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward_with_preact(self, s):
        x = F.relu(self.ln_1(self.layer_1(s)))
        x = F.relu(self.ln_2(self.layer_2(x)))
        pre_act = self.layer_3(x)
        return self.tanh(pre_act), pre_act

    def forward(self, s):
        action, _ = self.forward_with_preact(s)
        return action

    def save_checkpoint(self, chkpt_dir=None):
        path = (
            self.chkpt_file if chkpt_dir is None
            else os.path.join(chkpt_dir, self.name))
        _save_state_dict(self, path)

    def load_checkpoint(self, chkpt_dir=None):
        path = (
            self.chkpt_file if chkpt_dir is None
            else os.path.join(chkpt_dir, self.name))
        _load_state_dict(self, path)
