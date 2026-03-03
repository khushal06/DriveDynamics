import torch
import torch.nn as nn

class WorldModel(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.next_state_head = nn.Linear(hidden, state_dim)
        self.reward_head = nn.Linear(hidden, 1)
        self.done_head = nn.Linear(hidden, 1)  # logits

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        h = self.net(x)
        next_state = self.next_state_head(h)
        reward = self.reward_head(h)
        done_logit = self.done_head(h)
        return next_state, reward, done_logit
        