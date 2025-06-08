import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import wandb

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes=(256, 256)):
        super().__init__()
        layers = []
        dims = [input_dim] + list(hidden_sizes)
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
        layers += [nn.Linear(dims[-1], output_dim)]
        self.model = nn.Sequential(*layers)
    def forward(self, x):
        return self.model(x)

class TD3Agent:
    def __init__(self, obs_dim, act_dim, act_limit):
        self.actor = MLP(obs_dim, act_dim)
        self.actor_target = MLP(obs_dim, act_dim)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.q1 = MLP(obs_dim + act_dim, 1)
        self.q2 = MLP(obs_dim + act_dim, 1)
        self.q1_target = MLP(obs_dim + act_dim, 1)
        self.q2_target = MLP(obs_dim + act_dim, 1)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=1e-3)
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=1e-3)
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=1e-3)

        self.replay_buffer = deque(maxlen=1_000_000)
        self.gamma = 0.99
        self.tau = 0.005
        self.act_limit = act_limit
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor.to(self.device)
        self.q1.to(self.device)
        self.q2.to(self.device)
        self.q1_target.to(self.device)
        self.q2_target.to(self.device)

        self._train_step_counter = 0

        wandb.init(
            project="Residual_Policy_Learning",
            entity="danivg",
            name="Custom_TD3",
            config={
                "gamma": self.gamma,
                "tau": self.tau,
                "buffer_size": len(self.replay_buffer),
                "actor_lr": self.actor_opt.defaults["lr"],
                "critic_lr": self.q1_opt.defaults["lr"],
            }
        )

    def select_action(self, obs):
        obs_tensor = torch.FloatTensor(obs).to(self.device).unsqueeze(0)
        with torch.no_grad():
            # Add noise to the action for exploration
            action = self.actor(obs_tensor).cpu().numpy().flatten() + np.random.normal(0, 0.1, size=self.actor.output_dim)
        return np.clip(action, -self.act_limit, self.act_limit)

    def store(self, obs, action, reward, next_obs, done):
        self.replay_buffer.append((obs, action, reward, next_obs, done))

    def sample_batch(self, batch_size=256):
        batch = random.sample(self.replay_buffer, batch_size)
        obs, actions, rewards, next_obs, dones = map(np.array, zip(*batch))
        return (
            torch.FloatTensor(obs).to(self.device),
            torch.FloatTensor(actions).to(self.device),
            torch.FloatTensor(rewards).unsqueeze(1).to(self.device),
            torch.FloatTensor(next_obs).to(self.device),
            torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        )

    def train_step(self, global_step, batch_size=256, policy_delay=2, noise_std=0.1):
        if len(self.replay_buffer) < batch_size:
            return

        obs, act, rew, next_obs, done = self.sample_batch(batch_size)
        with torch.no_grad():
            noise = torch.normal(0, noise_std, size=act.shape).to(self.device)
            noise = torch.clamp(noise, -0.5, 0.5)
            next_action = self.actor_target(next_obs) + noise
            next_action = torch.clamp(next_action, -self.act_limit, self.act_limit)

            q1_target = self.q1_target(torch.cat([next_obs, next_action], dim=1))
            q2_target = self.q2_target(torch.cat([next_obs, next_action], dim=1))
            q_target = rew + self.gamma * (1 - done) * torch.min(q1_target, q2_target)

        q1_pred = self.q1(torch.cat([obs, act], dim=1))
        q2_pred = self.q2(torch.cat([obs, act], dim=1))

        q1_loss = nn.MSELoss()(q1_pred, q_target)
        q2_loss = nn.MSELoss()(q2_pred, q_target)

        self.q1_opt.zero_grad()
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad()
        q2_loss.backward()
        self.q2_opt.step()

        if global_step % 100 == 0:
            wandb.log({
                "train/Q1_loss": q1_loss.item(),
                "train/Q2_loss": q2_loss.item(),
                "train/Q1_value": q1_pred.mean().item(),
                "train/Q2_value": q2_pred.mean().item(),
            }, step=global_step)

        # Delayed policy update
        if global_step % policy_delay == 0:
            actor_loss = -self.q1(torch.cat([obs, self.actor(obs)], dim=1)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.q1.parameters(), self.q1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.q2.parameters(), self.q2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            wandb.log({
                "train/Actor_loss": actor_loss.item(),
            }, step=global_step)

        self._train_step_counter += 1

