import gymnasium as gym
import numpy as np

class ResidualEnvWrapper(gym.Env):
    def __init__(self, base_env, ik_arm_id=0, residual_arm_id=1):
        super().__init__()
        self.env = base_env
        self.ik_arm_id = ik_arm_id
        self.residual_arm_id = residual_arm_id

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space  # residual has same shape

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, residual_action):
        baseline_action = self.env.ik_policy.act()  # or env.ik_policies[...].act()
        final_action = np.clip(baseline_action + residual_action, -1.0, 1.0)
        return self.env.step(final_action)

    def render(self, mode="human"):
        return self.env.render(mode)
