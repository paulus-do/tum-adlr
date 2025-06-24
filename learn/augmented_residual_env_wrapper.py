import gymnasium as gym
import numpy as np
import pdb  # For debugging purposes, can be removed in production code

class ResidualEnvWrapper(gym.Wrapper):              # ← inherit Wrapper
    def __init__(self, base_env, stack_len: int = 2):
        super().__init__(base_env)
        self.stack_len = stack_len
        self.render_mode = base_env.render_mode
        # ----- build new observation space:  [stack_len * obs  +  baseline action]
        o_low, o_hi  = base_env.observation_space.low, base_env.observation_space.high
        a_low, a_hi  = base_env.action_space.low,      base_env.action_space.high
        low  = np.concatenate([np.tile(o_low,  stack_len),  a_low])
        high = np.concatenate([np.tile(o_hi,  stack_len),  a_hi])
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)
        self.action_space = base_env.action_space
        # buffers
        self.obs_stack = None
        self.last_baseline = np.zeros_like(a_low)

    # helper -----------------------------------------------------------
    def _augment(self, obs):
        if self.obs_stack is None:                         # first call
            self.obs_stack = np.tile(obs, (self.stack_len, 1))
        else:
            self.obs_stack = np.roll(self.obs_stack, -1, axis=0)
            self.obs_stack[-1] = obs
        return np.concatenate([self.obs_stack.flatten(), self.last_baseline])

    # gym API ----------------------------------------------------------
    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.last_baseline = self.env.ik_policy.act()
        return self._augment(obs), info

    def step(self, residual_action):
        residual_action = self.env._process_action(residual_action)
        self.last_baseline = self.env.ik_policy.act()
        low, hi = self.env.joint_limits.T
        final   = np.clip(self.last_baseline + residual_action, low, hi)
        obs, r, term, trunc, info = self.env.step(final)
        return self._augment(obs), r, term, trunc, info

    def render(self):
        '''
        Render the environment.
        Returns:
            The rendered output of the environment.
        '''
        return self.env.render()
