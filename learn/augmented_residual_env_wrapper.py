import gymnasium as gym
import numpy as np
import pdb  # For debugging purposes, can be removed in production code

class ResidualEnvWrapper(gym.Env):              # ← inherit Wrapper
    def __init__(self, base_env, stack_len: int = 2):
        super().__init__()
        self.stack_len = stack_len
        self.env = base_env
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
            self.obs_stack = np.tile(obs, (self.stack_len, 1)) # tile function creates a stack of shape (stack_len, obs_dim)
        else:
            self.obs_stack = np.roll(self.obs_stack, -1, axis=0) # shift the stack left by one position
            self.obs_stack[-1] = obs # update the last observation in the stack
        augmented_obs = np.concatenate([self.obs_stack.flatten(), self.last_baseline]) # concatenate the stacked observations with the last baseline action
        
        print(f"Observation before augmentation: {obs}")  # Debugging line, can be removed later
        print(f"Observation stack shape: {self.obs_stack.shape}")  # Debugging line
        print(f"Augmented observation shape: {augmented_obs.shape}")  # Debugging line, can be removed later
        print(f"Augmented observation: {augmented_obs}")  # Debugging line, can be removed later
        print(f"Last baseline action: {self.last_baseline}")  # Debugging line, can be removed later
        pdb.set_trace()
        # exit()
        return augmented_obs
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
