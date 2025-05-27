import gymnasium as gym
import numpy as np
import pdb  # For debugging purposes, can be removed in production code

class ResidualEnvWrapper(gym.Env):
    def __init__(self, base_env, ik_arm_id=0, residual_arm_id=0):
        super().__init__()
        self.env = base_env
        self.ik_arm_id = ik_arm_id
        self.residual_arm_id = residual_arm_id

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space  # residual has same shape

    def reset(self, **kwargs):
        '''
        Reset the environment and return the initial observation.
        Args:
            **kwargs: Additional keyword arguments to pass to the environment's reset method.

        Returns:
            The initial observation of the environment. Returned value is a tuple (<numpy_array>, <info_dict>).
        '''
        first_obs, info = self.env.reset(**kwargs)
        return first_obs, info

    def step(self, residual_action):
        '''
        Step the environment with the residual action and return the next observation, reward, done, and info.
        Args:
            residual_action: The action to apply, which is a numpy array of shape (action_dims,).
        Returns:
            A tuple containing:
                - next_observation: The next observation after applying the action.
                - reward: The reward received after taking the action.
                - terminated: A boolean indicating if the episode has ended.
                - truncated: A boolean indicating if the episode was truncated.
                - info: Additional information from the environment.
        '''
        baseline_action = self.env.ik_policy.act()  # or env.ik_policies[...].act()
        final_action = np.clip(baseline_action + residual_action, -1.0, 1.0)
        next_observation, reward, terminated, truncated, info = self.env.step(final_action) # returns next_observation, reward, done, info
        return next_observation, reward, terminated, truncated, info

    def stack_observations(self, new_observation):
        '''
        Stack the previous observations with the new observation.
        Args:
            new_observation: The new observation to stack.
        Returns:
            The updated stacked observations.
        '''
        print("Stacking observations")
        prev_stack = self.current_obs_stack
        # Remove the first (oldest) observation and append the new one at the end
        updated_stack = np.roll(prev_stack, shift=-1, axis=1)  # Shift the stack left by one position
        updated_stack[:, -1] = new_observation  # Place the new observation in the last column
        self.current_obs_stack = updated_stack

        return updated_stack

    def render(self):
        '''
        Render the environment.
        Returns:
            The rendered output of the environment.
        '''
        return self.env.render()
