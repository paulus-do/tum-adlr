import gymnasium as gym
import numpy as np
import pdb  # For debugging purposes, can be removed in production code

class ResidualEnvWrapper(gym.Env):
    def __init__(self, base_env, ik_arm_id=0, residual_arm_id=0):
        super().__init__()
        self.env = base_env
        self.ik_arm_id = ik_arm_id
        self.residual_arm_id = residual_arm_id
        self.render_mode = base_env.render_mode  # Keep the render mode from the base environment
        self.observation_space = self.env.observation_space
        low = -1*np.ones(self.env.action_space.shape, dtype=np.float32)
        high =  np.ones(self.env.action_space.shape, dtype=np.float32)
        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = self.env.action_space  # residual has same shape
        self.baseline_action=np.zeros(8)
        self.target_cube=np.zeros(3)
    def reset(self, **kwargs):
        '''
        Reset the environment and return the initial observation.
        Args:
            **kwargs: Additional keyword arguments to pass to the environment's reset method.

        Returns:
            The initial observation of the environment. Returned value is a tuple (<numpy_array>, <info_dict>).
        '''
        first_obs, info = self.env.reset(**kwargs)
        first_obs_mod=np.hstack((first_obs,self.baseline_action,self.target_cube))
        # self.current_obs_stack = np.tile(first_obs[:, np.newaxis], (1, 4))  # (146, 4)
        # flattened_obs = self.current_obs_stack.flatten()  # shape (584,)
        return first_obs_mod, info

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
        residual_action=self.env._process_action(residual_action)# Transfer from [-1,1] -> +/- 2.5% joint limits
        #baseline_action = self.env.ik_policy.act()  # gets Inverse kinematics policy
        bounds = self.env.joint_limits.copy()  # gets joint limits for robots
        low, high = bounds.T
        final_action = np.clip( self.baseline_action + residual_action,low,high) #ensures that the sum is still in limits
        [obs, reward, terminate, status, info] = self.env.step(final_action)
        self.baseline_action = self.env.ik_policy.act()
        if self.env.ik_policy.target_object is not None:
            self.target_cube=self.env.ik_policy.target_object_pose[:3]

        obs_mod=np.hstack((obs, self.baseline_action,self.target_cube))
        return obs_mod, reward, terminate, status, info

    def stack_observations(self, new_observation):
        '''
        Stack the previous observations with the new observation.
        Args:
            new_observation: The new observation to stack.
        Returns:
            The updated stacked observations.
        '''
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