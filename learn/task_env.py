# Example for a custom task definition

import numpy as np
from typing import Any, Dict, Optional, Tuple
from gymnasium import spaces

from challenge_env.challenge_env.base_env import BaseEnv
from challenge_env.challenge_env.ik_policy import IKPolicy, PolicyState
import pdb


class TaskEnv(BaseEnv):
    def __init__(
        self,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        range_scale: float = 0.02
    ):
        """
        This class defines a custom task environment, including custom observation and action spaces,
        and a custom reward function. It inherits from BaseEnv, which is a subclass of gym.Env.
        """

        super().__init__(render_mode=render_mode, seed=seed)

        self.ik_policy_id = 0  # Here, IK policy controls arm 0
        self.previous_state_machine = None  # For storing the previous state
        self.next_state_machine=0


        if self.ik_policy_id is not None:
            self.ik_policy = IKPolicy(self, arm_id=self.ik_policy_id)

        # Example custom observation and action spaces:
        obs_dims = 2 * self.dof + 13 * self.max_num_objects + self.dof + 3 # 6 is pos (1-3) and velocity of cube (4-6) 
        self.observation_space = spaces.Box(
            low=-np.inf * np.ones(obs_dims),
            high=np.inf * np.ones(obs_dims),
            dtype=np.float32,
        )

        # Define the joint limits for the robot arms
        self.range_scale = range_scale 

        self.action_space = spaces.Box(
            low=-np.ones(self.dof), high=np.ones(self.dof), dtype=np.float32
        )


    def _process_observation(self, state: np.ndarray) -> np.ndarray:
        """
        Your custom feature representation logic goes here.
        Input:
            state: np.ndarray containing the environment state
            as defined in challenge_specifications.STATE_DTYPE
        Output:
            obs: Your custom feature representation as expected by your agent
        """
        # Example:
        dof_measurements = np.concatenate(
            [
                state["qpos_player1"].flatten(),
                state["qvel_player1"].flatten(),
            ]
        )

        object_states = np.concatenate(
            [state["object_poses"].flatten(), state["object_vels"].flatten()]
        )
        obs = np.concatenate([dof_measurements, object_states])
        return obs

    def _process_action(self, action: np.ndarray) -> np.ndarray:
        """
        This function takes the output of the Agent and maps its output to +- 5% of the joint limits
        Input:
            action: np.ndarray as output by your agent
        Output:
            ctrl: Scaled and clipped control signal as expected by the environment
        """
        action = np.clip(action, -1.0, 1.0)
        bounds = self.range_scale * self.joint_limits.copy()  # joint_limits is a property of BaseEnv
        low, high = bounds.T
        ###Center the last output around 0
        low[-1] -= high[-1] / 2
        high[-1] -= high[-1] / 2

        ctrl = low + (action + 1.0) * 0.5 * (high - low)
        return ctrl

    def _get_reward(self, state, info) -> float:
        # Your custom reward function goes here
        reward = sum(info["scores"]) - sum(self.last_score)
        return reward
    
    def _get_reward_2(self, state, info) -> float:
        reward = (sum(info["scores"]) - sum(self.last_score)) * 0.5

        # Time penalty
        reward -= 0.0001  # Time penalty per step
        
        # Penalty for staying in IDLE state
        if self.ik_policy.state == PolicyState.IDLE and self.previous_state_machine == PolicyState.IDLE:
            reward -= 0.01

        # Update previous state
        self.previous_state = self.ik_policy.state
        
        return reward
    
    
    def _get_reward_3(self,state,info,action)->float:
        W=np.eye(8)*0.00001
        reward_place = sum(info["scores"]) - sum(self.last_score)
        penalise_act=action.T @ W @ action
        
        return -penalise_act + reward_place

    def _get_reward_4(self,state,info,action)->float:
        if self.ik_policy.state==self.next_state_machine:
            reward_process=0.01
        else:
            reward_process=0
        current_value=self.ik_policy.state.value
        self.nex_state_machine=current_value + 1 if current_value !=6 else 0     # gets the next state
        reward_place = sum(info["scores"]) - sum(self.last_score)
        return reward_process+reward_place

    def _get_reward_5(self,state,info,action)->float:
        if self.ik_policy.state==self.next_state_machine:
            reward_process=0.01
        elif self.ik_policy.state==self.previous_state_machine:
            reward_process= -0.01
        else:
            reward_process=0

        current_value=self.ik_policy.state.value
        self.nex_state_machine=current_value + 1 if current_value !=6 else 0     # gets the next state
        self.previous_state_machine=current_value -1 if current_value !=0 else 6 # penalise jumping to idle
        
        reward_place = sum(info["scores"]) - sum(self.last_score)
        return reward_process+reward_place

    def _get_reward_6(self, state, info, action) -> float:
        current_value = self.ik_policy.state.value
    
    # Reward for progressing through states (6→0 is good)
        if current_value==self.next_state_machine:
            reward_process=0.01
    # Penalize moving to any smaller state (except 6→0 which is handled above)
        elif current_value < self.previous_state:
            reward_process = -0.01
        else:
            reward_process = 0

        self.nex_state_machine=current_value + 1 if current_value !=6 else 0     # gets the next state
        self.previous_state_machine=current_value -1 if current_value !=0 else 6 # penalise jumping to idle
        
        reward_place = sum(info["scores"]) - sum(self.last_score)
        return reward_process + reward_place




    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:

        # here, the 'action' is the output of your agent policy
        action_arm0 = action #self._process_action(action)

        # call the IK policy to control arm 0
        action_arm1 = np.zeros(self.dof) # self.ik_policy.act() * 0

        state, terminate, info = self.step_sim(
            action_arm0=action, action_arm1=action_arm1
        )

        reward = self._get_reward_5(state, info,action)
        obs = self._process_observation(state)
        self.last_score = info["scores"].copy()
        return obs, reward, terminate, False, info

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        state, info = self.reset_sim(seed=seed)
        self.ik_policy.reset()
        obs = self._process_observation(state)
        self.last_score = info["scores"]

        return obs, {}


if __name__ == "__main__":
    import time
    import imageio

    render_mode = "rgb_array"  # "human" or "rgb_array"

    env = TaskEnv(render_mode=render_mode)
    state, info = env.reset()
    num_episodes = 5

    frames = []
    for e in range(num_episodes):
        tick = time.time()
        t = 0
        while True:
            t += 1
            action = env.ik_policy.act()
            observation, reward, terminate, truncate, info = env.step(action)
            if render_mode == "rgb_array":
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            if terminate:
                print(
                    f"Episode {e}, Score: {info['scores']}, FPS: {t / (time.time() - tick):.2f}"
                )
                env.reset()
                break

    if render_mode == "rgb_array" and frames:
        video_path = "simulation_video.mp4"
        imageio.mimsave(video_path, frames, fps=30)
        print(f"Video saved to {video_path}")

    env.close()