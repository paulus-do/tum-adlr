from stable_baselines3.common.callbacks import BaseCallback
from gymnasium.wrappers import RecordVideo
import numpy as np
import matplotlib.pyplot as plt
import os
import wandb  # For Logging

# Function to create a custom WandB callback for logging
class CustomWandbCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        logs = {
            "time/total_timesteps": self.num_timesteps,
            "time/fps": self.locals.get("fps", 0),
            "time/total_timesteps": self.num_timesteps,
            "train/actor_loss": self.locals.get("loss", {}).get("actor", None),
            "train/critic_loss": self.locals.get("loss", {}).get("critic", None),
            "train/learning_rate": self.model.lr_schedule(self.num_timesteps),
            "train/n_updates": self.num_timesteps,
            "train/episode_reward": self.locals.get("episode", {}).get("r", None),
            "train/episode_length": self.locals.get("episode", {}).get("l", None),
            "train/mean_reward": self.locals.get("mean_reward", None),
        }
        wandb.log({k: v for k, v in logs.items() if v is not None})
        return True
    
# Function to evaluate the agent and return the mean reward
def evaluate_agent(model, env, n_eval_episodes=5, render=False, wandb_on=False):
    rewards = []

    if render:
        video_folder = "eval_videos_1.0(3)"
        os.makedirs(video_folder, exist_ok=True)
        
        # Need to ensure the wrapped_env has render_mode
        env.render_mode = "rgb_array"  # Force set if needed
        
        env = RecordVideo(
            env,
            video_folder,
            episode_trigger=lambda x: True,
            name_prefix="eval_episode"
        )

    action_histories = []
    for ep in range(n_eval_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        episode_actions = []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = env.step(action)
            episode_actions.append(action)
            total_reward += reward
            if render:
                env.render()
        print(f"Episode {ep + 1} | Total Reward: {total_reward:.2f}")
        action_histories.append(episode_actions)

        rewards.append(total_reward)

    rel_episode = np.array(action_histories[0])  # shape: (timesteps, n_angles)
    for angle_idx in range(rel_episode.shape[1]):
        plt.plot(rel_episode[:, angle_idx], label=f"Angle {angle_idx}")
    if render:
        env.close()  # Important for video saving
    plt.legend()
    plt.title("Relative Actions Over Time")
    plt.xlabel("Timesteps")
    plt.ylabel("Action Values")
    # Save plot to wandb if enabled
    if wandb_on:
        wandb.log({"eval/relative_actions": wandb.Image(plt)})
        plt.clf()  # Clear the plot for next use

    return sum(rewards) / len(rewards) if rewards else 0
