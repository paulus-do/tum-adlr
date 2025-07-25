from stable_baselines3.common.callbacks import BaseCallback
from gymnasium.wrappers import RecordVideo
import gymnasium as gym
from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
import numpy as np
import matplotlib.pyplot as plt
import os, glob, wandb  # For Logging
import time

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

        # Try to fetch score from infos, if available
        infos = self.locals.get("infos", [])
        if isinstance(infos, list) and len(infos) > 0 and "score" in infos[0]:
            logs["train/score"] = infos[0]["score"]
            
        wandb.log({k: v for k, v in logs.items() if v is not None})
        return True

class ThroughputCallback(BaseCallback):
    def __init__(self, log_interval=10_000, wandb_on=True):
        super().__init__()
        self.log_interval = log_interval
        self.wandb_on = wandb_on
        self.start_time = None

    def _on_training_start(self):
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_interval == 0:
            elapsed = time.time() - self.start_time
            sps = self.num_timesteps / elapsed          # steps per second
            if self.wandb_on:
                wandb.log({"perf/steps_per_sec": sps}, step=self.num_timesteps)
            else:
                print(f"{self.num_timesteps:,} steps – {sps:.1f} steps/s")
        return True

class VecEnvEpisodeTrackerCallback(BaseCallback):
    def __init__(self, wandb_on=True, verbose=0):
        super().__init__(verbose)
        self.wandb_on = wandb_on
        self.episode_rewards = None
        self.episode_lengths = None
        self.episode_scores = None

    def _on_training_start(self) -> None:
        n_envs = self.training_env.num_envs
        self.episode_rewards = np.zeros(n_envs)
        self.episode_lengths = np.zeros(n_envs)
        self.episode_scores = np.zeros(n_envs)

    def _on_step(self) -> bool:
        dones = self.locals["dones"]
        rewards = self.locals["rewards"]
        infos = self.locals["infos"]

        self.episode_rewards += rewards
        self.episode_lengths += 1

        for i, done in enumerate(dones):
            if done:
                score = infos[i].get("score", 0)  # You must log this in env
                self.episode_scores[i] = score

                log_data = {
                    "train/episode_reward": self.episode_rewards[i],
                    "train/episode_length": self.episode_lengths[i],
                    "train/score": score,
                    "train/max_reward": np.max(self.episode_rewards),
                    "train/mean_reward": np.mean(self.episode_rewards),
                }

                if self.wandb_on:
                    wandb.log(log_data, step=self.num_timesteps)

                self.episode_rewards[i] = 0
                self.episode_lengths[i] = 0
                self.episode_scores[i] = 0
        return True

def make_eval_env() -> gym.Env:
    """Return a brand-new env that already renders to rgb_array."""
    return ResidualEnvWrapper(TaskEnv(render_mode="rgb_array"))

class WandbVideoCallback(BaseCallback):
    """
    Record one eval episode every `eval_freq` steps and log the video to wandb.
    A fresh copy of the env is used so training is not disturbed.
    """
    def __init__(
        self,
        eval_env,
        eval_freq: int = 20_000,
        video_length: int = 1_000,
        n_eval_episodes: int = 1,
        video_folder: str = "wandb_eval_videos",
        wandb_on: bool = True,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env                # should have render_mode="rgb_array"
        self.eval_freq = eval_freq
        self.video_length = video_length
        self.n_eval_episodes = n_eval_episodes
        self.video_folder = video_folder
        self.wandb_on = wandb_on
        os.makedirs(self.video_folder, exist_ok=True)

    def _on_step(self) -> bool:
        # run every eval_freq steps
        if self.n_calls % self.eval_freq == 0:
            if getattr(self.eval_env, "render_mode", None) is None:
                self.eval_env.render_mode = "rgb_array"
            # build a *new* env that is guaranteed to have render_mode set
            rec_env = RecordVideo(
                make_eval_env(),
                self.video_folder,
                episode_trigger=lambda _: True,
                name_prefix=f"step_{self.num_timesteps}",
                video_length=self.video_length,
            )

            # run one episode (no render on screen)
            obs, _ = rec_env.reset()
            done, ep_reward = False, 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, _, _ = rec_env.step(action)
                ep_reward += reward
            rec_env.close()

            # newest video file
            vid_path = max(
                glob.glob(os.path.join(self.video_folder, "*.mp4")),
                key=os.path.getctime,
            )

            # log to wandb
            if self.wandb_on:
                wandb.log(
                    {
                        "eval/video": wandb.Video(vid_path, fps=30, format="mp4"),
                        "eval/mean_reward": ep_reward,
                    },
                    step=self.num_timesteps,
                )
        return True

# Function to evaluate the agent and return the mean reward
def evaluate_agent(model, env, n_eval_episodes=5, render=False, wandb_on=False):
    rewards = []

    if render:
        video_folder = "eval_videos"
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
    # if render:
    #     env.close()  # Important for video saving
    plt.legend()
    plt.title("Relative Actions Over Time")
    plt.xlabel("Timesteps")
    plt.ylabel("Action Values")
    # Save plot to wandb if enabled
    if wandb_on:
        wandb.log({"eval/relative_actions": wandb.Image(plt)})
        plt.clf()  # Clear the plot for next use

    return sum(rewards) / len(rewards) if rewards else 0

def make_env_f(range_scale=0.05, render_mode="rgb_array"):
    # each call must create a *new* wrapped env
    def _thunk():
        base = TaskEnv(range_scale=range_scale, render_mode=render_mode)
        return ResidualEnvWrapper(base)     # or Aug_ResidualEnvWrapper(...)
    return _thunk