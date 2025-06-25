from stable_baselines3.common.callbacks import BaseCallback
from gymnasium.wrappers import RecordVideo
import gymnasium as gym
from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
import numpy as np
import matplotlib.pyplot as plt
import os, glob, wandb  # For Logging

'''class CameraWrapper(gym.Wrapper):
    """
    Replaces env.render('rgb_array') by an off-screen render from a nicer camera.
    Works with MuJoCo v2+ (camera_name *or* camera_id).
    """
    def __init__(
        self,
        env: gym.Env,
        camera_name: str = "side",   # <-- pick the best-looking camera here
        width: int = 640,
        height: int = 480,
    ):
        super().__init__(env)
        self.camera_name = camera_name
        self.width = width
        self.height = height

    # ---------- the only method we override ----------
    def render(self, mode="rgb_array", **kwargs):
        if mode != "rgb_array":
            # fallback to the original render for 'human' etc.
            return self.env.render(mode=mode, **kwargs)

        return self.env.sim.renderer.render_offscreen(
            width=self.width,
            height=self.height,
            camera_name=self.camera_name,
        ).copy()  # MuJoCo returns a reference; copy -> np.ndarray'''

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
