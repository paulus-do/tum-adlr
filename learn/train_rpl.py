
import wandb # For Logging 
from datetime import datetime

import torch
import os
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
# os.environ["MUJOCO_GL"] = "osmesa"
# os.environ["PYOPENGL_PLATFORM"] = "osmesa"
import gymnasium as gym
from learn.task_env import TaskEnv
from learn.augmented_residual_env_wrapper import ResidualEnvWrapper as Aug_ResidualEnvWrapper
from learn.residual_env_wrapper import ResidualEnvWrapper
from stable_baselines3 import TD3, SAC, DDPG
from stable_baselines3.common.vec_env import SubprocVecEnv

import numpy as np
from stable_baselines3.common.noise import NormalActionNoise
import glfw

from learn.utils import evaluate_agent, CustomWandbCallback, WandbVideoCallback, make_env_f, ThroughputCallback, VecEnvEpisodeTrackerCallback
import argparse

def main():
    # Parsing the model name from command line arguments
    parser = argparse.ArgumentParser(description="Train a Residual Policy Learning model.")
    parser.add_argument("model_name", type=str, choices=["TD3", "SAC", "DDPG"], help="Model to train: TD3, SAC, or DDPG")
    parser.add_argument("--wandb_on", action="store_true", default=False, help="Enable WandB logging")
    parser.add_argument("--vec_env", action="store_true", default=False, help="Use vectorized environments for training")
    parser.add_argument("--cuda", action="store_true", default=False, help="Use CUDA if available")
    args = parser.parse_args()

    print(f"Training model: {args.model_name}, WandB logging: {args.wandb_on}, Vectorized env: {args.vec_env}, CUDA: {args.cuda}")

    # --- Hyperparameters ---
    TOTAL_TIMESTEPS = 10_000
    LEARNING_RATE = 1e-4
    MODEL_NAME = args.model_name #'TD3' or "SAC" or "DDPG"
    BUFFER_SIZE = 1_000_000
    BATCH_SIZE = 512
    TAU = 0.01
    GAMMA = 0.99
    RANGE_SCALE = 0.01  # Range scale for the environment

    # --- Environment settings ---
    AUGMENTED_ENV = True  # Set to True if using the augmented residual wrapper
    STACK_LEN = 2  # Number of frames to stack for the augmented environment
    VECTORIZED_ENV = args.vec_env  # Use vectorized environments for parallel training

    # --- Device setup ---
    if args.cuda:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cpu':
            raise ValueError("CUDA is not available, falling back to CPU.")
    else:
        device = 'cpu'
    print(f"Using device: {device}")

    # --- WandB setup ---
    wandb_on = args.wandb_on
    if wandb_on:
        run_name = f"{MODEL_NAME}"
        if args.vec_env:
            run_name += "_vec_env"
        run_name += f"_lr{LEARNING_RATE}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        wandb.init(
            project="Residual_Policy_Learning",
            entity="danivg",
            name=run_name,
            config={
                "total_timesteps": TOTAL_TIMESTEPS,
                "learning_rate": LEARNING_RATE,
                "model": MODEL_NAME,
                "buffer_size": BUFFER_SIZE,
                "batch_size": BATCH_SIZE,
                "tau": TAU,
                "gamma": GAMMA,
                "augmented_env": AUGMENTED_ENV,
                "vectorized_env": VECTORIZED_ENV,
                "device": device,
            },
            sync_tensorboard=True,
            monitor_gym=False,
            save_code=True,
        )

    # --- Environment and model ---
    if VECTORIZED_ENV:
        print("Using vectorized environment for training.")
        num_envs = 8
        wrapped_env = SubprocVecEnv([make_env_f(range_scale=RANGE_SCALE) for _ in range(num_envs)])

    else:
        print("Using single environment instance for training.")
        wrapped_env = ResidualEnvWrapper(TaskEnv(range_scale=RANGE_SCALE))
    
    # if AUGMENTED_ENV:
    #     # Use the augmented residual environment wrapper
    #     wrapped_env = Aug_ResidualEnvWrapper(env, stack_len=STACK_LEN)
    # else:
    #     wrapped_env = ResidualEnvWrapper(env)

    # --- Initialize the agent ---
    if MODEL_NAME == "SAC":
        model = SAC(
            "MlpPolicy",
            wrapped_env,
            device=device,
            ent_coef=0.05,  # Automatically adjust entropy coefficient
            verbose=1,
            learning_rate=LEARNING_RATE,
            buffer_size=BUFFER_SIZE,
            batch_size=BATCH_SIZE,
            tau=TAU,
            gamma=GAMMA,
            learning_starts=20_000,  # Start learning after N steps
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log="./logs",  # synced automatically
        )
    elif MODEL_NAME == "DDPG":
        model = DDPG(
            "MlpPolicy",
            wrapped_env,
            device=device,
            verbose=1,
            learning_rate=1e-3, #LEARNING_RATE, # DDPG has a different learning rate
            action_noise=NormalActionNoise(mean=np.zeros(wrapped_env.action_space.shape[0]), sigma=0.1 * np.ones(wrapped_env.action_space.shape[0])), # Add action noise for exploration
            buffer_size=BUFFER_SIZE,
            batch_size=BATCH_SIZE,
            tau=TAU,
            gamma=GAMMA,
            policy_kwargs=dict(net_arch=[400, 300]),
            tensorboard_log="./logs",  # synced automatically
        )
    else:
        # Default to TD3
        model = TD3(
            "MlpPolicy",
            wrapped_env,
            device=device,
            policy_delay=2,  # TD3 specific parameter
            verbose=1,
            learning_rate=LEARNING_RATE,
            tau=TAU,
            gamma=GAMMA,
            buffer_size=BUFFER_SIZE,
            batch_size=BATCH_SIZE,
            target_policy_noise=0.2,
            target_noise_clip=0.5,
            policy_kwargs=dict(net_arch=[400, 300]),
            tensorboard_log="./logs",  # synced automatically
        )

    # make a second env for evaluation, rgb_array mode for off-screen capture
    if AUGMENTED_ENV:
        eval_env = Aug_ResidualEnvWrapper(TaskEnv(render_mode="rgb_array"),
                                        stack_len=STACK_LEN)
    else:
        eval_env = ResidualEnvWrapper(TaskEnv(render_mode="rgb_array"))
    eval_env.render_mode = "rgb_array"  # Ensure render mode is set for video capture

    video_cb = WandbVideoCallback(
        eval_env=eval_env,
        eval_freq=100_000,        # record every eval_freq steps
        video_length=5_000,      # frames kept per clip
        wandb_on=wandb_on,
        video_folder=f"wandb_eval_videos/{MODEL_NAME}",
        n_eval_episodes=1,      # number of episodes to record
    )

    # if you also keep the metric callback:
    callbacks = [ThroughputCallback(log_interval=20_000, wandb_on=wandb_on), CustomWandbCallback(), VecEnvEpisodeTrackerCallback(wandb_on=wandb_on), video_cb] if wandb_on else []
    
     # --- Train with WandB callback ---
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks)
    print("✅ Training completed.")

    # === Evaluate the trained model to get mean reward ===
    render_mode = "rgb_array"  # Set render mode for evaluation
    render = True  # Set to True if you want to visualize the evaluation
    env = TaskEnv(render_mode=render_mode)
    wrapped_env = ResidualEnvWrapper(env)
    ep_rew_mean = evaluate_agent(model, wrapped_env, n_eval_episodes=5, render=render, wandb_on=wandb_on)

    # === Format output path ===
    date_str = datetime.now().strftime("%Y%m%d")
    save_dir = f"residual_policy/{MODEL_NAME}"
    os.makedirs(save_dir, exist_ok=True)

    filename = f"{MODEL_NAME}_rew{ep_rew_mean:.2f}_{date_str}.zip"
    save_path = os.path.join(save_dir, filename)

    # === Save model ===
    model.save(save_path)
    print(f"✅ Model saved at: {save_path}")
    if render:
        env.close()
    if glfw.get_current_context():
        glfw.terminate()
    wandb.finish()


if __name__ == "__main__":
    main()

    '''
    What learn() does in SB3
    learn() is the main training loop method of SB3 agents. When you call it, it:

    Starts or resumes training for a given number of timesteps (total_timesteps).

    Interacts with the environment by selecting actions, stepping the environment, collecting data (observations, rewards, done flags).

    Stores experience in a replay buffer.

    Samples batches from the replay buffer to update the model's policy and value networks.

    Logs training info (losses, rewards, etc.) to TensorBoard or callbacks like WandB.

    Handles episode resets automatically.

    Supports callbacks for custom logic during training (e.g., saving models, early stopping).

    Optionally does evaluation or monitoring if set.


    We agreed that the next step should be to try to improve our agent in the classical setting. 
    First things that we should test are:
    -including baseline action in state space of agent
    -stacking two state spaces of agent to get notion of movement/ situation 
    -increasing the range to +/- 5-10 %

    After we have found the “best” set up, we can then start changing the environment and see how our set up performs (I.e changing friction, cube size etc)

    More to do things:

    Install nvidia tesla driver
    Try using vectorized environments to speed up training.
    Include information about the target object in the state space of the agent.
    Add reward if the ik_policy is progressing in changing states.
    Fix the reward logging for parallel environments.
    implement optuna training for hyperparameter optimization.

    Finetune reward values with hyperparameter optimization.
    Try varying the range so that it is small at the beginning and then increases.
    Try reward number 6.

    Necessary exports in terminal:
    export MUJOCO_GL=egl
    export PYOPENGL_PLATFORM=egl

    or without GPU rendering:
    export MUJOCO_GL=osmesa
    export PYOPENGL_PLATFORM=osmesa
    '''