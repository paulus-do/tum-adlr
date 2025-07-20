import optuna
import wandb
import torch
import pickle
import argparse
from datetime import datetime
from learn.task_env import TaskEnv
from learn.augmented_residual_env_wrapper import ResidualEnvWrapper as Aug_ResidualEnvWrapper
from learn.residual_env_wrapper import ResidualEnvWrapper
from stable_baselines3 import TD3, SAC, DDPG
from stable_baselines3.common.vec_env import SubprocVecEnv

import numpy as np
import random
from stable_baselines3.common.noise import NormalActionNoise
import glfw

from learn.utils import evaluate_agent, CustomWandbCallback, WandbVideoCallback, make_env_f, ThroughputCallback
import os

from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice,
    plot_parallel_coordinate,
    plot_contour
)


def train_with_params(learning_rate, batch_size, tau, gamma, total_timesteps, wandb_on, model_name="TD3", device="cuda",
                      buffer_size=1_000_000, augmented_env=False, vectorized_env=False, range_scale=0.01, stack_len=2):

    # Example replacements:
    LEARNING_RATE = learning_rate
    BATCH_SIZE = batch_size
    TAU = tau
    GAMMA = gamma
    TOTAL_TIMESTEPS = total_timesteps
    MODEL_NAME = model_name
    BUFFER_SIZE = buffer_size
    AUGMENTED_ENV = augmented_env
    VECTORIZED_ENV = vectorized_env
    RANGE_SCALE = range_scale
    STACK_LEN = stack_len

    print(f"Training with params: {MODEL_NAME}, LR: {LEARNING_RATE}, Batch Size: {BATCH_SIZE}, Tau: {TAU}, Gamma: {GAMMA}")
    print(f"Using device: {device}")

    # --- WandB setup ---
    if wandb_on:
        run_name = f"{MODEL_NAME}"
        if VECTORIZED_ENV:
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
            learning_rate=LEARNING_RATE,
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
        eval_env = Aug_ResidualEnvWrapper(TaskEnv(range_scale=RANGE_SCALE, render_mode="rgb_array"),
                                        stack_len=STACK_LEN)
    else:
        eval_env = ResidualEnvWrapper(TaskEnv(range_scale=RANGE_SCALE, render_mode="rgb_array"))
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
    callbacks = [ThroughputCallback(log_interval=20_000, wandb_on=wandb_on), CustomWandbCallback(), video_cb] if wandb_on else []
    
     # --- Train with WandB callback ---
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks)
    print("✅ Training completed.")

    # === Evaluate the trained model to get mean reward ===
    render_mode = "rgb_array"  # Set render mode for evaluation
    render = True  # Set to True if you want to visualize the evaluation
    env = TaskEnv(render_mode=render_mode)
    wrapped_env = ResidualEnvWrapper(env)
    ep_rew_mean = evaluate_agent(model, wrapped_env, n_eval_episodes=10, render=render, wandb_on=wandb_on)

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

    return ep_rew_mean

def objective(trial):
    learning_rate = trial.suggest_loguniform('learning_rate', 1e-5, 1e-3)
    batch_size = trial.suggest_categorical('batch_size', [256, 512, 1024])
    tau = trial.suggest_uniform('tau', 0.005, 0.02)
    gamma = trial.suggest_uniform('gamma', 0.95, 0.999)

    final_reward = train_with_params(
        learning_rate=learning_rate,
        batch_size=batch_size,
        tau=tau,
        gamma=gamma,
        total_timesteps= 300_000,  # Reduced for faster trials
        wandb_on=True,
        buffer_size=1_000_000,
        augmented_env=False,
        vectorized_env=False,
        range_scale=0.01,
        model_name="SAC",
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )

    return final_reward


if __name__ == "__main__":
    # Create the optuna_study directory if it doesn't exist
    os.makedirs("optuna_study", exist_ok=True)
    
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler())
    study.optimize(objective, n_trials=30)

    print("✅ Best trial:")
    print(study.best_trial)

    # Save best hyperparameters
    with open("optuna_study/best_hyperparameters.pkl", "wb") as f:
        pickle.dump(study.best_params, f)

    # Save study
    with open("optuna_study/optuna_study.pkl", "wb") as f:
        pickle.dump(study, f)

    study.trials_dataframe().to_csv("optuna_study/optuna_trials.csv")

    # Helper function to save plots
    def save_plot(plot_func, filename):
        fig = plot_func(study)
        fig.write_html(os.path.join("optuna_study", filename))
        print(f"✅ Saved {filename}")

    def save_plot_as_png(plot_func, filename):
        fig = plot_func(study)
        fig.write_image(filename)
        print(f"✅ Saved {filename}")

    # === Save all main Optuna plots ===

    save_plot_as_png(plot_optimization_history, "optuna_optimization_history.png")
    save_plot_as_png(plot_slice, "optuna_slice_plot.png")
    save_plot_as_png(plot_parallel_coordinate, "optuna_parallel_coordinate.png")
    save_plot_as_png(plot_contour, "optuna_contour_plot.png")

    save_plot(plot_optimization_history, "optuna_optimization_history.html")
    save_plot(plot_param_importances, "optuna_param_importances.html")
    save_plot(plot_slice, "optuna_slice_plot.html")
    save_plot(plot_parallel_coordinate, "optuna_parallel_coordinate.html")
    save_plot(plot_contour, "optuna_contour_plot.html")

    print("✅✅ All Optuna visualizations saved successfully in optuna_study folder.")
