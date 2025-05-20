
import wandb # For Logging 
from datetime import datetime

from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
from learn.residual_policy import ResidualAgent
from stable_baselines3 import TD3, SAC, DDPG

import os
from learn.utils import evaluate_agent, CustomWandbCallback

def main():
    # --- Hyperparameters ---
    TOTAL_TIMESTEPS = 1_000
    LEARNING_RATE = 1e-3
    MODEL_NAME = "TD3"
    BUFFER_SIZE = 1_000_000
    BATCH_SIZE = 256
    TAU = 0.005
    GAMMA = 0.99

    # --- WandB setup ---
    run_name = f"{MODEL_NAME}_lr{LEARNING_RATE}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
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
        },
        sync_tensorboard=True,
        monitor_gym=True,
        save_code=True,
    )

    # --- Environment and model ---
    env = TaskEnv(render_mode=None)
    wrapped_env = ResidualEnvWrapper(env)

    model = TD3(
        "MlpPolicy",
        wrapped_env,
        verbose=1,
        learning_rate=LEARNING_RATE,
        tau=TAU,
        gamma=GAMMA,
        buffer_size=BUFFER_SIZE,
        batch_size=BATCH_SIZE,
        action_noise=None,  # Add action noise if needed
        tensorboard_log="./logs",  # synced automatically
    )

    # --- Train with WandB callback ---
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=CustomWandbCallback()
    )

    # === Evaluate the trained model to get mean reward ===
    ep_rew_mean = evaluate_agent(model, wrapped_env, n_eval_episodes=5, render=False)

    # === Format output path ===
    date_str = datetime.now().strftime("%Y%m%d")
    save_dir = f"residual_policy/{MODEL_NAME}"
    os.makedirs(save_dir, exist_ok=True)

    filename = f"{MODEL_NAME}_rew{ep_rew_mean:.2f}_{date_str}.zip"
    save_path = os.path.join(save_dir, filename)

    # === Save model ===
    model.save(save_path)
    print(f"✅ Model saved at: {save_path}")
    wandb.finish()


if __name__ == "__main__":
    main()
