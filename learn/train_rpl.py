
import wandb # For Logging 
from datetime import datetime

from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
from learn.residual_policy import ResidualAgent
from stable_baselines3 import TD3

import os
from learn.utils import evaluate_agent, CustomWandbCallback

def main():
    # --- Hyperparameters ---
    total_timesteps = 5_000
    learning_rate = 1e-3
    model_name = "TD3"

    # --- WandB setup ---
    run_name = f"{model_name}_lr{learning_rate}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    wandb.init(
        project="Residual_Policy_Learning",
        entity="danivg",
        name=run_name,
        config={
            "total_timesteps": total_timesteps,
            "learning_rate": learning_rate,
            "model": model_name,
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
        learning_rate=learning_rate,
        tensorboard_log="./logs",  # synced automatically
    )

    # --- Train with WandB callback ---
    model.learn(
        total_timesteps=total_timesteps,
        callback=CustomWandbCallback()
    )

    # === Evaluate the trained model to get mean reward ===
    ep_rew_mean = evaluate_agent(model, wrapped_env, n_eval_episodes=5, render=False)

    # === Format output path ===
    date_str = datetime.now().strftime("%Y%m%d")
    save_dir = f"residual_policy/{model_name}"
    os.makedirs(save_dir, exist_ok=True)

    filename = f"{model_name}_rew{ep_rew_mean:.2f}_{date_str}.zip"
    save_path = os.path.join(save_dir, filename)

    # === Save model ===
    model.save(save_path)
    print(f"✅ Model saved at: {save_path}")
    wandb.finish()


if __name__ == "__main__":
    main()
