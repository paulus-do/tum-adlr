
import wandb # For Logging 
from datetime import datetime

from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
from learn.residual_policy import ResidualAgent
from stable_baselines3 import TD3, SAC, DDPG
from learn.TD3_agent import TD3Agent  # Custom TD3 agent implementation
import glfw

import os
from learn.utils import evaluate_agent, CustomWandbCallback

def main():
    # --- Hyperparameters ---
    TOTAL_TIMESTEPS = 100000
    LEARNING_RATE = 1e-3
    MODEL_NAME = "TD3" # or "SAC" or "DDPG"
    BUFFER_SIZE = 1_000
    BATCH_SIZE = 256
    TAU = 0.005
    GAMMA = 0.99

    # --- WandB setup ---
    wandb_on = True
    if wandb_on:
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
    env = TaskEnv()
    wrapped_env = ResidualEnvWrapper(env)

    # --- Initialize the agent ---
    if MODEL_NAME == "SAC":
        model = SAC(
            "MlpPolicy",
            wrapped_env,
            verbose=1,
            learning_rate=LEARNING_RATE,
            buffer_size=BUFFER_SIZE,
            batch_size=BATCH_SIZE,
            tau=TAU,
            gamma=GAMMA,
            tensorboard_log="./logs",  # synced automatically
        )
    elif MODEL_NAME == "DDPG":
        model = DDPG(
            "MlpPolicy",
            wrapped_env,
            verbose=1,
            learning_rate=LEARNING_RATE,
            buffer_size=BUFFER_SIZE,
            batch_size=BATCH_SIZE,
            tau=TAU,
            gamma=GAMMA,
            tensorboard_log="./logs",  # synced automatically
        )
    else:
        # Default to TD3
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
        callback=CustomWandbCallback() if wandb_on else None,
    )

    # === Evaluate the trained model to get mean reward ===
    render_mode = "human"  # Set render mode for evaluation
    render = True  # Set to True if you want to visualize the evaluation
    env = TaskEnv(render_mode=render_mode)
    wrapped_env = ResidualEnvWrapper(env)
    ep_rew_mean = evaluate_agent(model, wrapped_env, n_eval_episodes=1, render=render, wandb_on=wandb_on)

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
    '''