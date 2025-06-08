
import wandb # For Logging 
from datetime import datetime

from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
from learn.TD3_agent import TD3Agent  # Custom TD3 agent implementation

import os
from learn.utils import evaluate_agent

def main():
    # --- Hyperparameters ---
    TOTAL_TIMESTEPS = 10000
    LEARNING_RATE = 1e-3
    MODEL_NAME = "TD3" # or "SAC" or "DDPG"
    BUFFER_SIZE = 1_000_000
    BATCH_SIZE = 256
    TAU = 0.005
    GAMMA = 0.99

    # --- WandB setup ---
    wandb_on = False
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
    render_mode = None  # 'human' for human rendering or 'rgb_array' for video recording or 'none' for no rendering
    env = TaskEnv(render_mode=render_mode)
    env = ResidualEnvWrapper(env)

    # --- Initialize the agent ---
    agent = TD3Agent(obs_dim=146*4, act_dim=env.action_space.shape[0], act_limit=1.0)
    
    obs, _ = env.reset()
    episode_reward = 0
    episode_rewards = []
    episode_lengths = []

    for step in range(TOTAL_TIMESTEPS):
        action = agent.select_action(obs)
        next_obs, reward, done, _, _ = env.step(action)
        agent.store(obs, action, reward, next_obs, float(done))
        agent.train_step(global_step=step)

        episode_reward += reward
        obs = next_obs

        if done:
            episode_rewards.append(episode_reward)
            episode_lengths.append(step)
            wandb.log({
                "episode/reward": episode_reward,
                "episode/length": step,
            }, step=step)

            obs, _ = env.reset()
            
    # === Format output path ===
    date_str = datetime.now().strftime("%Y%m%d")
    save_dir = f"residual_policy/{MODEL_NAME}"
    os.makedirs(save_dir, exist_ok=True)

    ep_rew_mean = sum(episode_rewards) / len(episode_rewards) if episode_rewards else 0.0
    filename = f"{MODEL_NAME}_rew{ep_rew_mean:.2f}_{date_str}.zip"
    save_path = os.path.join(save_dir, filename)

    # === Save model ===
    #model.save(save_path)
    print(f"✅ Model saved at: {save_path}")
    wandb.finish()


if __name__ == "__main__":
    main()
