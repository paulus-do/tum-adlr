from stable_baselines3.common.callbacks import BaseCallback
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
        }
        wandb.log({k: v for k, v in logs.items() if v is not None})
        return True
    
# Function to evaluate the agent and return the mean reward
def evaluate_agent(model, env, n_eval_episodes=5, render=False):
    rewards = []

    for _ in range(n_eval_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = env.step(action)
            total_reward += reward
            if render:
                env.render()

        rewards.append(total_reward)

    return sum(rewards) / len(rewards) if rewards else 0
