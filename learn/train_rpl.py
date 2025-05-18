
import wandb # For Logging 
from datetime import datetime

from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
from learn.residual_policy import ResidualAgent

from stable_baselines3 import TD3
from stable_baselines3.common.callbacks import BaseCallback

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

def main():
    # --- Hyperparameters ---
    total_timesteps = 1_000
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

    # --- Save final model manually ---
    model.save("residual_policy.zip")
    wandb.finish()


if __name__ == "__main__":
    main()
