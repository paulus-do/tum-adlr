from learn.task_env import TaskEnv  # or task_env_N_arm
# from learn.task_env_N_arm import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
from learn.residual_policy import ResidualAgent

def main():
    env = TaskEnv(render_mode=None)  # or TaskEnv(num_arms=2, ...)
    wrapped_env = ResidualEnvWrapper(env)

    agent = ResidualAgent(wrapped_env)
    agent.train(total_timesteps=500_000)
    agent.save("residual_policy.zip")

if __name__ == "__main__":
    main()
