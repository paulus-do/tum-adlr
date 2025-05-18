import numpy as np
from learn.task_env import TaskEnv
from learn.residual_env_wrapper import ResidualEnvWrapper
from learn.residual_policy import ResidualAgent

def evaluate(num_episodes=10):
    env = TaskEnv(render_mode="human")
    wrapped_env = ResidualEnvWrapper(env)
    agent = ResidualAgent(wrapped_env, model_path="residual_policy.zip")

    for ep in range(num_episodes):
        obs, _ = wrapped_env.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.predict(obs)
            obs, reward, done, _, _ = wrapped_env.step(action)
            total_reward += reward

        print(f"Episode {ep} total reward: {total_reward:.2f}")

if __name__ == "__main__":
    evaluate()
