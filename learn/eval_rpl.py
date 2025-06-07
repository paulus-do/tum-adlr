from learn.task_env import TaskEnv  # or task_env_N_arm
from learn.residual_env_wrapper import ResidualEnvWrapper
from stable_baselines3 import TD3

def evaluate(num_episodes=5, render=True):
    env = TaskEnv(render_mode="human")  # use "rgb_array" for saving frames
    wrapped_env = ResidualEnvWrapper(env)

    # Load the trained model
    policy_path = "residual_policy/TD3\TD3_rew0.00_20250521.zip"  # Adjust the path as needed

    model = TD3.load(policy_path)

    for ep in range(num_episodes):
        obs, _ = wrapped_env.reset()
        total_reward = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = wrapped_env.step(action)
            total_reward += reward

        print(f"Episode {ep + 1} | Total Reward: {total_reward:.2f}")

    wrapped_env.close()

def evaluate_ik_agent(num_episodes=5, render=True):
    env = TaskEnv(render_mode="human")  # use "rgb_array" for saving frames
    wrapped_env = ResidualEnvWrapper(env)

    # Load the trained model
    for ep in range(num_episodes):
        obs, _ = wrapped_env.reset()
        total_reward = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = wrapped_env.step(action)
            total_reward += reward

        print(f"Episode {ep + 1} | Total Reward: {total_reward:.2f}")

    wrapped_env.close()


if __name__ == "__main__":
    evaluate()
