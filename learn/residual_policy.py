from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv

class ResidualAgent:
    def __init__(self, env, model_path=None):
        self.env = DummyVecEnv([lambda: env])  # required by SB3
        if model_path:
            self.model = TD3.load(model_path, env=self.env)
        else:
            self.model = TD3("MlpPolicy", self.env, verbose=1)

    def train(self, total_timesteps=500_000):
        self.model.learn(total_timesteps=total_timesteps)

    def save(self, path="residual_policy.zip"):
        self.model.save(path)

    def load(self, path="residual_policy.zip"):
        self.model = TD3.load(path, env=self.env)

    def predict(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action
