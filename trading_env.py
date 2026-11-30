import numpy as np
import gymnasium as gym
from gymnasium import spaces


class TradingEnv(gym.Env):
    """A simple stock trading simulator for reinforcement learning."""

    def __init__(self, prices, window=10, transaction_cost=0.001):
        super().__init__()
        self.prices = np.asarray(prices, dtype=np.float32)
        self.window = window
        self.transaction_cost = transaction_cost

        # Daily return: how much the price changed from one day to the next
        self.returns = np.diff(self.prices) / self.prices[:-1]

        # Actions: 0 = hold cash, 1 = own the stock
        self.action_space = spaces.Discrete(2)

        # Observation: the last `window` daily returns, plus our current position
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(window + 1,), dtype=np.float32
        )

    def _get_obs(self):
        past_returns = self.returns[self.t - self.window:self.t]
        return np.append(past_returns, self.position).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.window      # start after enough history exists
        self.position = 0         # start holding cash
        return self._get_obs(), {}

    def step(self, action):
        # Reward: today's price change if we own the stock, minus a fee if we switched
        changed = action != self.position
        reward = self.returns[self.t] * action
        if changed:
            reward -= self.transaction_cost

        self.position = int(action)
        self.t += 1

        terminated = self.t >= len(self.returns)
        return self._get_obs(), float(reward), terminated, False, {}