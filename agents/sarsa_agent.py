import numpy as np
from .base_agent import BaseAgent

class SarsaAgent(BaseAgent):
    def update(self, obs, action, reward, terminated, next_obs, next_action):
        future_q = (not terminated) * self.q_values[next_obs][next_action]
        td_error = reward + self.discount_factor * future_q - self.q_values[obs][action]
        self.q_values[obs][action] += self.learning_rate * td_error
