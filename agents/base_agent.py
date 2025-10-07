import numpy as np
from collections import defaultdict

class BaseAgent:
    def __init__(
        self,
        learning_rate: float,
        initial_epsilon: float,
        epsilon_decay: float,
        final_epsilon: float,
        n_actions: int,
        discount_factor: float = 0.95,
    ):
        self.q_values = defaultdict(lambda: np.zeros(n_actions))
        self.n_actions = n_actions
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

    def get_action(self, obs: tuple) -> int:
        if np.random.random() < self.epsilon:
            return np.random.choice(self.n_actions)
        return int(np.argmax(self.q_values[obs]))

    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon * self.epsilon_decay)

    def update(self, *args, **kwargs):
        raise NotImplementedError
