import gymnasium as gym
import numpy as np
from tqdm import tqdm
from agents.sarsa_agent import SarsaAgent

def train_sarsa(env_name, params, is_slippery=False):
    if env_name == "FrozenLake-v1":
        env = gym.make(env_name, is_slippery=is_slippery)
    else:
        env = gym.make(env_name)

    agent = SarsaAgent(
        learning_rate=params["learning_rate"],
        initial_epsilon=params["start_epsilon"],
        epsilon_decay=params["epsilon_decay"],
        final_epsilon=params["min_epsilon"],
        n_actions=env.action_space.n,
        discount_factor=params["discount_factor"]
    )

    rewards = []
    for _ in tqdm(range(params["n_episodes"]), desc="Treinando SARSA...", leave=False):
        obs, _ = env.reset()
        done = False
        ep_reward = 0
        action = agent.get_action(obs)
        while not done:
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_action = agent.get_action(next_obs)
            agent.update(obs, action, reward, terminated, next_obs, next_action)
            obs = next_obs
            action = next_action
            ep_reward += reward
        rewards.append(ep_reward)
        agent.decay_epsilon()
        
    env.close()
    return np.mean(rewards[-5000:])
