import torch
import gymnasium as gym
from model import DuelingDQN
from config import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = gym.make("CartPole-v1")
n_observations = env.observation_space.shape[0]
n_actions = env.action_space.n

policy_net = DuelingDQN(n_observations, n_actions).to(device)
policy_net.load_state_dict(torch.load("dueling_dqn_cartpole.pth", map_location=device))
policy_net.eval()

episodes = 100
total_rewards = []

print("Evaluating policy...")
for i in range(episodes):
    state, _ = env.reset()
    state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    episode_reward = 0
    done = False
    
    while not done:
        with torch.no_grad():
            action = policy_net(state).max(1)[1].view(1, 1)
        state, reward, terminated, truncated, _ = env.step(action.item())
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        episode_reward += reward
        done = terminated or truncated
    
    total_rewards.append(episode_reward)

avg_reward = sum(total_rewards) / episodes
print(f"Average reward over {episodes} episodes: {avg_reward:.2f}")
print(f"Max reward achieved: {max(total_rewards)}")