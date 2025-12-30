---
library_name: custom
tags:
- reinforcement-learning
- dueling-dqn
- cartpole-v2
- from-scratch
model-index:
- name: dueling-dqn-cartpole
  results:
  - task:
      type: reinforcement-learning
      name: reinforcement-learning
    dataset:
      name: CartPole-v2
      type: CartPole-v2
    metrics:
    - type: mean_reward
      value: 500.0
      name: mean_reward
---

# Dueling DQN Agent for CartPole-v2

This repository contains a **Dueling Deep Q-Network (Dueling DQN)** agent trained on the `CartPole-v2` environment. This model was implemented from scratch using PyTorch as part of an RL competition.

## 🚀 Performance
The agent is trained to balance the pole by applying forces to the cart. 

* **Algorithm:** Dueling DQN (Separates State-Value and Advantage functions)
* **Average Reward (100 episodes):** 500.0 (Solved)
* **Implementation:** From scratch (no high-level RL libraries)



## 🛠️ Hyperparameters
```json
{
  "learning_rate": 1e-3,
  "gamma": 0.99,
  "epsilon_start": 1.0,
  "epsilon_final": 0.0001,
  "epsilon_decay_rate": 0.001,
  "buffer_size": 10000,
  "batch_size": 64,
  "target_update_freq": 0.005
}