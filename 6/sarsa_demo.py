"""
sarsa_demo.py
使用 SARSA 演算法進行試煉
武俠比喻：更穩健的修行，考慮下一步招式的影響
"""

import gymnasium as gym
import numpy as np

# 建立 FrozenLake 環境（4x4）
env = gym.make("FrozenLake-v1", is_slippery=False)
q_table = np.zeros((env.observation_space.n, env.action_space.n))

# 超參數
alpha, gamma = 0.8, 0.95
epsilon = 0.5
episodes = 5000

# reward shaping
def shaped_reward(state, reward):
    if state == 5:       # 陷阱
        return reward - 0.1
    elif state == 15:    # 目標格
        return reward + 1
    else:
        return reward + 0.05

# 訓練迴圈
for ep in range(episodes):
    state, _ = env.reset()
    # 初始動作
    if np.random.rand() < epsilon:
        action = env.action_space.sample()
    else:
        action = np.argmax(q_table[state])

    done = False
    step_count = 0
    total_reward = 0

    print(f"\n=== Episode {ep+1} 開始 ===")
    while not done:
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        reward = shaped_reward(next_state, reward)

        # 選擇下一步動作
        if np.random.rand() < epsilon:
            next_action = env.action_space.sample()
        else:
            next_action = np.argmax(q_table[next_state])

        # SARSA 更新公式
        q_table[state, action] += alpha * (
            reward + gamma * q_table[next_state, next_action] - q_table[state, action]
        )

        state, action = next_state, next_action
        step_count += 1
        total_reward += reward

        # Print 每步狀態
        print(f"Step {step_count}: state={state}, action={action}, reward={reward}")

    print(f"Episode {ep+1} 完成, total reward={total_reward}, steps={step_count}")

print("\nSARSA 訓練完成 — 俠客穩健修行，考慮每一步招式的影響")
