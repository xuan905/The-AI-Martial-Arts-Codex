"""
reward_shaping_demo.py
設計多目標 reward，提升策略複雜度
武俠比喻：俠客既要保護村民，又要擊退敵人，修煉全方位武學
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

# 多目標 reward 設計
def shaped_reward(state, reward):
    """
    俠客多目標：保護村民、擊退敵人
    假設：
    - state 5: 陷阱（敵人）
    - state 7: 村民（要保護）
    - state 15: 目標格
    """
    if state == 5:       # 遭遇敵人
        return reward - 0.5
    elif state == 7:     # 保護村民
        return reward + 0.3
    elif state == 15:    # 到達終點
        return reward + 1
    else:                # 普通格子
        return reward + 0.05

# 訓練迴圈
for ep in range(episodes):
    state, _ = env.reset()
    done = False
    step_count = 0
    total_reward = 0

    print(f"\n=== Episode {ep+1} 開始 ===")
    while not done:
        # 選擇動作
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        reward = shaped_reward(next_state, reward)

        # Q-Learning 更新
        q_table[state, action] += alpha * (
            reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
        )

        state = next_state
        step_count += 1
        total_reward += reward

        # Print 每步狀態
        print(f"Step {step_count}: state={state}, action={action}, reward={reward}")

    print(f"Episode {ep+1} 完成, total reward={total_reward}, steps={step_count}")

print("\n多目標 Reward 訓練完成 — 俠客已修煉全方位武學")
