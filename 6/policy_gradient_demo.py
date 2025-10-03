"""
policy_gradient_demo.py
使用策略梯度（Policy Gradient）方法訓練
武俠比喻：用心領悟內功，直接學會策略選擇
"""

import gymnasium as gym
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# 建立環境
env = gym.make("CartPole-v1", render_mode=None)
num_actions = env.action_space.n
state_shape = env.observation_space.shape

# 建立策略網路
model = tf.keras.Sequential([
    layers.Dense(24, activation="relu", input_shape=state_shape),
    layers.Dense(24, activation="relu"),
    layers.Dense(num_actions, activation="softmax")
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

# 選擇行動
def select_action(state):
    state = np.expand_dims(state, axis=0)
    probs = model(state).numpy()[0]
    action = np.random.choice(len(probs), p=probs)
    return action, probs

# 訓練步驟
def train_step(states, actions, rewards):
    states = np.array(states, dtype=np.float32)
    actions = np.array(actions, dtype=np.int32)
    rewards = np.array(rewards, dtype=np.float32)

    # 將回合獎勵標準化
    discounted_rewards = (rewards - np.mean(rewards)) / (np.std(rewards) + 1e-9)

    with tf.GradientTape() as tape:
        logits = model(states)
        actions_tensor = tf.convert_to_tensor(actions)
        neg_log_prob = tf.keras.losses.sparse_categorical_crossentropy(actions_tensor, logits)
        loss = tf.reduce_mean(neg_log_prob * discounted_rewards)

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

# 訓練迴圈
episodes = 50  # 回合數少，方便觀察
for ep in range(episodes):
    state, _ = env.reset()
    done = False
    states, actions, rewards = [], [], []
    step_count = 0

    print(f"\n=== Episode {ep+1} 開始 ===")
    while not done:
        action, probs = select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # 記錄
        states.append(state)
        actions.append(action)
        rewards.append(reward)

        # Print 每步狀態與行動機率
        print(f"Step {step_count}: state={state}, action={action}, probs={probs}, reward={reward}")
        state = next_state
        step_count += 1

    train_step(states, actions, rewards)
    print(f"Episode {ep+1} 完成, total reward={sum(rewards)}, steps={step_count}")

print("\n策略梯度訓練完成 — 俠客已用心領悟內功，掌握策略選擇")
