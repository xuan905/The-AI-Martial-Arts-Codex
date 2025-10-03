"""
rnn_basic_demo.py
建立基本 RNN，學習簡單序列模式
武俠比喻：練習心法基本功，感受敵人連貫招式
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

MODEL_PATH = "rnn_basic_model.keras"  # Keras 原生格式

# 1️⃣ 建立簡單序列資料
seq_length = 10
data = np.array([i for i in range(1000)])
X, y = [], []
for i in range(len(data) - seq_length):
    X.append(data[i:i+seq_length])
    y.append(data[i+seq_length])
X = np.array(X) / 10.0
y = np.array(y) / 10.0
X = X[..., np.newaxis]

print("序列資料準備完成，開始修煉基本心法。")

# 2️⃣ 載入或建立模型
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"已載入先前保存的模型：{MODEL_PATH}")
else:
    model = models.Sequential([
        layers.SimpleRNN(32, activation='tanh', input_shape=(seq_length,1)),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    print("基本 RNN 模型建立完成，開始心法修煉。")
    model.fit(X, y, epochs=5, batch_size=32, verbose=1)
    model.save(MODEL_PATH)
    print(f"模型訓練完成並保存：{MODEL_PATH}")

# 3️⃣ 示範預測
sample_input = X[:1]
pred = model.predict(sample_input)
print(f"示範序列預測：輸入={sample_input.flatten()}, 預測下一步={pred.flatten()[0]:.2f}")
