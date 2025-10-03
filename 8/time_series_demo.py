"""
time_series_demo.py
時間序列預測與趨勢分析
武俠比喻：預測敵人行蹤或江湖事件發展
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

MODEL_PATH = "time_series_model.keras"

# 1️⃣ 模擬時間序列資料
t = np.linspace(0, 100, 2000)
data = np.sin(t) + 0.1*np.random.randn(len(t))
seq_length = 20
X, y = [], []
for i in range(len(data) - seq_length):
    X.append(data[i:i+seq_length])
    y.append(data[i+seq_length])
X = np.array(X)[..., np.newaxis]
y = np.array(y)

print("時間序列資料準備完成，開始修煉趨勢預測心法。")

# 2️⃣ 載入或建立模型
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"已載入先前保存的模型：{MODEL_PATH}")
else:
    model = models.Sequential([
        layers.LSTM(50, input_shape=(seq_length,1)),
        layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    print("時間序列 RNN 模型建立完成，開始心法修煉。")
    model.fit(X, y, epochs=5, batch_size=32, verbose=1)
    model.save(MODEL_PATH)
    print(f"模型訓練完成並保存：{MODEL_PATH}")

# 3️⃣ 示範預測
sample_input = X[:1]
pred = model.predict(sample_input)
print(f"示範時間序列預測：下一步={pred.flatten()[0]:.2f}")
