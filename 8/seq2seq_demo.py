"""
seq2seq_demo.py
序列生成示範
武俠比喻：推演敵人下一步行動，模擬招式序列
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

MODEL_PATH = "seq2seq_model.keras"

# 1️⃣ 模擬簡單文字序列
text = "ABCDEFGHIJ" * 100
chars = sorted(list(set(text)))
char2idx = {c:i for i,c in enumerate(chars)}
idx2char = {i:c for i,c in enumerate(chars)}

seq_length = 5
X, y = [], []
for i in range(len(text) - seq_length):
    X.append([char2idx[c] for c in text[i:i+seq_length]])
    y.append(char2idx[text[i+seq_length]])
X = np.array(X)
y = np.array(y)
X_onehot = tf.one_hot(X, depth=len(chars))

print("文字序列資料準備完成，開始練習序列生成心法。")

# 2️⃣ 載入或建立模型
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"已載入先前保存的模型：{MODEL_PATH}")
else:
    model = models.Sequential([
        layers.LSTM(64, input_shape=(seq_length,len(chars))),
        layers.Dense(len(chars), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
    print("Seq2Seq 模型建立完成，開始文字生成修煉。")
    model.fit(X_onehot, y, epochs=5, batch_size=32, verbose=1)
    model.save(MODEL_PATH)
    print(f"模型訓練完成並保存：{MODEL_PATH}")

# 3️⃣ 示範生成序列
start_seq = "ABCDE"
input_seq = [char2idx[c] for c in start_seq]
generated = start_seq
for _ in range(10):
    x_pred = tf.one_hot([input_seq[-seq_length:]], depth=len(chars))
    pred_idx = np.argmax(model.predict(x_pred, verbose=0))
    generated += idx2char[pred_idx]
    input_seq.append(pred_idx)

print(f"示範序列生成：{generated}")
