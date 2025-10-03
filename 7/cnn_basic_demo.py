"""
cnn_basic_demo.py
建立簡單 CNN 進行影像分類
武俠比喻：開始練習武眼基礎，觀察敵人動作
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

MODEL_PATH = "cnn_basic_model.h5"

# 1️⃣ 載入資料集 (MNIST)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train[..., np.newaxis] / 255.0
x_test = x_test[..., np.newaxis] / 255.0

print("資料集載入完成，準備練習武眼基礎。")

# 2️⃣ 如果模型已存在，直接載入
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"已載入先前保存的模型：{MODEL_PATH}")
else:
    # 3️⃣ 建立 CNN 模型
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # 4️⃣ 訓練模型
    model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.1, verbose=1)

    # 5️⃣ 保存模型
    model.save(MODEL_PATH)
    print(f"模型訓練完成並保存：{MODEL_PATH}")

# 6️⃣ 評估模型
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"測試準確率: {test_acc:.4f} — 武眼已能觀察敵人動作。")
