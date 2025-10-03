"""
cnn_feature_demo.py
可視化卷積層特徵圖
武俠比喻：看透敵人招式精華

自動保存模型 → 首次訓練完成後自動保存到 cnn_feature_model.h5

下次執行自動載入 → 避免每次重新訓練

保持卷積特徵圖可視化 → 洞察敵人招式精華

print 提示武俠修煉進度 → 每步都能清楚看到進度
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import os

MODEL_PATH = "cnn_feature_model.h5"

# 1️⃣ 載入資料集 (MNIST)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train[..., np.newaxis] / 255.0
x_test = x_test[..., np.newaxis] / 255.0

print("資料集載入完成，準備觀察敵人招式精華。")

# 2️⃣ 如果模型已存在，直接載入
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"已載入先前保存的模型：{MODEL_PATH}")
else:
    # 3️⃣ 建立 CNN 模型 (Functional API)
    inputs = layers.Input(shape=(28,28,1))
    x = layers.Conv2D(32, (3,3), activation='relu', name="conv1")(inputs)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(64, (3,3), activation='relu', name="conv2")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(10, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # 4️⃣ 訓練模型 (少量 epochs)
    model.fit(x_train, y_train, epochs=2, batch_size=64, validation_split=0.1, verbose=1)

    # 5️⃣ 保存模型
    model.save(MODEL_PATH)
    print(f"模型訓練完成並保存：{MODEL_PATH}")

print("模型準備完成，武眼已開始觀察敵人行蹤。")

# 6️⃣ 建立中間層輸出模型
layer_outputs = [layer.output for layer in model.layers if 'conv' in layer.name]
activation_model = models.Model(inputs=model.input, outputs=layer_outputs)

# 7️⃣ 選擇示範圖像
sample_image = x_test[0:1]

# 8️⃣ 取得卷積層輸出
activations = activation_model.predict(sample_image)

# 9️⃣ 可視化每個卷積層的特徵圖
for i, activation in enumerate(activations):
    num_features = activation.shape[-1]
    n_cols = 8
    n_rows = (num_features + n_cols - 1) // n_cols
    plt.figure(figsize=(n_cols*1.5, n_rows*1.5))
    for j in range(num_features):
        plt.subplot(n_rows, n_cols, j+1)
        plt.imshow(activation[0, :, :, j], cmap='viridis')
        plt.axis('off')
    plt.suptitle(f"卷積層 {i+1} 特徵圖")
    plt.show()

print("特徵圖可視化完成 — 武眼洞察敵人招式精華！")
