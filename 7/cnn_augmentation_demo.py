"""
cnn_augmentation_demo.py
使用資料增強提高模型魯棒性
武俠比喻：模擬不同江湖場景，應對變化
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os

MODEL_PATH = "cnn_augmentation_model.h5"

# 1️⃣ 載入資料集 (MNIST)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train[..., np.newaxis] / 255.0
x_test = x_test[..., np.newaxis] / 255.0

print("資料集載入完成，準備模擬不同江湖場景。")

# 2️⃣ 如果模型已存在，直接載入
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"已載入先前保存的模型：{MODEL_PATH}")
else:
    # 3️⃣ 手動切分訓練集與驗證集
    val_split = 0.1
    num_val = int(len(x_train) * val_split)
    x_val, y_val = x_train[:num_val], y_train[:num_val]
    x_train_partial, y_train_partial = x_train[num_val:], y_train[num_val:]

    # 4️⃣ 資料增強設定
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    datagen.fit(x_train_partial)
    print("資料增強器設定完成 — 武者開始模擬不同場景。")

    # 5️⃣ 建立 CNN 模型 (Functional API)
    inputs = layers.Input(shape=(28,28,1))
    x = layers.Conv2D(32, (3,3), activation='relu')(inputs)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(64, (3,3), activation='relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(10, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    print("CNN 模型建立完成，準備開始增強練功。")

    # 6️⃣ 使用資料增強訓練模型
    model.fit(
        datagen.flow(x_train_partial, y_train_partial, batch_size=64),
        epochs=3,
        validation_data=(x_val, y_val),
        verbose=1
    )

    # 7️⃣ 保存模型
    model.save(MODEL_PATH)
    print(f"模型訓練完成並保存：{MODEL_PATH}")

# 8️⃣ 評估模型
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"測試準確率: {test_acc:.4f} — 武者在各種江湖場景中仍能應對自如。")
