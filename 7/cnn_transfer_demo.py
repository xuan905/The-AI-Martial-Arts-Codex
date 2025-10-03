"""
cnn_transfer_demo.py
使用預訓練模型進行遷移學習
武俠比喻：向前輩高手取經，快速提升武功

🔹 功能與武俠解讀

預訓練模型 MobileNetV2 → 向前輩高手取經，快速提升武功。

凍結卷積層權重 → 保留前輩智慧，只學新環境特徵。

微調頂層 Dense 層 → 對 MNIST 敵招特化學習。

可視化與 print → 每步都清楚了解武功成長過程。

"""

"""
cnn_transfer_demo.py
使用預訓練模型進行遷移學習
武俠比喻：向前輩高手取經，快速提升武功

🔹 使用方法

第一次執行 → 模型會訓練並自動保存到 cnn_transfer_model.h5。

之後執行 → 程式自動載入模型，不再重新訓練。

適用所有第 7 章 CNN 範例 → 只要加上 MODEL_PATH 與 os.path.exists 判斷即可。
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

MODEL_PATH = "cnn_transfer_model.h5"

# 1️⃣ 載入資料集 (MNIST)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = np.stack([x_train]*3, axis=-1).astype('float32') / 255.0
x_test = np.stack([x_test]*3, axis=-1).astype('float32') / 255.0
x_train = tf.image.resize(x_train, [96,96]).numpy()
x_test = tf.image.resize(x_test, [96,96]).numpy()

print("資料集載入完成，準備向前輩高手取經。")

# 2️⃣ 如果模型已存在，直接載入
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"已載入先前保存的模型：{MODEL_PATH}")
else:
    # 3️⃣ 載入預訓練模型（不包含頂層）
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(96,96,3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # 凍結預訓練權重

    # 4️⃣ 建立微調模型
    inputs = layers.Input(shape=(96,96,3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(10, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("模型建立完成，開始向前輩高手取經。")

    # 5️⃣ 訓練模型 (少量 epochs 示範)
    history = model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.1, verbose=1)

    # 6️⃣ 保存模型
    model.save(MODEL_PATH)
    print(f"模型訓練完成並保存：{MODEL_PATH}")

# 7️⃣ 評估模型
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"測試準確率: {test_acc:.4f} — 武者已能辨識敵人行蹤。")

# 8️⃣ 示範單筆預測
sample_idx = 0
sample_image = x_test[sample_idx:sample_idx+1]
pred = np.argmax(model.predict(sample_image))
print(f"示範敵人行蹤辨識：真實數字={y_test[sample_idx]}, 預測={pred}")

