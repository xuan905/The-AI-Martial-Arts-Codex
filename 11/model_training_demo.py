# model_training_demo.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import joblib
import os

print("⚒️ 弟子開始依照心法修煉武功...")

# 載入資料
df = pd.read_csv("my_martial_arts_project/disciples.csv")

# 特徵 & 標籤
X = df[['Age','Stamina']]
y = df['Skill_Level']

# 訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

MODEL_PATH = "my_martial_arts_project/skill_model.pkl"

# 如果模型已存在，直接載入
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("📜 已載入先前修煉完成的模型，繼續練功...")
else:
    model = LinearRegression()
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    print("✅ 模型訓練完成，武功心法已刻入竹簡。")

# 評估
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"⚡ 弟子試煉完成，測試集 MSE：{mse:.2f}")
