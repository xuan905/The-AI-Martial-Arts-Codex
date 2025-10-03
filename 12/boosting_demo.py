# boosting_demo.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

print("⚔️ 弟子修習 Boosting 絕學，步步提升...")

# 虛擬資料
np.random.seed(42)
df = pd.DataFrame({
    "Feature1": np.random.rand(100),
    "Feature2": np.random.rand(100),
    "Feature3": np.random.rand(100),
    "Label": np.random.randint(0,2,100)
})

X = df[['Feature1','Feature2','Feature3']]
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

MODEL_PATH = "boosting_model.pkl"
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("📜 已載入先前 Boosting 模型，繼續練功...")
else:
    model = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    print("✅ Boosting 模型訓練完成，絕學刻入竹簡。")

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"⚡ Boosting 模型測試準確率：{acc:.4f}")
