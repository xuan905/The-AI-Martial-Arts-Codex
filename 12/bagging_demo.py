# bagging_demo.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

print("⚔️ 群雄初現，弟子開始練習 Bagging 絕學...")

# 建立虛擬資料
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

MODEL_PATH = "bagging_model.pkl"
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("📜 已載入先前 Bagging 模型，繼續練功...")
else:
    # 新版 scikit-learn 需要使用 estimator 參數
    model = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    print("✅ Bagging 模型訓練完成，絕學刻入竹簡。")

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"⚡ Bagging 模型測試準確率：{acc:.4f}")
