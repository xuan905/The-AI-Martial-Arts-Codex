# stacking_demo.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

print("⚔️ 弟子研習 Stacking 心法，融合群雄之力...")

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

MODEL_PATH = "stacking_model.pkl"
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("📜 已載入先前 Stacking 模型，繼續練功...")
else:
    estimators = [
        ('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
        ('gb', GradientBoostingClassifier(n_estimators=10, random_state=42))
    ]
    model = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    print("✅ Stacking 模型訓練完成，絕學刻入竹簡。")

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"⚡ Stacking 模型測試準確率：{acc:.4f}")
