# model_training_demo.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("⚔️ 武林比武，開始兵器試煉...")

# 建立虛擬資料 (50 筆)
np.random.seed(42)
df = pd.DataFrame({
    'Survived': np.random.choice([0, 1], size=50),
    'Pclass': np.random.choice([1, 2, 3], size=50),
    'Sex': np.random.choice([0, 1], size=50),  # 已編碼
    'Age': np.random.randint(1, 80, size=50),
    'SibSp': np.random.randint(0, 3, size=50),
    'Parch': np.random.randint(0, 3, size=50),
    'Fare': np.random.uniform(10, 100, size=50),
    'Embarked': np.random.choice([0, 1, 2], size=50)  # 已編碼
})

# 特徵 & 標籤
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
y = df['Survived']

# 訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 建立模型
clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X_train, y_train)

# 預測
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"⚡ 武功練成，模型測試準確率（僅流程示範）：{acc:.4f}")
print("✅ 模型訓練完成，兵器已打磨完畢。")
