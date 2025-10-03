# feature_engineering_demo.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("⚒️ 江湖工坊開啟，開始打磨兵器...")

# 建立虛擬資料 (50 筆)
np.random.seed(42)
df = pd.DataFrame({
    'Survived': np.random.choice([0, 1], size=50),
    'Pclass': np.random.choice([1, 2, 3], size=50),
    'Sex': np.random.choice(['male', 'female'], size=50),
    'Age': np.random.randint(1, 80, size=50),
    'SibSp': np.random.randint(0, 3, size=50),
    'Parch': np.random.randint(0, 3, size=50),
    'Fare': np.random.uniform(10, 100, size=50),
    'Embarked': np.random.choice(['C', 'Q', 'S'], size=50)
})

# 缺值處理 (雖然虛擬資料無缺值，但流程保留)
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# 類別編碼
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

# 特徵 & 標籤
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
y = df['Survived']

# 訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 簡單模型
clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"⚡ 兵器試煉完成，模型準確率（僅參考流程）：{acc:.4f}")
