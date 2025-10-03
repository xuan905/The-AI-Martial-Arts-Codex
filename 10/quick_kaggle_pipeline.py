# quick_kaggle_pipeline.py
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("⚔️ 初入江湖，開始 Kaggle 團隊策略修煉...")

# ----------------------------
# 1️⃣ EDA - 探查虛擬資料
# ----------------------------
print("\n🧭 生成虛擬資料集 (50 筆)...")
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

print("📜 數據前五行：")
print(df.head())

print("\n📊 數據基本資訊：")
print(df.info())

print("\n📈 生還比例：")
print(df['Survived'].value_counts(normalize=True))

# 繪製男女生還率
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("男女生還率")
plt.show()
print("✅ 探子回報完畢，戰場地圖繪製完成。")

# ----------------------------
# 2️⃣ 特徵工程
# ----------------------------
print("\n⚒️ 江湖工坊，開始打磨兵器...")
# 缺值處理 (示範流程)
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# 類別編碼
le_sex = LabelEncoder()
df['Sex'] = le_sex.fit_transform(df['Sex'])
le_embarked = LabelEncoder()
df['Embarked'] = le_embarked.fit_transform(df['Embarked'])

# 特徵 & 標籤
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']]
y = df['Survived']

# 訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✅ 特徵工程完成，兵器材料準備完畢。")

# ----------------------------
# 3️⃣ 模型訓練
# ----------------------------
print("\n🏹 武林比武，開始兵器試煉...")
clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"⚡ 武功練成，模型測試準確率（僅流程示範）：{acc:.4f}")
print("✅ 模型訓練完成，兵器已打磨完畢。")

# ----------------------------
# 4️⃣ 模擬提交
# ----------------------------
print("\n📜 準備提交江湖比武結果...")
test_df = pd.DataFrame({
    'PassengerId': np.arange(1001, 1011),
    'Pclass': np.random.choice([1, 2, 3], size=10),
    'Sex': np.random.choice([0, 1], size=10),  # 已編碼
    'Age': np.random.randint(1, 80, size=10),
    'SibSp': np.random.randint(0, 3, size=10),
    'Parch': np.random.randint(0, 3, size=10),
    'Fare': np.random.uniform(10, 100, size=10),
    'Embarked': np.random.choice([0, 1, 2], size=10)  # 已編碼
})

predictions = clf.predict(test_df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']])
submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': predictions
})

print(submission)
submission.to_csv("submission.csv", index=False)
print("✅ 提交竹簡已生成，江湖比武結果準備完畢。")
