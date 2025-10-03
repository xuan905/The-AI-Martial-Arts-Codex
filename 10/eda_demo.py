# eda_demo.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

print("⚔️ 江湖探子出發，踏查戰場...")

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

print("📜 數據前五行：")
print(df.head())

print("\n📊 數據基本資訊：")
print(df.info())

print("\n📈 生還比例：")
print(df['Survived'].value_counts(normalize=True))

# 繪製生還者 vs 性別
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("男女生還率")
plt.show()

print("✅ 探子回報完畢，戰場地圖繪製完成。")
