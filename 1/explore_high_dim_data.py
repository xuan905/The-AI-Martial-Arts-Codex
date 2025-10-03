"""
explore_high_dim_data.py
高維資料探索範例：使用 Pandas 與 Numpy 進行資料摘要、統計與觀察分布
武俠比喻：觀察各門派布陣，找出關鍵位置
"""

import pandas as pd
import numpy as np

# ---------------------------
# 江湖秘笈：生成模擬弟子資料
# ---------------------------
np.random.seed(42)

# 模擬 100 位弟子，每位弟子有 5 個屬性：內力、身法、拳法、劍法、策略
disciples = pd.DataFrame({
    "InnerPower": np.random.randint(50, 101, 100),
    "Agility": np.random.randint(30, 91, 100),
    "FistSkill": np.random.randint(20, 101, 100),
    "SwordSkill": np.random.randint(25, 101, 100),
    "Strategy": np.random.randint(10, 101, 100)
})

# ---------------------------
# 初探江湖：資料總覽
# ---------------------------
print("=== 弟子資料前五行 ===")
print(disciples.head(), "\n")

print("=== 資料統計摘要 ===")
print(disciples.describe(), "\n")

# ---------------------------
# 高維布陣觀察：計算相關性
# ---------------------------
print("=== 屬性相關矩陣 ===")
corr = disciples.corr()
print(corr, "\n")

# ---------------------------
# 江湖分布小技巧：分組觀察
# ---------------------------
# 將弟子內力分級
bins = [0, 60, 75, 90, 100]
labels = ["初入江湖", "小有名氣", "高手在民間", "一代宗師"]
disciples["Rank"] = pd.cut(disciples["InnerPower"], bins=bins, labels=labels)

# 程式特色與武俠比喻

# 資料生成：模擬弟子屬性，就像江湖各門派弟子陣容。

# 資料總覽：觀察資料頭尾與統計摘要，如觀察門派陣型。

# 相關性矩陣：找出內功與拳法、劍法、策略的相互關聯，就像分析武學相輔相成的技巧。

# 分級觀察：將弟子內力分級，掌握江湖高手分布。

# 簡單視覺化：用柱狀圖呈現弟子內力分布，直觀掌握江湖勢力。

print("=== 各等級弟子人數 ===")
print(disciples["Rank"].value_counts(), "\n")

# ---------------------------
# 江湖地圖：簡單分布視覺化
# ---------------------------
try:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set(style="whitegrid")
    plt.figure(figsize=(10,6))
    sns.histplot(disciples["InnerPower"], bins=10, kde=True, color="gold")
    plt.title("弟子內力分布圖 - 觀察各門派布陣", fontsize=16)
    plt.xlabel("內力")
    plt.ylabel("弟子人數")
    plt.show()

except ImportError:
    print("若要繪圖，請安裝 matplotlib 與 seaborn 套件")
