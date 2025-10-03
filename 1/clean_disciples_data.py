"""
clean_disciples_data.py
高維資料清理範例：處理缺失值、異常值、資料正規化
武俠比喻：弟子內功雜亂，需要淨化心法
"""

import pandas as pd
import numpy as np
# pip install scikit-learn
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ---------------------------
# 江湖秘笈：生成模擬弟子資料 (含缺失值與異常值)
# ---------------------------
np.random.seed(42)

disciples = pd.DataFrame({
    "InnerPower": np.random.randint(50, 101, 100).astype(float),
    "Agility": np.random.randint(30, 91, 100).astype(float),
    "FistSkill": np.random.randint(20, 101, 100).astype(float),
    "SwordSkill": np.random.randint(25, 101, 100).astype(float),
    "Strategy": np.random.randint(10, 101, 100).astype(float)
})

# 故意加入缺失值與異常值
disciples.loc[5, "InnerPower"] = np.nan
disciples.loc[10, "Agility"] = np.nan
disciples.loc[20, "FistSkill"] = 999  # 異常高
disciples.loc[30, "SwordSkill"] = -10  # 異常低

print("=== 原始弟子資料前五行 ===")
print(disciples.head(), "\n")

# ---------------------------
# 弟子內功淨化法：缺失值處理
# ---------------------------
# 使用屬性中位數填補缺失值
disciples.fillna(disciples.median(), inplace=True)
print("=== 缺失值處理後 ===")
print(disciples.head(), "\n")

# ---------------------------
# 異常值偵測與處理
# ---------------------------
# 簡單以統計範圍 (3倍標準差) 剔除異常
for col in disciples.columns:
    mean = disciples[col].mean()
    std = disciples[col].std()
    lower = mean - 3*std
    upper = mean + 3*std
    disciples[col] = np.where(disciples[col] < lower, lower, disciples[col])
    disciples[col] = np.where(disciples[col] > upper, upper, disciples[col])

print("=== 異常值處理後 ===")
print(disciples.head(), "\n")

# ---------------------------
# 資料正規化：內功心法統一修煉
# ---------------------------
# Min-Max Scaling
scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(disciples)
disciples_scaled = pd.DataFrame(scaled_values, columns=disciples.columns)

print("=== 正規化後弟子資料前五行 ===")
print(disciples_scaled.head(), "\n")

# ---------------------------
# 標準化：讓每位弟子實力均衡
# ---------------------------
std_scaler = StandardScaler()
standard_values = std_scaler.fit_transform(disciples)
disciples_standard = pd.DataFrame(standard_values, columns=disciples.columns)

print("=== 標準化後弟子資料前五行 ===")
print(disciples_standard.head(), "\n")

print("✅ 弟子內功已淨化完成，心法通暢，準備下一步修煉！")

# 程式特色與武俠比喻

# 缺失值處理：弟子內功雜亂，用中位數填補，就像淨化心法，讓弟子功力平衡。

# 異常值處理：剔除過高或過低的值，就像修正武功偏差，避免走火入魔。

# 正規化：將數值壓縮到 0~1 範圍，統一修煉標準，方便後續比較。

# 標準化：讓每位弟子屬性均衡，如同武林高手修煉平均真氣，實力平衡。