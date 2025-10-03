"""
feature_engineering.py
特徵工程範例：特徵選擇、特徵縮放、One-Hot 編碼、標籤編碼
武俠比喻：提煉內功精華，提升戰力
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder, LabelEncoder

# ---------------------------
# 江湖秘笈：生成模擬弟子資料
# ---------------------------
np.random.seed(42)

disciples = pd.DataFrame({
    "InnerPower": np.random.randint(50, 101, 100),
    "Agility": np.random.randint(30, 91, 100),
    "FistSkill": np.random.randint(20, 101, 100),
    "SwordSkill": np.random.randint(25, 101, 100),
    "Strategy": np.random.randint(10, 101, 100),
    "Sect": np.random.choice(["Shaolin", "Wudang", "Emei", "Kunlun"], 100)
})

print("=== 原始弟子資料前五行 ===")
print(disciples.head(), "\n")

# ---------------------------
# 特徵選擇：挑選核心戰力屬性
# ---------------------------
# 去掉策略屬性作為示範
selected_features = ["InnerPower", "Agility", "FistSkill", "SwordSkill"]
X = disciples[selected_features]
print("=== 選擇核心戰力屬性 ===")
print(X.head(), "\n")

# ---------------------------
# 特徵縮放：內功精華統一修煉
# ---------------------------
# Min-Max Scaling
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
print("=== Min-Max 縮放後屬性 ===")
print(X_scaled.head(), "\n")

# 標準化
std_scaler = StandardScaler()
X_standard = pd.DataFrame(std_scaler.fit_transform(X), columns=X.columns)
print("=== 標準化後屬性 ===")
print(X_standard.head(), "\n")

# ---------------------------
# One-Hot 編碼：門派屬性轉換
# ---------------------------
ohe = OneHotEncoder(sparse_output=False)
sect_encoded = ohe.fit_transform(disciples[["Sect"]])
sect_df = pd.DataFrame(sect_encoded, columns=ohe.get_feature_names_out(["Sect"]))
print("=== One-Hot 編碼後門派屬性 ===")
print(sect_df.head(), "\n")

# ---------------------------
# 標籤編碼：將門派標籤轉數值
# ---------------------------
le = LabelEncoder()
disciples["Sect_Label"] = le.fit_transform(disciples["Sect"])
print("=== 標籤編碼後門派屬性 ===")
print(disciples[["Sect", "Sect_Label"]].head(), "\n")

# ---------------------------
# 綜合戰力計算示範
# ---------------------------
disciples["TotalPower"] = (
    X_scaled["InnerPower"] * 0.3 +
    X_scaled["Agility"] * 0.2 +
    X_scaled["FistSkill"] * 0.25 +
    X_scaled["SwordSkill"] * 0.25
)

print("=== 綜合戰力 (提煉內功精華) ===")
print(disciples[["InnerPower","Agility","FistSkill","SwordSkill","TotalPower"]].head(), "\n")

print("✅ 弟子內功已提煉完成，戰力提升，準備迎戰江湖高手！")
