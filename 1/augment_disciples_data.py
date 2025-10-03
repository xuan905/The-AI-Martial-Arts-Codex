"""
augment_disciples_data.py
資料增強與衍生特徵創建範例
武俠比喻：強化弟子功力，模擬不同招式
"""

import pandas as pd
import numpy as np

# ---------------------------
# 江湖秘笈：生成模擬弟子資料
# ---------------------------
np.random.seed(42)

disciples = pd.DataFrame({
    "InnerPower": np.random.randint(50, 101, 100),
    "Agility": np.random.randint(30, 91, 100),
    "FistSkill": np.random.randint(20, 101, 100),
    "SwordSkill": np.random.randint(25, 101, 100),
    "Strategy": np.random.randint(10, 101, 100)
})

print("=== 原始弟子資料前五行 ===")
print(disciples.head(), "\n")

# ---------------------------
# 資料增強：模擬不同弟子修煉狀態
# ---------------------------
# 加入隨機增強：模擬弟子短期訓練成果
augmented = disciples.copy()
augmented["InnerPower"] = np.clip(augmented["InnerPower"] + np.random.randint(-5, 6, len(augmented)), 0, 100)
augmented["Agility"] = np.clip(augmented["Agility"] + np.random.randint(-5, 6, len(augmented)), 0, 100)
augmented["FistSkill"] = np.clip(augmented["FistSkill"] + np.random.randint(-5, 6, len(augmented)), 0, 100)
augmented["SwordSkill"] = np.clip(augmented["SwordSkill"] + np.random.randint(-5, 6, len(augmented)), 0, 100)
augmented["Strategy"] = np.clip(augmented["Strategy"] + np.random.randint(-5, 6, len(augmented)), 0, 100)

print("=== 增強後弟子資料前五行 ===")
print(augmented.head(), "\n")

# ---------------------------
# 衍生特徵創建：綜合戰力指數
# ---------------------------
# 將內功、身法、拳法、劍法、策略綜合成總戰力
disciples["TotalPower"] = (
    disciples["InnerPower"] * 0.3 +
    disciples["Agility"] * 0.2 +
    disciples["FistSkill"] * 0.2 +
    disciples["SwordSkill"] * 0.2 +
    disciples["Strategy"] * 0.1
)

augmented["TotalPower"] = (
    augmented["InnerPower"] * 0.3 +
    augmented["Agility"] * 0.2 +
    augmented["FistSkill"] * 0.2 +
    augmented["SwordSkill"] * 0.2 +
    augmented["Strategy"] * 0.1
)

print("=== 原始與增強資料的總戰力對比 (前五行) ===")
comparison = pd.concat([disciples["TotalPower"], augmented["TotalPower"]], axis=1)
comparison.columns = ["OriginalPower", "AugmentedPower"]
print(comparison.head(), "\n")

# ---------------------------
# 江湖分布觀察：排名前十弟子
# ---------------------------
top10 = augmented.sort_values("TotalPower", ascending=False).head(10)
print("=== 增強後弟子總戰力前十名 ===")
print(top10, "\n")

print("✅ 弟子功力已增強完成，多種修煉狀態模擬完畢！")
