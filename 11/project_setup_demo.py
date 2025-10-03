# project_setup_demo.py
import os
import pandas as pd
import numpy as np

print("⚔️ 江湖堂口建立中，弟子準備修煉心法...")

# 建立專案資料夾
os.makedirs("my_martial_arts_project", exist_ok=True)

# 建立虛擬弟子資料 (50 位)
np.random.seed(42)
df = pd.DataFrame({
    "Name": [f"弟子{i+1}" for i in range(50)],
    "Skill_Level": np.random.randint(1, 101, size=50),
    "Age": np.random.randint(15, 40, size=50),
    "Stamina": np.random.randint(50, 101, size=50)
})

# 保存虛擬資料
df.to_csv("my_martial_arts_project/disciples.csv", index=False)

print("✅ 門派堂口建立完成，弟子資料已生成並保存。")
print(df.head())
