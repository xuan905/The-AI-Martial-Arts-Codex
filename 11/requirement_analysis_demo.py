# requirement_analysis_demo.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("🧐 弟子觀察江湖，分析心法需求...")

# 載入虛擬弟子資料
df = pd.read_csv("my_martial_arts_project/disciples.csv")

print("📜 前五位弟子資料：")
print(df.head())

# 分析弟子能力分布
plt.figure(figsize=(6,4))
sns.histplot(df['Skill_Level'], bins=10, kde=True)
plt.title("弟子武功等級分布")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x='Age', y='Skill_Level', size='Stamina', data=df)
plt.title("弟子年齡 vs 武功等級 (體力大小表示)")
plt.show()

print("✅ 江湖需求分析完成，弟子能力分布已掌握。")
