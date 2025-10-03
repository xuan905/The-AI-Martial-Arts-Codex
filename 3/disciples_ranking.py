"""
英雄排名圖：觀察江湖高手實力
條形圖與排序練習
"""

import matplotlib.pyplot as plt

# 英雄及實力值
heroes = ["凌雲子", "夜寒影", "青蘿劍", "白羽子"]
power = [85, 92, 78, 88]

# 排序
sorted_indices = sorted(range(len(power)), key=lambda i: power[i], reverse=True)
heroes_sorted = [heroes[i] for i in sorted_indices]
power_sorted = [power[i] for i in sorted_indices]

plt.figure(figsize=(8,5))
plt.barh(heroes_sorted, power_sorted, color="skyblue")
plt.xlabel("內力值")
plt.title("江湖英雄實力排名")
plt.gca().invert_yaxis()  # 最大值在上方
plt.show()
