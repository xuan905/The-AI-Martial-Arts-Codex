"""
策略洞察分析：多圖表整合與趨勢分析
"""

import matplotlib.pyplot as plt
import numpy as np

sects = ["天火門", "玄影閣", "雲霄派", "霜狼谷"]
power_avg = [70, 75, 68, 72]
disciples = [15, 20, 12, 18]

fig, ax1 = plt.subplots(figsize=(8,5))

# 條形圖：弟子數
ax1.bar(sects, disciples, color="lightblue", label="弟子數")
ax1.set_ylabel("弟子數", color="blue")
ax1.tick_params(axis='y', labelcolor="blue")

# 折線圖：平均內力
ax2 = ax1.twinx()
ax2.plot(sects, power_avg, color="red", marker='o', label="平均內力")
ax2.set_ylabel("平均內力", color="red")
ax2.tick_params(axis='y', labelcolor="red")

plt.title("江湖策略洞察：門派弟子與戰力分析")
fig.tight_layout()
plt.show()
