"""
江湖地圖：繪製各門派弟子分布
Matplotlib 基本圖形練習
"""

import matplotlib.pyplot as plt
import numpy as np

# 假設江湖門派及弟子數
sects = ["天火門", "玄影閣", "雲霄派", "霜狼谷"]
disciples = [15, 20, 12, 18]

# 繪製柱狀圖
plt.figure(figsize=(8,5))
bars = plt.bar(sects, disciples, color=['red','blue','green','purple'])
plt.title("江湖門派弟子分布")
plt.xlabel("門派")
plt.ylabel("弟子人數")

# 加上數值標註
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.5, str(height),
             ha='center', va='bottom', fontsize=10)

plt.show()
