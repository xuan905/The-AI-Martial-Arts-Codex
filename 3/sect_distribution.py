"""
門派弟子統計分布：箱型圖與分佈圖
Seaborn 練習
"""

import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 模擬門派弟子內力
data = {
    "門派": ["天火門"]*15 + ["玄影閣"]*20 + ["雲霄派"]*12 + ["霜狼谷"]*18,
    "內力": np.concatenate([
        np.random.normal(70,5,15),
        np.random.normal(75,6,20),
        np.random.normal(68,4,12),
        np.random.normal(72,5,18)
    ])
}
df = pd.DataFrame(data)

plt.figure(figsize=(8,5))
sns.boxplot(x="門派", y="內力", data=df, palette="Set2")
plt.title("門派弟子內力分布")
plt.show()
