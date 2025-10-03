"""
江湖比喻：提煉內力精髓，觀察江湖分布
功能：使用 PCA 將高維資料降維至 2D，並繪製群雄分布圖
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ---------------------------
# 模擬江湖弟子資料
# ---------------------------
data = load_iris()
X = data.data
y = data.target
names = data.target_names

# ---------------------------
# 江湖內力淨化：資料標準化
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 提煉內力精華：PCA 降維
# ---------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("[江湖情報] 主成分方差比:", pca.explained_variance_ratio_)

# ---------------------------
# 繪製群雄分布圖
# ---------------------------
plt.figure(figsize=(8,6))
for i, name in enumerate(names):
    plt.scatter(X_pca[y==i,0], X_pca[y==i,1], label=name)
plt.title("江湖群雄 PCA 分布圖")
plt.xlabel("主成分 1")
plt.ylabel("主成分 2")
plt.legend()
plt.show()
