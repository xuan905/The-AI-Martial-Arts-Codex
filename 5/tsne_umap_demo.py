"""
江湖比喻：探索江湖暗道與潛藏高手
功能：用 t-SNE 與 UMAP 將資料嵌入低維空間，觀察潛在模式
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
#pip install umap-learn
import umap

# ---------------------------
# 江湖弟子資料
# ---------------------------
data = load_iris()
X = data.data
y = data.target
names = data.target_names

# ---------------------------
# 內力淨化
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# t-SNE 降維
# ---------------------------
tsne = TSNE(n_components=2, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)

# ---------------------------
# UMAP 降維
# ---------------------------
reducer = umap.UMAP(random_state=42)
X_umap = reducer.fit_transform(X_scaled)

# ---------------------------
# 繪圖比較
# ---------------------------
fig, axes = plt.subplots(1,2, figsize=(14,6))
for i, name in enumerate(names):
    axes[0].scatter(X_tsne[y==i,0], X_tsne[y==i,1], label=name)
    axes[1].scatter(X_umap[y==i,0], X_umap[y==i,1], label=name)
axes[0].set_title("t-SNE 江湖暗道探索")
axes[1].set_title("UMAP 江湖暗道探索")
for ax in axes:
    ax.legend()
plt.show()
