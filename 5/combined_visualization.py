"""
江湖比喻：綜觀江湖全局，掌握戰略布局
功能：降維 + 聚類，可視化江湖弟子分布
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# ---------------------------
# 江湖弟子資料
# ---------------------------
data = load_iris()
X = data.data
y = data.target
names = data.target_names

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# PCA 降維
# ---------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# ---------------------------
# KMeans 聚類
# ---------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X_scaled)

# ---------------------------
# 繪製群雄分布
# ---------------------------
plt.figure(figsize=(8,6))
for i in range(3):
    plt.scatter(X_pca[labels==i,0], X_pca[labels==i,1], label=f"門派 {i+1}")
plt.title("江湖群雄綜合分布圖")
plt.xlabel("主成分 1")
plt.ylabel("主成分 2")
plt.legend()
plt.show()
