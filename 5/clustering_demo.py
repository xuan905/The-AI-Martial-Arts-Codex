"""
江湖比喻：看門派弟子如何聚集與分佈
功能：演示 KMeans、階層聚類、DBSCAN 聚類方法
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
import seaborn as sns
import pandas as pd

# ---------------------------
# 江湖弟子資料
# ---------------------------
data = load_iris()
X = data.data
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# KMeans 聚類
# ---------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
labels_kmeans = kmeans.fit_predict(X_scaled)

# ---------------------------
# 階層聚類
# ---------------------------
agglo = AgglomerativeClustering(n_clusters=3)
labels_agglo = agglo.fit_predict(X_scaled)

# ---------------------------
# DBSCAN 聚類
# ---------------------------
dbscan = DBSCAN(eps=0.8, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

# ---------------------------
# 繪製群雄分布
# ---------------------------
fig, axes = plt.subplots(1,3, figsize=(18,5))
sns.scatterplot(x=X_scaled[:,0], y=X_scaled[:,1], hue=labels_kmeans, ax=axes[0], palette="deep")
axes[0].set_title("KMeans 江湖群雄分布")
sns.scatterplot(x=X_scaled[:,0], y=X_scaled[:,1], hue=labels_agglo, ax=axes[1], palette="deep")
axes[1].set_title("階層聚類 江湖群雄分布")
sns.scatterplot(x=X_scaled[:,0], y=X_scaled[:,1], hue=labels_dbscan, ax=axes[2], palette="deep")
axes[2].set_title("DBSCAN 江湖群雄分布")
plt.show()
