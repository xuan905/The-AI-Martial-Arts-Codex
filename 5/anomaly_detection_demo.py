"""
江湖比喻：發現旁門左道弟子與異常高手
功能：Isolation Forest、LOF 異常檢測
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# ---------------------------
# 江湖弟子資料
# ---------------------------
data = load_iris()
X = data.data
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# Isolation Forest 偵測異常
# ---------------------------
iso = IsolationForest(contamination=0.1, random_state=42)
labels_iso = iso.fit_predict(X_scaled)
# -1 代表異常
outliers_iso = X_scaled[labels_iso==-1]

# ---------------------------
# Local Outlier Factor 偵測異常
# ---------------------------
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
labels_lof = lof.fit_predict(X_scaled)
outliers_lof = X_scaled[labels_lof==-1]

# ---------------------------
# 繪製異常分布
# ---------------------------
plt.scatter(X_scaled[:,0], X_scaled[:,1], c='blue', label='普通弟子')
plt.scatter(outliers_iso[:,0], outliers_iso[:,1], c='red', marker='x', label='異常弟子 (IsolationForest)')
plt.scatter(outliers_lof[:,0], outliers_lof[:,1], c='green', marker='^', label='異常弟子 (LOF)')
plt.title("江湖異常弟子偵測")
plt.legend()
plt.show()
