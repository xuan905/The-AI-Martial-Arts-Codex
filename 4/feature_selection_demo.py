"""
特徵選擇：提煉招式精華
"""

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names

clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X, y)

# 依據特徵重要性挑選
importance = clf.feature_importances_
feat_imp = pd.Series(importance, index=feature_names).sort_values(ascending=False)
print("特徵重要性：")
print(feat_imp)
