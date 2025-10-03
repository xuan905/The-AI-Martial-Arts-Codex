"""
交叉驗證演示：模擬招式效果驗證
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier

# 江湖弟子資料：Iris
iris = load_iris()
X, y = iris.data, iris.target

clf = RandomForestClassifier(n_estimators=50, random_state=42)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=kf)

print("交叉驗證各折得分:", scores)
print("平均得分:", scores.mean())
