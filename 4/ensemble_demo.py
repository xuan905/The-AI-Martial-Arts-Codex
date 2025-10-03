"""
集成策略：連環招示範
"""

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import cross_val_score

iris = load_iris()
X, y = iris.data, iris.target

clf1 = RandomForestClassifier(n_estimators=50, random_state=42)
clf2 = GradientBoostingClassifier(n_estimators=50, random_state=42)

ensemble = VotingClassifier(estimators=[('rf', clf1), ('gb', clf2)], voting='soft')
scores = cross_val_score(ensemble, X, y, cv=5)
print("集成模型交叉驗證得分：", scores)
print("平均得分：", scores.mean())
