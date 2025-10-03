"""
模型調參：微調招式細節
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

param_grid = {
    'n_estimators': [10, 50, 100],
    'max_depth': [None, 3, 5],
    'min_samples_split': [2, 5]
}

clf = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3)
clf.fit(X, y)
print("最佳參數：", clf.best_params_)
print("最佳交叉驗證得分：", clf.best_score_)
