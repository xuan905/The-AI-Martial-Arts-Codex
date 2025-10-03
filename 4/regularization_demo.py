from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# 取得資料
housing = fetch_california_housing()
X, y = housing.data, housing.target

# 分割訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 特徵標準化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 正則化模型示範（Ridge Regression）
model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

# 預測與評估
y_pred = model.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))
