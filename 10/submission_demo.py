# submission_demo.py
import pandas as pd
import numpy as np

print("📜 準備提交江湖比武結果...")

# 建立虛擬測試資料 (10 筆)
np.random.seed(42)
test_df = pd.DataFrame({
    'PassengerId': np.arange(1001, 1011),
    'Pclass': np.random.choice([1, 2, 3], size=10),
    'Sex': np.random.choice([0, 1], size=10),  # 已編碼
    'Age': np.random.randint(1, 80, size=10),
    'SibSp': np.random.randint(0, 3, size=10),
    'Parch': np.random.randint(0, 3, size=10),
    'Fare': np.random.uniform(10, 100, size=10),
    'Embarked': np.random.choice([0, 1, 2], size=10)  # 已編碼
})

# 假設已訓練好模型 (隨機生成預測)
np.random.seed(42)
predictions = np.random.choice([0, 1], size=len(test_df))

# 建立 submission DataFrame
submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': predictions
})

# 顯示提交結果
print(submission)

# 儲存成 CSV
submission.to_csv("submission.csv", index=False)
print("✅ 提交竹簡已生成，江湖比武結果準備完畢。")
