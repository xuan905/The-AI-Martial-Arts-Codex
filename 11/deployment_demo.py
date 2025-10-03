# deployment_demo.py
import pandas as pd
import joblib

print("🧙‍♂️ 門派比武，展示弟子武學成果...")

# 載入模型與資料
df = pd.read_csv("my_martial_arts_project/disciples.csv")
model = joblib.load("my_martial_arts_project/skill_model.pkl")

# 模擬輸入新弟子
new_disciples = pd.DataFrame({
    "Name": ["新弟子1","新弟子2","新弟子3"],
    "Age": [20, 25, 18],
    "Stamina": [80, 90, 75]
})

# 預測武功等級
new_disciples['Predicted_Skill'] = model.predict(new_disciples[['Age','Stamina']])

print("📜 新弟子武功預測：")
print(new_disciples)

print("✅ 門派比武展示完成，弟子成果已呈現江湖。")
