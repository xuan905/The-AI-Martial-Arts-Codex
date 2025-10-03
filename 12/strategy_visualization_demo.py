# strategy_visualization_demo.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("🧘‍♂️ 群雄策略展示，江湖智慧可視化...")

# 虛擬模型準確率數據
models = ['Bagging','Boosting','Stacking']
accuracies = np.random.rand(3)*0.5 + 0.5  # 0.5~1.0

plt.figure(figsize=(6,4))
plt.bar(models, accuracies, color=['blue','green','red'])
plt.ylim(0,1)
plt.title("江湖群雄策略準確率")
plt.ylabel("Accuracy")
plt.show()

print("✅ 群雄策略可視化完成，弟子智慧盡顯江湖。")
