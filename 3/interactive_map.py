"""
互動江湖地圖：Plotly 練習
"""

import plotly.express as px
import pandas as pd
import numpy as np

# 模擬江湖門派位置及弟子數
data = {
    "門派": ["天火門","玄影閣","雲霄派","霜狼谷"],
    "弟子數": [15, 20, 12, 18],
    "x": [1, 4, 2, 3],
    "y": [3, 1, 5, 4]
}
df = pd.DataFrame(data)

fig = px.scatter(df, x="x", y="y", size="弟子數", color="門派",
                 hover_name="門派", size_max=40, title="互動江湖地圖")
fig.show()
