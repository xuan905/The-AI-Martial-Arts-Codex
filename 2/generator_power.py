"""
generator_power.py
生成器練習
武俠比喻：真氣運轉，按需聚氣，不浪費內力
"""

# 生成器：每次修煉產生一份內力
def inner_power_sequence(max_power=100, step=10):
    power = 0
    while power < max_power:
        power += step
        yield power  # 聚氣，按需提供內力

# 實戰
for qi in inner_power_sequence():
    print(f"內力聚氣至: {qi}")
