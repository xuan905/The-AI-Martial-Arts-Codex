"""
decorator_mastery.py
裝飾器練習
武俠比喻：給招式加附加內力效果
"""

import time

# 裝飾器：增加內力附加傷害
def power_boost(func):
    def wrapper(name, base_power):
        print(f"💨 {name} 準備加強招式")
        boosted = base_power * 1.5
        return func(name, boosted)
    return wrapper

@power_boost
def strike(name, power):
    print(f"{name} 發出強化招式，威力 {power}")

# 實戰
strike("張二", 20)
