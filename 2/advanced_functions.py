"""
advanced_functions.py
高效函式練習
武俠比喻：招式套路精簡，內功運轉流暢
"""

# 定義普通招式
def strike(name, power=10):
    """招式攻擊力，預設 10"""
    print(f"{name} 發出一招，威力 {power}")

# 可變參數招式：連環招
def combo_attack(name, *powers):
    total = sum(powers)
    print(f"{name} 施展連環招，共 {len(powers)} 招，總威力 {total}")

# 關鍵字參數招式：針對不同門派使用不同內力
def sect_attack(name, **kwargs):
    for sect, power in kwargs.items():
        print(f"{name} 使用 {sect} 門派招式，威力 {power}")

# 實戰
strike("青雲子")
combo_attack("月影俠", 5, 15, 20)
sect_attack("雷霆尊", Shaolin=20, Wudang=25, Emei=18)
