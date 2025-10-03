"""
modular_skills.py
模組化程式練習
武俠比喻：各派秘籍分門別類，內功心法獨立修煉
"""

# 假設這是 skill_module.py 的內容
def fire_strike():
    return "火焰拳施展！威力 30"

def ice_spear():
    return "寒冰矛施展！威力 25"

# 匯入技能模組 (此檔案可直接作為示範)
if __name__ == "__main__":
    print("🔥", fire_strike())
    print("❄️", ice_spear())
