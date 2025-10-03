"""
bert_demo.py
使用 BERT 掩碼填空，理解敵人意圖
武俠比喻：洞察敵人心法，預判招式
"""

import os
from transformers import AutoTokenizer, AutoModelForMaskedLM, pipeline

MODEL_NAME = "distilbert-base-uncased"   # 輕量版 BERT
MODEL_DIR = "./saved_distilbert"

# ⚔️ Step 1: 載入或下載模型
if os.path.exists(MODEL_DIR):
    print("✅ BERT 絕學已刻入竹簡，直接調閱。")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_DIR)
else:
    print("⚔️ 初入江湖，從 HuggingFace 下載 BERT，開始修煉...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(MODEL_DIR)
    model.save_pretrained(MODEL_DIR)
    print("✅ 絕學心法已經刻入竹簡，日後可隨時取用。")

# ⚔️ Step 2: 建立填空管線 (強制 CPU)
fill_mask = pipeline("fill-mask", model=model, tokenizer=tokenizer, device=-1)
print("Device set to use cpu")

# ⚔️ Step 3: 示範句子 (掩碼一個字詞)
sentence = "In the martial world, the warrior with the [MASK] sword always wins."

print("\n🧙‍♂️ 江湖提示：洞察敵人心法，預判招式...")
results = fill_mask(sentence, top_k=5)

# ⚔️ Step 4: 輸出結果
print("\n📜 BERT 掩碼填空結果：")
for i, r in enumerate(results, 1):
    print(f"{i}. {r['sequence']} (score={r['score']:.4f})")
