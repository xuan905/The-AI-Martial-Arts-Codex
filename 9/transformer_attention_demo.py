"""
transformer_attention_demo.py
觀察 Transformer 注意力分布
武俠比喻：心法精髓，全神貫注
"""

import os
import torch 
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = "./saved_distilbert_attention"

# ⚔️ Step 1: 載入或下載模型
if os.path.exists(MODEL_DIR):
    print("✅ Transformer 絕學已刻入竹簡，直接調閱。")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR, output_attentions=True)
else:
    print("⚔️ 初入江湖，從 HuggingFace 下載 Transformer，開始修煉...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_attentions=True)
    tokenizer.save_pretrained(MODEL_DIR)
    model.save_pretrained(MODEL_DIR)
    print("✅ 絕學心法已經刻入竹簡，日後可隨時取用。")

# ⚔️ Step 2: 準備輸入句子
sentence = "The warrior focuses all his energy on the final strike."
inputs = tokenizer(sentence, return_tensors="pt")

print("\n🧘‍♂️ 江湖提示：心法精髓，全神貫注，觀察注意力分布...")

# ⚔️ Step 3: 前向傳播，取得注意力
with torch.no_grad():
    outputs = model(**inputs)
    attentions = outputs.attentions  # list: 每層注意力

# ⚔️ Step 4: 選擇第一層第一頭注意力來觀察
attn = attentions[0][0][0].numpy()  # (seq_len, seq_len)

tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

plt.figure(figsize=(8, 6))
sns.heatmap(attn, xticklabels=tokens, yticklabels=tokens, cmap="viridis")
plt.title("🌀 Transformer 注意力分布 - 第一層第一頭")
plt.xlabel("Key Tokens")
plt.ylabel("Query Tokens")
plt.tight_layout()
plt.show()

print("✅ 注意力分布觀察完成 —— 如凝神靜氣，看透心法精髓！")
