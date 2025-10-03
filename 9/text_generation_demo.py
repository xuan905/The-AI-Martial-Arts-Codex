"""
text_generation_demo.py
自訂 GPT2 生成文字應用 (純 PyTorch 安全版)
武俠比喻：創造新招式，練習江湖絕學
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "gpt2"
MODEL_DIR = "./saved_gpt2"

# ⚔️ Step 1: 載入或下載模型
if os.path.exists(MODEL_DIR):
    print("✅ GPT 絕學已刻入竹簡，直接調閱。")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
else:
    print("⚔️ 初入江湖，從 HuggingFace 下載 GPT 絕學...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    tokenizer.save_pretrained(MODEL_DIR)
    model.save_pretrained(MODEL_DIR)
    print("✅ 絕學心法已經刻入竹簡，日後可隨時取用。")

# 強制 CPU，避免 GPU/MPS 問題
device = torch.device("cpu")
model.to(device)
model.eval()

# ⚔️ Step 2: 江湖提示
prompt = "在武林中，每位俠客都必須修煉屬於自己的絕學。"
print("\n🧘‍♂️ 江湖提示：創造新招式，練習江湖絕學...\n")

# ⚔️ Step 3: 編碼輸入
inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)

# ⚔️ Step 4: 手動生成 (不用 pipeline，避免 bus error)
with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=True,   # 隨機取樣
        top_k=50,
        top_p=0.95,
        temperature=0.9,
        pad_token_id=tokenizer.eos_token_id
    )

# ⚔️ Step 5: 解碼文字
generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

print("📝 GPT 為你創造的新招式：\n")
print(generated_text)
