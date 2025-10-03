# gpt_text_demo.py
# 第 9 章 練功實戰：GPT 文字生成
# 純 PyTorch + 禁用 MPS/GPU，保證 Mac 上穩定運行

import os
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# 🚫 禁用 TensorFlow
os.environ["TRANSFORMERS_NO_TF"] = "1"

# 🚫 禁用 MPS (Metal) & CUDA，確保純 CPU
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

MODEL_DIR = "saved_distilgpt2"

def load_or_init_model():
    if os.path.exists(MODEL_DIR):
        print("📂 已找到本地模型，從江湖藏經閣取出絕學心法...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32)
    else:
        print("⚔️ 初入江湖，從 HuggingFace 下載 distilgpt2，開始修煉...")
        tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
        model = AutoModelForCausalLM.from_pretrained("distilgpt2", torch_dtype=torch.float32)
        tokenizer.save_pretrained(MODEL_DIR)
        model.save_pretrained(MODEL_DIR)
        print("✅ 絕學心法已經刻入竹簡，日後可隨時取用。")
    return tokenizer, model

def main():
    tokenizer, model = load_or_init_model()

    # pipeline 強制用 CPU
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1
    )

    # 江湖試煉提示
    prompt = "在武林大會上，一位無名劍客緩緩拔劍，台下眾人屏息以待。"

    print("\n🧙‍♂️ 江湖提示：", prompt)
    print("⚡ 正在運轉心法，施展文字絕學...\n")

    outputs = generator(
        prompt,
        max_new_tokens=120,
        truncation=True,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.8
    )

    print("📜 生成結果：\n")
    print(outputs[0]["generated_text"])

if __name__ == "__main__":
    main()
