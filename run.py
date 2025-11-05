# run.py（已修改）
import torch
from mamba_core import MambaModel
from transformers import AutoTokenizer

# print("正在构建极简 Mamba 模型（纯本地，无下载）...")

# 先加载分词器
tokenizer = AutoTokenizer.from_pretrained('EleutherAI/gpt-neox-20b')
print("tokenizer vocab_size:", tokenizer.vocab_size)

# 用 tokenizer 的 vocab_size 创建模型，避免 embedding 越界
model = MambaModel(vocab_size=tokenizer.vocab_size, d_model=256, n_layer=4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"模型已加载到: {device}")

# 生成函数（简单采样）
def generate(prompt, max_new_tokens=30):
    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    input_ids = inputs.input_ids  # shape (1, L)

    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(input_ids)  # (1, L, V)
            probs = torch.softmax(logits[0, -1], dim=-1)
            next_token = torch.multinomial(probs, 1)
            # next_token is shape (1,), make it (1,1) then cat
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)

    return tokenizer.decode(input_ids[0], skip_special_tokens=True)

# 测试 prompts
prompts = [
    "Mamba is a new",
    "今天天气真",
    "AI 的未来是",
    "我最喜欢的动物是"
]

print("\n" + "="*50)
print("极简 Mamba 文本续写实验（1650 Ti GPU）")
print("="*50)

for p in prompts:
    result = generate(p)
    print(f"输入: {p}")
    print(f"续写: {result}")
    print("-" * 30)
