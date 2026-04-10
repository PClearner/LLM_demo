# llm-demo

从零手写的 GPT 风格语言模型 demo，用于学习 Transformer 推理流程。

## 特性

- **GQA**（Grouped Query Attention）：多头 Query、分组 KV，支持 KV Cache
- **RoPE**（Rotary Position Embedding）：旋转位置编码，支持 Prefill / Decode 两阶段位置偏移
- **MoE**（Mixture of Experts）：基于 Top-K Router 的混合专家 FFN
- **两阶段推理**：Prefill 构建 KV Cache，Decode 逐 token 自回归生成
- **Top-p 采样**：带 temperature 的 nucleus sampling

## 项目结构

```
llm_demo/
├── config.py        # JSON 配置读取
├── dataset.py       # 基于 wikitext-2 的滑动窗口 Dataset
├── train.py         # 预训练 Trainer
├── generate.py      # 推理接口
└── model/
    ├── attention.py # RoPE、GQA（含 KV Cache）
    ├── block.py     # RMSNorm、FFN、MoE、GPT_Block
    └── gpt.py       # GPT 顶层模型

config/
└── gpt_config.json  # 模型与训练超参

test/
├── generator_test.py              # 交互式推理测试
└── pretrain_and_generate_test.py  # 端到端：预训练 → 推理
```

## 安装

```bash
pip install -e .
```

依赖：`torch`、`tiktoken`、`datasets`

## 使用

### 配置

编辑 `config/gpt_config.json`：

```json
{
    "block_layer_counts": 2,
    "input_dim": 128,
    "input_dim_Q": 128,
    "input_dim_KV": 64,
    "head_nums": 4,
    "kv_head_nums": 2,
    "expert_nums": 1,
    "topk": 1,
    "maxsequence": 4096,
    "epochs": 2,
    "batch_size": 32,
    "lr": 3e-4,
    "device": "cuda"
}
```

### 端到端测试（预训练 + 推理）

```bash
python test/pretrain_and_generate_test.py
```

训练完成后自动加载模型跑推理，结果示例：

```
user:      The quick brown fox
assistant: jumped over the lazy dog ...
```

### 仅推理

需先完成预训练，模型权重保存在 `model_weight/gpt_model.pt`：

```bash
python test/generator_test.py
```

### 代码调用

```python
from llm_demo.train import pre_train
from llm_demo.generate import reference
from llm_demo.dataset import TextDataset
from torch.utils.data import DataLoader

# 训练
dataset = TextDataset(seq_len=512, split="train")
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
trainer = pre_train("config/gpt_config.json", dataset.vocab_size)
trainer.train(dataloader)

# 推理
gen = reference(config_path="config/gpt_config.json", model_path="model_weight/gpt_model.pt")
print(gen.generate("Once upon a time"))
gen.clean_kv_cache()  # 多轮对话时每次调用前重置
```

## 模型规模

默认配置约 **7M 参数**，适合单卡快速验证推理流程。
