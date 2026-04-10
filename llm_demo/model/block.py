import torch
import torch.nn as nn
import numpy as np
from llm_demo.model.attention import softmax, GQA, ModelState


# x/sqrt(1/d*sum(x^2)+scale)*w
class RMSNorm(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.scale = 1e-6
        self.w = nn.Parameter(torch.ones(input_dim))

    def forward(self, x):
        rms = torch.sqrt(
            1 / x.shape[-1] * (x * x).sum(dim=-1, keepdim=True) + self.scale
        )
        return x / rms * self.w


# 细分颗粒度到token，记录同一个token在不同专家中的权重以及
# 每个token都要记录其对应的原始输入的位置，也就是batch和seq，为了后面moe计算完后复原
class Router(nn.Module):
    def __init__(self, input_dim, expert_nums, topk):
        super().__init__()
        self.linear = nn.Linear(input_dim, expert_nums)
        self.topk = topk
        self.expert_nums = expert_nums

    def forward(self, x):
        # x: [batch, seq, dim]
        logits = self.linear(x)  # [batch, seq, expert_nums]
        o = torch.softmax(logits, dim=-1)  # ✅ 明确 dim=-1
        # 在输入张量 o 的最后一维（dim=-1）上，取出最大的 k 个值，以及它们对应的位置编号。
        topk_weights, topk_indices = torch.topk(o, k=self.topk, dim=-1)
        # topk_weights: [batch, seq, topk]
        # topk_indices: [batch, seq, topk]

        batch_size, seq_len, _ = x.shape

        # dispatch[expert] = list of (batch_idx, seq_idx, weight)
        dispatch = [[] for _ in range(self.expert_nums)]

        for b in range(batch_size):
            for s in range(seq_len):
                for k in range(self.topk):
                    expert_id = topk_indices[b, s, k].item()
                    weight = topk_weights[b, s, k]
                    # 这里的s是记录当前token在整体s中的位置
                    dispatch[int(expert_id)].append((b, s, weight, x[b, s]))

        return dispatch, batch_size, seq_len


class FFN(nn.Module):
    def __init__(self, input_dim, hidden_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, out_dim)
        self.linear3 = nn.Linear(input_dim, hidden_dim)

    def swish(self, x):
        return x * torch.sigmoid(x)  # ✅ 更稳定的写法

    def forward(self, x):
        return self.linear2(self.swish(self.linear1(x)) * self.linear3(x))


class MOE(nn.Module):
    def __init__(self, input_dim, hidden_dim, out_dim, expert_nums, topk):
        super().__init__()
        self.router = Router(input_dim, expert_nums, topk)
        self.experts = nn.ModuleList(
            [FFN(input_dim, hidden_dim, out_dim) for _ in range(expert_nums)]
        )
        self.expert_nums = expert_nums

    def forward(self, x):
        # x: [batch, seq, dim]
        dispatch, batch_size, seq_len = self.router(x)

        y = torch.zeros(batch_size, seq_len, x.shape[-1], device=x.device)

        for expert_id, expert in enumerate(self.experts):
            items = dispatch[expert_id]
            if len(items) == 0:
                continue

            # ✅ 批量处理该 expert 的所有 token
            tokens = torch.stack([item[3] for item in items])  # [N, dim]
            out = expert(tokens)  # [N, out_dim]

            for i, (b, s, weight, _) in enumerate(items):
                y[b, s] += weight * out[i]  # ✅ 加权累加

        return y


class GPT_Block(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim_Q,
        hidden_dim_KV,
        ffn_hidden_dim,
        head_nums,
        kv_head_nums,
        expert_nums,
        topk,
        rope,
    ):
        super().__init__()
        self.statement = ModelState.Pretrain
        self.RMSNorm1 = RMSNorm(input_dim)
        self.RMSNorm2 = RMSNorm(input_dim)
        self.GQA = GQA(
            input_dim, hidden_dim_Q, hidden_dim_KV, head_nums, kv_head_nums, rope
        )
        self.MOE = MOE(input_dim, ffn_hidden_dim, input_dim, expert_nums, topk)

    def set_statement(self, state):
        self.statement = state
        self.GQA.set_statement(self.statement)

    def clean_kv_cache(self):
        self.GQA.clean_kv_cache()

    def forward(self, x):
        x_res1 = self.GQA(self.RMSNorm1(x))
        x_1 = x + x_res1
        x_rms = self.RMSNorm2(x_1)
        x_res2 = self.MOE(x_rms)
        y = x_1 + x_res2
        return y
