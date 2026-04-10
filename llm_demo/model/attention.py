import torch
import torch.nn as nn
from enum import Enum


class ModelState(Enum):
    Pretrain = 1
    Prefill = 2
    Decode = 3


# e^(x-x_max)/sum(e^(x-x_max))
class softmax(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_max = x.max(dim=-1, keepdim=True).values
        e = torch.exp(x - x_max)
        y = e / e.sum(dim=-1, keepdim=True)
        return y


class ROPE(nn.Module):
    cos_Q: torch.Tensor
    cos_KV: torch.Tensor
    sin_Q: torch.Tensor
    sin_KV: torch.Tensor

    def __init__(self, input_dim_Q, input_dim_KV, maxsequence, base):
        super().__init__()
        assert input_dim_Q >= input_dim_KV
        self.input_dim_Q = input_dim_Q
        self.input_dim_KV = input_dim_KV
        position = torch.arange(maxsequence)
        theta_Q = torch.pow(base, -torch.arange(input_dim_Q // 2) * 2 / input_dim_Q)
        theta_KV = torch.pow(base, -torch.arange(input_dim_KV // 2) * 2 / input_dim_KV)
        M_Q = torch.outer(position, theta_Q)
        M_KV = torch.outer(position, theta_KV)
        self.register_buffer("cos_Q", torch.cos(M_Q))
        self.register_buffer("sin_Q", torch.sin(M_Q))
        self.register_buffer("cos_KV", torch.cos(M_KV))
        self.register_buffer("sin_KV", torch.sin(M_KV))
        self.statement = ModelState.Pretrain
        self.offset: int

    def set_statement(self, state: ModelState):
        self.statement = state

    def set_offset(self, offset):
        self.offset = offset

    # prefill and decoder
    # x [batch,seq,dim//2,2]
    def forward(self, x, is_kv):
        seq_len = x.shape[1]
        batch = x.shape[0]
        dim = self.input_dim_KV if is_kv else self.input_dim_Q
        cos_table = self.cos_KV if is_kv else self.cos_Q
        sin_table = self.sin_KV if is_kv else self.sin_Q

        if (
            self.statement == ModelState.Pretrain
            or self.statement == ModelState.Prefill
        ):
            cos = cos_table[:seq_len]  # [seq_len, dim//2]
            sin = sin_table[:seq_len]
        elif self.statement == ModelState.Decode:
            assert self.offset > 0
            cos = cos_table[self.offset : self.offset + 1]  # [1, dim//2]
            sin = sin_table[self.offset : self.offset + 1]
        else:
            raise AttributeError(f"ROPE {self.statement} statement does not exist")

        x = x.reshape(batch, seq_len, dim // 2, 2)
        x0 = x[..., 0]
        x1 = x[..., 1]
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        y = torch.stack([y0, y1], dim=-1)
        return y.reshape(batch, seq_len, dim)


# bsd->bshd->bhsd->bshd->bsd
class GQA(nn.Module):
    def __init__(
        self, input_dim, hidden_dim_Q, hidden_dim_KV, head_nums, kv_head_nums, ROPE
    ):
        super().__init__()
        assert head_nums % kv_head_nums == 0
        self.head_nums = head_nums
        self.hidden_dim_Q = hidden_dim_Q
        self.hidden_dim_KV = hidden_dim_KV
        self.input_dim = input_dim
        self.kv_head_nums = kv_head_nums
        self.ROPE = ROPE
        self.Linear = nn.Linear(input_dim, hidden_dim_Q + hidden_dim_KV * 2)
        self.softmax = softmax()
        self.statement = ModelState.Pretrain
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None

    def set_statement(self, state: ModelState):
        self.statement = state

    def clean_kv_cache(self):
        self.k_cache = None
        self.v_cache = None

    def forward(self, x):
        batch = x.shape[0]
        seq_len = x.shape[1]

        lin_x = self.Linear(x)

        # bsd
        Q, K, V = lin_x.split(
            [self.hidden_dim_Q, self.hidden_dim_KV, self.hidden_dim_KV], dim=-1
        )

        Q_pe = self.ROPE(Q, False)
        K_pe = self.ROPE(K, True)
        V = V

        # bshd
        assert (self.hidden_dim_Q // self.head_nums) == (
            self.hidden_dim_KV // self.kv_head_nums
        )
        Q_pe = Q_pe.reshape(
            batch, seq_len, self.head_nums, self.hidden_dim_Q // self.head_nums
        )
        K_pe = K_pe.reshape(
            batch,
            seq_len,
            self.kv_head_nums,
            self.hidden_dim_KV // self.kv_head_nums,
        )
        V = V.reshape(
            batch,
            seq_len,
            self.kv_head_nums,
            self.hidden_dim_KV // self.kv_head_nums,
        )

        if self.statement == ModelState.Prefill:
            self.k_cache = K_pe
            self.v_cache = V
        elif self.statement == ModelState.Decode:
            assert self.k_cache is not None and self.v_cache is not None
            self.k_cache = torch.cat([self.k_cache, K_pe], dim=1)
            self.v_cache = torch.cat([self.v_cache, V], dim=1)
            K_pe = self.k_cache
            V = self.v_cache
        elif self.statement == ModelState.Pretrain:
            pass
        else:
            raise AttributeError(f"GQA 未知 statement: {self.statement}")

        repeat_size = self.head_nums // self.kv_head_nums
        K_pe = K_pe.repeat_interleave(repeat_size, dim=2)
        V = V.repeat_interleave(repeat_size, dim=2)

        # bhsd
        Q_pe = Q_pe.permute(0, 2, 1, 3)
        K_pe = K_pe.permute(0, 2, 1, 3)
        V = V.permute(0, 2, 1, 3)

        head_dim = self.hidden_dim_Q // self.head_nums
        S = Q_pe @ K_pe.transpose(-1, -2) / (head_dim**0.5)

        if (
            self.statement == ModelState.Prefill
            or self.statement == ModelState.Pretrain
        ):
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
            S = S.masked_fill(causal_mask == 0, float("-inf"))

        P = self.softmax(S)
        O = P @ V

        O = O.permute(0, 2, 1, 3)

        O = O.reshape(batch, seq_len, self.hidden_dim_Q)
        return O
