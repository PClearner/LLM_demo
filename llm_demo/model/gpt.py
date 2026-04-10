from llm_demo.model.block import GPT_Block, RMSNorm
import torch
import torch.nn as nn
from llm_demo.model.attention import ROPE, ModelState


class GPT(nn.Module):

    def __init__(
        self,
        block_layer_counts,
        vocab_size,
        input_dim,
        input_dim_Q,
        input_dim_KV,
        ffn_hidden_dim,
        head_nums,
        kv_head_nums,
        expert_nums,
        topk,
        maxsequence,
        base,
    ):
        super().__init__()
        self.statement = ModelState.Pretrain
        self.token_emb = nn.Embedding(vocab_size, input_dim)
        self.ROPE = ROPE(input_dim_Q, input_dim_KV, maxsequence, base)
        self.block_layers = nn.ModuleList(
            [
                GPT_Block(
                    input_dim,
                    input_dim_Q,
                    input_dim_KV,
                    ffn_hidden_dim,
                    head_nums,
                    kv_head_nums,
                    expert_nums,
                    topk,
                    self.ROPE,
                )
                for _ in range(block_layer_counts)
            ]
        )
        self.RMSnorm = RMSNorm(input_dim)
        self.Linear_output = nn.Linear(input_dim, vocab_size, bias=False)
        self.Linear_output.weight = self.token_emb.weight

    def set_statement(self, state):
        self.statement = state
        self.ROPE.set_statement(self.statement)
        for block_layer in self.block_layers:
            block_layer.set_statement(self.statement)

    def clean_kv_cache(self):
        for block_layer in self.block_layers:
            block_layer.clean_kv_cache()

    def set_offset(self, offset):
        self.ROPE.set_offset(offset)

    def forward(self, x):
        emb = self.token_emb(x)
        for block_layer in self.block_layers:
            emb = block_layer(emb)
        rms = self.RMSnorm(emb)
        y = self.Linear_output(rms)
        return y
