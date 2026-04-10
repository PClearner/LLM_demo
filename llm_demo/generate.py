from llm_demo.model.gpt import GPT
import torch
import torch.nn
import torch.optim
import torch.nn.functional as F
from llm_demo.config import Config
import tiktoken
from llm_demo.model.attention import ModelState


class reference:
    def load_for_inference(self, path):
        checkpoint = torch.load(path, map_location=self.config.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        print(f"Model loaded for inference from {path}")

    def __init__(self, config_path: str, model=None, model_path: str = ""):
        self.offset: int = 0
        self.config = Config(config_path)
        self.tokenizer = tiktoken.get_encoding("gpt2")
        if self.config.model == "GPT":
            self.model = GPT(
                self.config.block_layer_counts,
                self.tokenizer.n_vocab,
                self.config.input_dim,
                self.config.input_dim_Q,
                self.config.input_dim_KV,
                self.config.ffn_hidden_dim,
                self.config.head_nums,
                self.config.kv_head_nums,
                self.config.expert_nums,
                self.config.topk,
                self.config.maxsequence,
                self.config.base,
            ).to(self.config.device)
        else:
            raise AttributeError(self.config.model)
        if model != None:
            self.model = model
        else:
            assert model_path != ""
            self.load_for_inference(model_path)
        self.outputs = []

    def top_p_sampling(self, logits, temperature=0.8, top_p=0.9):
        # 1. 用 temperature 缩放 logits
        logits = logits / temperature

        # 2. 转成概率分布
        probs = F.softmax(logits, dim=-1)

        # 3. 按概率从大到小排序
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)

        # 4. 计算累计概率
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # 5. 把累计概率超过 top_p 的部分过滤掉（保留第一个超过的）
        sorted_indices_to_remove = cumulative_probs - sorted_probs > top_p
        sorted_probs[sorted_indices_to_remove] = 0.0

        # 6. 重新归一化
        sorted_probs /= sorted_probs.sum()

        # 7. 从过滤后的分布里采样
        next_token = torch.multinomial(sorted_probs, num_samples=1)

        # 8. 映射回原始索引
        next_token = sorted_indices[next_token]

        return next_token

    def clean_kv_cache(self):
        self.model.clean_kv_cache()
        self.offset = 0

    # inputs [batch,seq] ,in reference, batch is 1
    def generate(self, inputs):
        # self.offset = self.offset + len(inputs) - 1
        prefill = self.tokenizer.encode(inputs)
        prefill = (
            torch.tensor(prefill, dtype=torch.long).to(self.config.device).unsqueeze(0)
        )
        self.offset = self.offset + prefill.shape[1] - 1
        self.model.eval()
        self.model.set_statement(ModelState.Prefill)

        with torch.no_grad():
            prefill_res = self.model(prefill)
            last_logits = prefill_res[0, -1, :]
            next_token = self.top_p_sampling(last_logits)

            self.model.set_statement(ModelState.Decode)
            self.outputs.append(next_token.item())
            max_new_tokens = 1024
            while (
                next_token != self.tokenizer.eot_token
                and len(self.outputs) <= max_new_tokens
            ):
                self.offset += 1
                self.model.set_offset(self.offset)
                decode = next_token.detach().long().to(self.config.device).unsqueeze(0)

                decode_res = self.model(decode)
                last_logits = decode_res[0, -1, :]
                next_token = self.top_p_sampling(last_logits)

                self.outputs.append(next_token.item())

        output_tokens = self.tokenizer.decode(self.outputs)

        self.outputs = []
        return output_tokens
