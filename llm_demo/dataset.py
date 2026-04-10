import torch
from torch.utils.data import Dataset
import tiktoken
from datasets import load_dataset


class TextDataset(Dataset):
    def __init__(self, seq_len, split="train"):
        self.seq_len = seq_len

        # 直接从 huggingface 加载
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

        # 把所有文字拼成一个大字符串
        # 注意这里要过滤掉空行
        text = "".join(item["text"] for item in dataset[split] if item["text"].strip())

        # encode
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.enc.n_vocab
        token_ids = self.enc.encode(text)
        self.data = torch.tensor(token_ids, dtype=torch.long)

    def __len__(self):
        token_len = self.data.shape[0]
        windows_count = (token_len - 1) - self.seq_len + 1
        return windows_count

    def __getitem__(self, idx):
        input = self.data[idx : idx + self.seq_len]
        label = self.data[idx + 1 : idx + 1 + self.seq_len]
        return input, label


# dataset = TextDataset(seq_len=128)
# print(f"数据集大小: {len(dataset)}")

# input, label = dataset[0]
# print(f"input shape: {input.shape}")
# print(f"label shape: {label.shape}")

# # 验证 label 确实是 input 向右移一位
# print(f"input 前5个token: {input[:5]}")
# print(f"label 前5个token: {label[:5]}")
# print(f"input 第2到6个token: {input[1:6]}")  # 应该和 label 前5个一模一样

# output = dataset.enc.decode(input[:128].tolist())
# print(output)
