from llm_demo.model.gpt import GPT
import torch
import torch.nn
import torch.optim
from llm_demo.config import Config


class pre_train:
    def __init__(self, config_path, tokenizer_vocab_size):
        self.config = Config(config_path)
        self.tokenizer_vocab_size = tokenizer_vocab_size
        if self.config.model == "GPT":
            self.model = GPT(
                self.config.block_layer_counts,
                tokenizer_vocab_size,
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

        if self.config.loss_fn == "CrossEntropyLoss":
            self.loss_fn = torch.nn.CrossEntropyLoss()
        else:
            raise AttributeError(self.config.loss_fn)

        if self.config.optimizer == "Adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), lr=self.config.lr
            )
        elif self.config.optimizer == "SGD":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.config.lr)
        elif self.config.optimizer == "AdamW":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=self.config.lr
            )
        else:
            raise AttributeError(self.config.optimizer)

    def save_checkpoint(
        self,
        path,
        epoch,
    ):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.config.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Checkpoint loaded from {path}")
        return checkpoint["epoch"]

    def export(self, path):
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
            },
            path,
        )
        print(f"Model exported to {path}")

    def train(self, dataloader):
        start_epoch = 0

        if self.config.resume_path:
            start_epoch = self.load_checkpoint(self.config.resume_path)
        # for epoch in range(self.config.epochs):
        # for input_ids, labels in dataloader:
        for epoch in range(start_epoch, self.config.epochs):
            for step, (input_ids, labels) in enumerate(dataloader):
                input_ids = input_ids.to(self.config.device)
                labels = labels.to(self.config.device)
                y_pre = self.model(input_ids)

                loss = self.loss_fn(
                    y_pre.view(-1, self.tokenizer_vocab_size), labels.view(-1)
                )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                print(
                    f"Epoch {epoch + 1}/{self.config.epochs},step:{step} || Loss: {loss.item():.4f}"
                )
            self.save_checkpoint(
                f"{self.config.checkpoint_dir}/checkpoint_epoch{epoch}.pt",
                epoch + 1,
            )

        self.export(self.config.export_path)


# from dataset import TextDataset
# from torch.utils.data import DataLoader

# if __name__ == "__main__":
#     config = Config("config/gpt_config.json")

#     dataset = TextDataset(seq_len=config.seq_len, split="train")  # 用 seq_len
#     dataloader = DataLoader(
#         dataset, batch_size=config.batch_size, shuffle=True, num_workers=8
#     )

#     print("pre train init over")
#     trainer = pre_train(
#         "config/gpt_config.json",
#         dataset.vocab_size,
#     )
#     trainer.train(dataloader)
