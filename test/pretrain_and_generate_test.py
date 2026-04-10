"""
端到端测试：预训练 → 推理
运行方式（从项目根目录）：
    python test/pretrain_and_generate_test.py
"""

import os
from torch.utils.data import DataLoader, Subset

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(project_root)

from llm_demo.train import pre_train
from llm_demo.dataset import TextDataset
from llm_demo.generate import reference
from llm_demo.config import Config

CONFIG_PATH = "config/gpt_config.json"
TRAIN_STEPS = 500  # 约 500 step 足够脱离复读，可按机器性能调整


def run_pretrain():
    print("=" * 50)
    print("阶段一：预训练")
    print("=" * 50)

    config = Config(CONFIG_PATH)
    dataset = TextDataset(seq_len=config.seq_len, split="train")
    subset = Subset(dataset, range(TRAIN_STEPS * config.batch_size))
    dataloader = DataLoader(
        subset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    trainer = pre_train(CONFIG_PATH, dataset.vocab_size)
    trainer.train(dataloader)


def run_generate():
    print()
    print("=" * 50)
    print("阶段二：推理")
    print("=" * 50)

    config = Config(CONFIG_PATH)
    gen = reference(config_path=CONFIG_PATH, model_path=config.export_path)

    test_prompts = [
        "The quick brown fox",
        "Once upon a time",
        "In the beginning",
    ]

    for prompt in test_prompts:
        gen.clean_kv_cache()
        output = gen.generate(prompt)
        print(f"\nuser:      {prompt}")
        print(f"assistant: {output}")


if __name__ == "__main__":
    run_pretrain()
    run_generate()
