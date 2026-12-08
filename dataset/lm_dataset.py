import torch
from datasets import load_dataset
from torch.utils.data import Dataset


class PretrainDataset(Dataset):
    """预训练数据集：读取 JSONL 文本，编码并截断或补齐为定长序列。"""

    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset("json", data_files=data_path, split="train")  # 读取 JSONL 文件中的全部样本

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        tokens = self.tokenizer(
            str(sample["text"]),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True,
        ).input_ids  # 预留首尾 2 个位置给开始和结束标记
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]  # 首尾拼接 BOS(1) 与 EOS(2)
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))  # 末尾用 PAD(0) 补齐至 max_length
        input_ids = torch.tensor(input_ids, dtype=torch.long)  # 词嵌入与交叉熵要求 64 位长整型
        labels = input_ids.clone()  # 复制独立副本，避免修改时污染 input_ids
        labels[input_ids == self.tokenizer.pad_token_id] = -100  # 填充位置设为 -100，在交叉熵损失中被忽略
        return input_ids, labels
