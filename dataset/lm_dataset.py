import json
import os
import random

import torch
from datasets import Features, Value, load_dataset
from torch.utils.data import Dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def pre_processing_chat(conversations, add_system_ratio=0.2):
    """按概率为缺少 system 角色的对话注入通用系统提示词，保留含工具调用的数据不变。"""
    if any(conv.get("tools") for conv in conversations):
        return conversations

    system_prompts = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minimind，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minimind，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minimind, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minimind, a small but useful language model.",
    ]
    if conversations and conversations[0].get("role") != "system":
        if random.random() < add_system_ratio:
            return [{"role": "system", "content": random.choice(system_prompts)}] + conversations
    return conversations


def post_processing_chat(prompt_content, empty_think_ratio=0.2, remove_empty_think=None):
    """按概率移除无思考内容时模板生成的空思考块，使模型同时兼容直答与空壳思考格式。"""
    if "<think>\n\n</think>\n\n" in prompt_content:
        if remove_empty_think is None:
            remove_empty_think = random.random() > empty_think_ratio
        if remove_empty_think:
            prompt_content = prompt_content.replace("<think>\n\n</think>\n\n", "")
    return prompt_content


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


class SFTDataset(Dataset):
    """监督微调数据集：按对话模板序列化多轮对话，并仅对助手回复区间生成有效损失标签。"""

    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        features = Features(
            {
                "conversations": [
                    {
                        "role": Value("string"),
                        "content": Value("string"),
                        "reasoning_content": Value("string"),
                        "tools": Value("string"),
                        "tool_calls": Value("string"),
                    }
                ]
            }
        )
        self.samples = load_dataset("json", data_files=jsonl_path, split="train", features=features)  # 显式声明字段类型，兼容缺省键
        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids  # 助手回复起始前缀标记
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids  # 单轮回复终止标记

    def __len__(self):
        return len(self.samples)

    def create_chat_prompt(self, conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            if message.get("role") == "system" and message.get("tools"):
                tools = json.loads(message["tools"]) if isinstance(message["tools"], str) else message["tools"]
            if message.get("tool_calls") and isinstance(message["tool_calls"], str):
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
        )

    def generate_labels(self, input_ids):
        labels = [-100] * len(input_ids)  # 默认屏蔽所有位置（system、user 与填充位）
        i = 0
        while i < len(input_ids):
            if input_ids[i : i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)  # 跳过 <|im_start|>assistant\n，定位助手回复首 token
                end = start
                while end < len(input_ids):
                    if input_ids[end : end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]  # 助手回复正文（含思考块）及终止符纳入损失计算
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        sample = self.samples[index]
        conversations = pre_processing_chat(sample["conversations"])
        prompt = self.create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[: self.max_length]  # 超长序列右侧截断至 max_length
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))  # 不足部分右侧补 PAD(0)
        labels = self.generate_labels(input_ids)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
