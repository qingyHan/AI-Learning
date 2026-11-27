import os
import sys

__package__ = "eval"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401  # 避免 Windows 下 pyarrow 与 torch 的动态库加载冲突
import argparse
import time
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.lm_dataset import PretrainDataset
from eval.eval_utils import evaluate_perplexity, generate_text
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed


def main():
    parser = argparse.ArgumentParser(description="MiniMind Pretrain Evaluation & Generation")
    parser.add_argument("--weight_path", type=str, default="none", help="模型权重文件路径，none 表示评测随机初始化模型")
    parser.add_argument("--tokenizer_path", type=str, default="./model", help="分词器目录路径")
    parser.add_argument("--data_path", type=str, default="", help="可选：用于评测困惑度的验证集 JSONL 路径")
    parser.add_argument("--hidden_size", type=int, default=768, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", type=int, default=8, help="Transformer Block 层数")
    parser.add_argument("--max_seq_len", type=int, default=340, help="验证集序列最大长度")
    parser.add_argument("--batch_size", type=int, default=16, help="验证集批大小")
    parser.add_argument("--max_new_tokens", type=int, default=64, help="最大生成新 token 数")
    parser.add_argument("--temperature", type=float, default=0.85, help="采样温度（0 表示贪心解码）")
    parser.add_argument("--top_p", type=float, default=0.85, help="核采样累积概率阈值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="运行设备")
    args = parser.parse_args()

    setup_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers)
    model = MiniMindForCausalLM(config)

    if args.weight_path != "none":
        state_dict = torch.load(args.weight_path, map_location=args.device, weights_only=True)
        model.load_state_dict(state_dict, strict=True)
    model = model.to(args.device).eval()

    if args.data_path:
        val_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        avg_loss, ppl, total_tokens = evaluate_perplexity(model, val_loader, args.device)
        print(f"Validation Tokens: {total_tokens} | Avg Loss: {avg_loss:.4f} | Perplexity (PPL): {ppl:.2f}")

    prompts = [
        "今天天气很好，",
        "美丽的秋天，",
        "猫科动物中最凶猛的是",
        "近视的原因是",
    ]
    for prompt in prompts:
        setup_seed(args.seed)
        t0 = time.perf_counter()
        continuation = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=args.device,
        )
        elapsed = time.perf_counter() - t0
        print(f"[Prompt] {prompt}")
        print(f"[Output] {prompt}{continuation} ({elapsed:.2f}s)\n")


if __name__ == "__main__":
    main()
