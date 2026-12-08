import os
import sys

__package__ = "eval"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401  # 避免 Windows 下 pyarrow 与 torch 的动态库加载冲突
import argparse
import random
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.lm_dataset import SFTDataset
from eval.eval_moe import collect_moe_routing_stats
from eval.eval_utils import chat_generate, evaluate_perplexity
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed

SINGLE_TURN_CASES = [
    ("身份认知", "你是谁？请用一句话介绍你自己。"),
    ("常识问答", "太阳从哪个方向升起？原因是什么？"),
    ("指令遵循", "请列举三种常见的深度学习激活函数，并各用一句话说明特点。"),
    ("概念解释", "请简要说明大语言模型中预训练和监督微调的区别。"),
]

MULTI_TURN_CASE = [
    "什么是过拟合？",
    "那在实际训练中可以怎样缓解你刚才提到的这个问题？",
]


def load_model(weight_path, hidden_size, num_hidden_layers, use_moe, device):
    config = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        use_moe=bool(use_moe),
    )
    model = MiniMindForCausalLM(config)
    if weight_path and weight_path != "none":
        state_dict = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=False)
    return model.to(device).eval()


def evaluate_stop_rate(model, tokenizer, prompts, max_new_tokens, temperature, top_p, repetition_penalty, open_thinking, device, seed):
    """统计固定单轮提问集上模型按 <|im_end|> 正常停机的比例与平均生成词元数。"""
    stopped = 0
    total_gen = 0
    outputs = []
    for idx, (category, question) in enumerate(prompts):
        setup_seed(seed + idx)
        res = chat_generate(
            model,
            tokenizer,
            [{"role": "user", "content": question}],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            open_thinking=open_thinking,
            device=device,
        )
        stopped += int(res["stopped_by_eos"])
        total_gen += res["generated_tokens"]
        outputs.append((category, question, res))
    stop_rate = stopped / max(len(prompts), 1)
    avg_tokens = total_gen / max(len(prompts), 1)
    return stop_rate, avg_tokens, outputs


def run_multi_turn_dialog(model, tokenizer, turns, max_new_tokens, temperature, top_p, repetition_penalty, open_thinking, device, seed):
    """按顺序执行多轮追问，将每轮助手回复追加回历史上下文。"""
    history = []
    transcript = []
    for idx, user_text in enumerate(turns):
        history.append({"role": "user", "content": user_text})
        setup_seed(seed + 100 + idx)
        res = chat_generate(
            model,
            tokenizer,
            history,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            open_thinking=open_thinking,
            device=device,
        )
        history.append({"role": "assistant", "content": res["text"]})
        transcript.append((user_text, res))
    return transcript


def evaluate_one(label, weight_path, use_moe, args, tokenizer, loader):
    model = load_model(weight_path, args.hidden_size, args.num_hidden_layers, use_moe, args.device)
    avg_loss, ppl, valid_tokens = evaluate_perplexity(model, loader, args.device)
    stop_rate, avg_tokens, single_outputs = evaluate_stop_rate(
        model,
        tokenizer,
        SINGLE_TURN_CASES,
        args.max_new_tokens,
        args.temperature,
        args.top_p,
        args.repetition_penalty,
        bool(args.open_thinking),
        args.device,
        args.seed,
    )
    multi_outputs = run_multi_turn_dialog(
        model,
        tokenizer,
        MULTI_TURN_CASE,
        args.max_new_tokens,
        args.temperature,
        args.top_p,
        args.repetition_penalty,
        bool(args.open_thinking),
        args.device,
        args.seed,
    )
    routing_report = collect_moe_routing_stats(model, loader, args.device) if use_moe else None
    del model
    if "cuda" in args.device and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "label": label,
        "use_moe": bool(use_moe),
        "avg_loss": avg_loss,
        "ppl": ppl,
        "valid_tokens": valid_tokens,
        "stop_rate": stop_rate,
        "avg_tokens": avg_tokens,
        "single_outputs": single_outputs,
        "multi_outputs": multi_outputs,
        "routing": routing_report,
    }


def main():
    parser = argparse.ArgumentParser(description="MiniMind SFT Quantitative & Multi-turn Chat Evaluation")
    parser.add_argument("--weight_path", type=str, required=True, help="待测 SFT 权重路径（传 none 表示随机初始化）")
    parser.add_argument("--base_weight_path", type=str, default="", help="可选：同架构预训练基座权重路径，用于 Base vs SFT 同屏对比")
    parser.add_argument("--tokenizer_path", type=str, default="./model", help="分词器目录路径")
    parser.add_argument("--data_path", type=str, default="./dataset/sft_val_128.jsonl", help="固定 SFT 验证集路径")
    parser.add_argument("--hidden_size", type=int, default=768, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", type=int, default=8, help="隐藏层数量")
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1], help="是否使用 MoE 架构（0=否，1=是）")
    parser.add_argument("--max_seq_len", type=int, default=768, help="验证集序列截断长度")
    parser.add_argument("--batch_size", type=int, default=8, help="验证集批大小")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="单轮最大生成词元数")
    parser.add_argument("--temperature", type=float, default=0.85, help="采样温度（0 表示贪心解码）")
    parser.add_argument("--top_p", type=float, default=0.85, help="核采样累积概率阈值")
    parser.add_argument("--repetition_penalty", type=float, default=1.1, help="重复惩罚系数")
    parser.add_argument("--open_thinking", type=int, default=0, choices=[0, 1], help="推理时是否开启思考模式（0=关闭，1=开启）")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="评测设备")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    random.seed(args.seed)
    val_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    arch_tag = "MoE" if args.use_moe else "Dense"
    reports = []
    if args.base_weight_path:
        reports.append(evaluate_one(f"Base-{arch_tag}", args.base_weight_path, args.use_moe, args, tokenizer, val_loader))
    reports.append(evaluate_one(f"SFT-{arch_tag}", args.weight_path, args.use_moe, args, tokenizer, val_loader))

    print("\n================ 定量评测汇总 ================")
    for r in reports:
        print(
            f"{r['label']:12s} | AvgLoss={r['avg_loss']:.4f} | PPL={r['ppl']:.2f} "
            f"| StopRate={r['stop_rate']*100:.1f}% | AvgGen={r['avg_tokens']:.1f} tok | ValidTokens={r['valid_tokens']}"
        )

    for r in reports:
        if r["routing"] is not None:
            print(f"\n---------------- {r['label']} 助手词元路由健康报告 ----------------")
            for layer in r["routing"]["layers"]:
                loads = ", ".join(f"{v*100:.1f}%" for v in layer["load_frac"])
                print(
                    f"Layer {layer['layer_id']}: loads=[{loads}] | "
                    f"MaxViol={layer['max_violation']:.2f}x | Dot={layer['scaled_dot']:.3f} | NormEnt={layer['norm_entropy']:.3f}"
                )

    print("\n================ 单轮定性同屏对比 ================")
    for idx, (category, question) in enumerate(SINGLE_TURN_CASES):
        print(f"\n[{category}] 用户：{question}")
        for r in reports:
            res = r["single_outputs"][idx][2]
            eos_flag = "EOS停机" if res["stopped_by_eos"] else "触顶截断"
            print(f"  [{r['label']} | {eos_flag}, {res['generated_tokens']} tok]：{res['text']}")

    print("\n================ 多轮连续追问对比 ================")
    for r in reports:
        print(f"\n--- {r['label']} ---")
        for turn_idx, (q, res) in enumerate(r["multi_outputs"], start=1):
            eos_flag = "EOS停机" if res["stopped_by_eos"] else "触顶截断"
            print(f"  第 {turn_idx} 轮 用户：{q}")
            print(f"  第 {turn_idx} 轮 助手 ({eos_flag}, {res['generated_tokens']} tok)：{res['text']}")


if __name__ == "__main__":
    main()
