import os
import sys

__package__ = "eval"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401  # 避免 Windows 下 pyarrow 与 torch 的动态库加载冲突
import argparse
import math
import time
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.lm_dataset import PretrainDataset
from eval.eval_utils import evaluate_perplexity, generate_text
from model.model_minimind import MOEFeedForward, MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed


@torch.no_grad()
def collect_moe_routing_stats(model, loader, device="cuda"):
    """非侵入式统计验证集有效词元在各 MoE 层的负载占比 f_i、平均概率 P_i、最大偏离度与单位置路由熵。"""
    moe_layers = [
        (layer_idx, block.mlp)
        for layer_idx, block in enumerate(model.model.layers)
        if isinstance(block.mlp, MOEFeedForward)
    ]
    if not moe_layers:
        raise ValueError("模型不包含 MOEFeedForward 层，无法统计专家路由分布")

    model.eval()
    num_experts = moe_layers[0][1].config.num_experts
    top_k = moe_layers[0][1].config.num_experts_per_tok
    max_entropy = math.log(num_experts) if num_experts > 1 else 1.0

    counts = {idx: torch.zeros(num_experts, dtype=torch.float64) for idx, _ in moe_layers}
    prob_sums = {idx: torch.zeros(num_experts, dtype=torch.float64) for idx, _ in moe_layers}
    entropy_sums = {idx: 0.0 for idx, _ in moe_layers}
    current_valid_mask = None
    total_valid_tokens = 0

    def make_pre_hook(layer_idx):
        def _hook(module, args):
            if current_valid_mask is None or not current_valid_mask.any():
                return
            x_flat = args[0].reshape(-1, args[0].size(-1))[current_valid_mask]  # 仅截取非填充的有效词元 [N_valid, d]
            probs = F.softmax(module.gate(x_flat).float(), dim=-1)  # [N_valid, E]
            topk_idx = torch.topk(probs, k=top_k, dim=-1, sorted=False).indices  # [N_valid, k]
            layer_counts = F.one_hot(topk_idx.reshape(-1), num_classes=num_experts).sum(dim=0).double().cpu()
            counts[layer_idx] += layer_counts
            prob_sums[layer_idx] += probs.double().sum(dim=0).cpu()
            token_entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)  # 单位置香农熵 H(p_n)
            entropy_sums[layer_idx] += token_entropy.double().sum().item()

        return _hook

    handles = [mlp.register_forward_pre_hook(make_pre_hook(idx)) for idx, mlp in moe_layers]
    try:
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            valid_mask = (labels != -100).reshape(-1)  # 过滤末尾 PAD 填充位置，防止常数填充词元扭曲负载统计
            n_valid = int(valid_mask.sum().item())
            if n_valid == 0:
                continue
            current_valid_mask = valid_mask
            total_valid_tokens += n_valid
            model(input_ids)
    finally:
        for h in handles:
            h.remove()

    if total_valid_tokens == 0:
        raise ValueError("验证集中不存在非 -100 的有效词元，无法统计专家路由分布")

    layer_reports = []
    total_assignments = float(total_valid_tokens * top_k)
    for layer_idx, _ in moe_layers:
        f_vec = (counts[layer_idx] / total_assignments).tolist()  # 实际负载占比 f_i
        p_vec = (prob_sums[layer_idx] / float(total_valid_tokens)).tolist()  # 平均路由概率 P_i
        max_violation = num_experts * max(f_vec)  # 最大负载偏离度 μ_max = E * max_i(f_i)，均衡时为 1.0
        scaled_dot = num_experts * sum(fi * pi for fi, pi in zip(f_vec, p_vec))  # 均衡内积核 E * Σ(f_i * P_i)
        avg_entropy = entropy_sums[layer_idx] / float(total_valid_tokens)
        norm_entropy = avg_entropy / max_entropy if num_experts > 1 else 0.0
        layer_reports.append(
            {
                "layer_id": layer_idx,
                "load_frac": f_vec,
                "mean_prob": p_vec,
                "max_violation": max_violation,
                "scaled_dot": scaled_dot,
                "avg_entropy": avg_entropy,
                "norm_entropy": norm_entropy,
            }
        )

    return {
        "total_tokens": total_valid_tokens,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "layers": layer_reports,
    }


@torch.no_grad()
def trace_prompt_routing(model, tokenizer, prompt, device="cuda"):
    """追踪单条输入文本中每个词元在各 MoE 层选中的首选专家编号，返回词元文本列表与 [T, L_moe] 矩阵。"""
    moe_layers = [block.mlp for block in model.model.layers if isinstance(block.mlp, MOEFeedForward)]
    if not moe_layers:
        raise ValueError("模型不包含 MOEFeedForward 层，无法追踪词元路由轨迹")

    model.eval()
    token_ids = [tokenizer.bos_token_id] + tokenizer(prompt, add_special_tokens=False).input_ids
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)  # [1, T]
    layer_choices = []

    def _hook(module, args):
        x_flat = args[0].reshape(-1, args[0].size(-1))
        top1 = torch.argmax(module.gate(x_flat).float(), dim=-1).cpu().tolist()  # 每个位置的首选专家编号
        layer_choices.append(top1)

    handles = [mlp.register_forward_pre_hook(_hook) for mlp in moe_layers]
    try:
        model(input_ids)
    finally:
        for h in handles:
            h.remove()

    token_pieces = ["<bos>"] + [tokenizer.decode([tid]) for tid in token_ids[1:]]
    # 转置为 [T, L_moe]：第 t 行表示第 t 个词元依次穿过各 MoE 层选中的专家编号
    routing_matrix = [list(col) for col in zip(*layer_choices)]
    return token_pieces, routing_matrix


def _load_eval_model(hidden_size, num_hidden_layers, use_moe, num_experts, num_experts_per_tok, weight_path, device):
    cfg = MiniMindConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        use_moe=use_moe,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
    )
    model = MiniMindForCausalLM(cfg)
    if weight_path != "none":
        state_dict = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="MiniMind MoE Routing Diagnostics & Iso-Compute Comparison")
    parser.add_argument("--moe_weight", type=str, default="none", help="MoE 推理权重路径，none 表示随机初始化模型")
    parser.add_argument("--dense_weight", type=str, default="", help="可选：同激活算力稠密基座权重路径，用于同屏对比")
    parser.add_argument("--tokenizer_path", type=str, default="./model", help="分词器目录路径")
    parser.add_argument("--data_path", type=str, default="", help="可选：验证集 JSONL 路径（评测困惑度与专家负载分布）")
    parser.add_argument("--hidden_size", type=int, default=768, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", type=int, default=8, help="Transformer Block 层数")
    parser.add_argument("--num_experts", type=int, default=4, help="每层专家总数 E")
    parser.add_argument("--num_experts_per_tok", type=int, default=1, help="单位置激活专家数 k")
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
    moe_model = _load_eval_model(
        args.hidden_size,
        args.num_hidden_layers,
        True,
        args.num_experts,
        args.num_experts_per_tok,
        args.moe_weight,
        args.device,
    )
    dense_model = (
        _load_eval_model(
            args.hidden_size,
            args.num_hidden_layers,
            False,
            args.num_experts,
            args.num_experts_per_tok,
            args.dense_weight,
            args.device,
        )
        if args.dense_weight
        else None
    )

    if args.data_path:
        val_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        if dense_model is not None:
            d_loss, d_ppl, d_toks = evaluate_perplexity(dense_model, val_loader, args.device)
            print(f"[Dense] Tokens: {d_toks} | Avg Loss: {d_loss:.4f} | Perplexity (PPL): {d_ppl:.2f}")

        m_loss, m_ppl, m_toks = evaluate_perplexity(moe_model, val_loader, args.device)
        print(f"[MoE]   Tokens: {m_toks} | Avg Loss: {m_loss:.4f} | Perplexity (PPL): {m_ppl:.2f}")

        stats = collect_moe_routing_stats(moe_model, val_loader, args.device)
        print(f"\n=== MoE Routing Diagnostics (Valid Tokens: {stats['total_tokens']}, E={stats['num_experts']}, k={stats['num_experts_per_tok']}) ===")
        for item in stats["layers"]:
            loads_str = ", ".join(f"E{i}:{v * 100:5.1f}%" for i, v in enumerate(item["load_frac"]))
            print(
                f"Layer {item['layer_id']:02d} | Load [{loads_str}] | "
                f"MaxViol: {item['max_violation']:.2f}x | Dot: {item['scaled_dot']:.3f} | "
                f"NormEnt: {item['norm_entropy']:.3f}"
            )

    sample_prompt = "今天天气很好，气温26度。"
    pieces, matrix = trace_prompt_routing(moe_model, tokenizer, sample_prompt, device=args.device)
    print(f"\n=== Token Routing Trace: {sample_prompt} ===")
    for tok_str, row in zip(pieces, matrix):
        route_str = " -> ".join(f"E{eid}" for eid in row)
        print(f"{tok_str:<8} : {route_str}")

    prompts = [
        "今天天气很好，",
        "美丽的秋天，",
        "猫科动物中最凶猛的是",
        "近视的原因是",
    ]
    print("\n=== Generation Comparison ===")
    for prompt in prompts:
        print(f"[Prompt] {prompt}")
        if dense_model is not None:
            setup_seed(args.seed)
            t0 = time.perf_counter()
            d_out = generate_text(
                dense_model, tokenizer, prompt, args.max_new_tokens, args.temperature, args.top_p, args.device
            )
            print(f"[Dense]  {prompt}{d_out} ({time.perf_counter() - t0:.2f}s)")
        setup_seed(args.seed)
        t0 = time.perf_counter()
        m_out = generate_text(
            moe_model, tokenizer, prompt, args.max_new_tokens, args.temperature, args.top_p, args.device
        )
        print(f"[MoE]    {prompt}{m_out} ({time.perf_counter() - t0:.2f}s)\n")


if __name__ == "__main__":
    main()
