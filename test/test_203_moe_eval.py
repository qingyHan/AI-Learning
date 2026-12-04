"""第 10 讲（203）的检查：eval_moe 专家负载与路由熵诊断、PAD 掩码过滤、钩子安全清理、词元跨层路由轨迹、同算力对比评测与云端实验本结构。

在仓库根目录运行：python -m pytest test/test_203_moe_eval.py -q
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import optim
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from eval.eval_moe import collect_moe_routing_stats, trace_prompt_routing
from eval.eval_utils import evaluate_perplexity
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "model"


def small_moe_cfg(**kwargs):
    base = dict(
        vocab_size=6400,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_intermediate_size=128,
        use_moe=True,
        num_experts=4,
        num_experts_per_tok=1,
        norm_topk_prob=True,
        router_aux_loss_coef=5e-4,
        max_position_embeddings=64,
        dropout=0.0,
        flash_attn=False,
    )
    base.update(kwargs)
    return MiniMindConfig(**base)


def test_moe_eval_and_colab_files_structure():
    eval_path = ROOT / "eval" / "eval_moe.py"
    nb_path = ROOT / "colab" / "pretrain_moe.ipynb"
    assert eval_path.is_file()
    assert nb_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert '"--use_moe", "1"' in code_src
    assert "res.loss + res.aux_loss" in code_src
    assert "pretrain_768_moe.pth" in code_src
    assert "pretrain_768_moe_resume.pth" in code_src


def test_collect_moe_routing_stats_ignores_pad_and_cleans_hooks():
    setup_seed(17)
    cfg = small_moe_cfg(num_hidden_layers=2, num_experts=4, num_experts_per_tok=1)
    model = MiniMindForCausalLM(cfg).eval()

    # 样本 0 含 4 个有效词元 + 4 个 PAD(0)；样本 1 含 2 个有效词元 + 6 个 PAD(0) -> 合计 6 个有效词元
    valid_seq_0 = [1, 120, 340, 2]
    valid_seq_1 = [1, 560]
    inp = torch.tensor(
        [
            valid_seq_0 + [0, 0, 0, 0],
            valid_seq_1 + [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    lbl = inp.clone()
    lbl[inp == 0] = -100
    loader = DataLoader(TensorDataset(inp, lbl), batch_size=1, shuffle=False)

    stats = collect_moe_routing_stats(model, loader, device="cpu")
    assert stats["total_tokens"] == 6
    assert stats["num_experts"] == 4
    assert stats["num_experts_per_tok"] == 1
    assert len(stats["layers"]) == 2

    # 验证所有前向钩子在统计完成后已彻底移除，无任何残留
    for block in model.model.layers:
        assert len(block.mlp._forward_pre_hooks) == 0

    for item in stats["layers"]:
        assert math.isclose(sum(item["load_frac"]), 1.0, rel_tol=1e-6)
        assert math.isclose(sum(item["mean_prob"]), 1.0, rel_tol=1e-6)
        assert 1.0 <= item["max_violation"] <= 4.0 + 1e-6
        assert 0.0 <= item["norm_entropy"] <= 1.0 + 1e-6

    # 核对 PAD 过滤精确性：对样本 0（无 PAD 纯净序列 [1, 4]）单跑的结果应与带大量末尾 PAD 的样本 0 完全相等
    padded_one = DataLoader(TensorDataset(inp[:1], lbl[:1]), batch_size=1)
    clean_inp = torch.tensor([valid_seq_0], dtype=torch.long)
    clean_one = DataLoader(TensorDataset(clean_inp, clean_inp.clone()), batch_size=1)
    s_padded = collect_moe_routing_stats(model, padded_one, device="cpu")
    s_clean = collect_moe_routing_stats(model, clean_one, device="cpu")
    assert s_padded["total_tokens"] == s_clean["total_tokens"] == 4
    for lp, lc in zip(s_padded["layers"], s_clean["layers"]):
        assert torch.allclose(torch.tensor(lp["load_frac"]), torch.tensor(lc["load_frac"]), atol=1e-6)
        assert torch.allclose(torch.tensor(lp["mean_prob"]), torch.tensor(lc["mean_prob"]), atol=1e-6)
        assert math.isclose(lp["avg_entropy"], lc["avg_entropy"], rel_tol=1e-6)


def test_routing_health_regimes_and_error_guards():
    cfg = small_moe_cfg(num_hidden_layers=1, num_experts=4, num_experts_per_tok=1)
    model = MiniMindForCausalLM(cfg).eval()
    mlp = model.model.layers[0].mlp

    # 情形 1：门控全零 -> 所有专家打分恒等为 0，路由概率严格均匀 [0.25, 0.25, 0.25, 0.25]，归一化熵 = 1.0，坍缩至同一下标偏离度 = 4.0
    with torch.no_grad():
        mlp.gate.weight.zero_()
    inp = torch.tensor([[1, 25, 88, 2]], dtype=torch.long)
    loader = DataLoader(TensorDataset(inp, inp.clone()), batch_size=1)
    s_zero = collect_moe_routing_stats(model, loader, device="cpu")["layers"][0]
    assert math.isclose(s_zero["norm_entropy"], 1.0, abs_tol=1e-5)
    assert math.isclose(s_zero["max_violation"], 4.0, abs_tol=1e-5)

    # 边界保护 1：传入稠密模型必须抛出 ValueError
    dense_model = MiniMindForCausalLM(small_moe_cfg(use_moe=False)).eval()
    with pytest.raises(ValueError, match="MOEFeedForward"):
        collect_moe_routing_stats(dense_model, loader, device="cpu")

    # 边界保护 2：全 -100 空验证集抛出 ValueError 且不残留钩子
    empty_lbl = torch.full_like(inp, -100)
    empty_loader = DataLoader(TensorDataset(inp, empty_lbl), batch_size=1)
    with pytest.raises(ValueError, match="有效词元"):
        collect_moe_routing_stats(model, empty_loader, device="cpu")
    assert len(mlp._forward_pre_hooks) == 0


def test_trace_prompt_routing_shapes_and_determinism():
    setup_seed(9)
    cfg = small_moe_cfg(num_hidden_layers=3, num_experts=4)
    model = MiniMindForCausalLM(cfg).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))

    prompt = "今天天气很好"
    pieces1, mat1 = trace_prompt_routing(model, tokenizer, prompt, device="cpu")
    pieces2, mat2 = trace_prompt_routing(model, tokenizer, prompt, device="cpu")

    assert pieces1 == ["<bos>", "今天", "天气", "很", "好"]
    assert pieces1 == pieces2 and mat1 == mat2
    assert len(mat1) == len(pieces1) == 5
    assert all(len(row) == 3 and all(0 <= eid < 4 for eid in row) for row in mat1)
    assert all(len(b.mlp._forward_pre_hooks) == 0 for b in model.model.layers)


def test_moe_training_reduces_ppl_and_cli_comparison(tmp_path):
    setup_seed(42)
    moe_cfg = small_moe_cfg(num_hidden_layers=2)
    dense_cfg = small_moe_cfg(num_hidden_layers=2, use_moe=False)
    moe_model = MiniMindForCausalLM(moe_cfg)
    dense_model = MiniMindForCausalLM(dense_cfg)

    seq = torch.tensor(
        [
            [1, 5640, 3660, 1574, 658, 2, 0, 0],
            [1, 120, 240, 360, 480, 2, 0, 0],
        ],
        dtype=torch.long,
    )
    lbl = seq.clone()
    lbl[seq == 0] = -100
    loader = DataLoader(TensorDataset(seq, lbl), batch_size=2)

    _, ppl_init, _ = evaluate_perplexity(moe_model, loader, "cpu")
    assert ppl_init > 3000.0

    opt = optim.AdamW(moe_model.parameters(), lr=1e-2)
    moe_model.train()
    for _ in range(25):
        res = moe_model(seq, labels=lbl)
        (res.loss + res.aux_loss).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    _, ppl_trained, _ = evaluate_perplexity(moe_model, loader, "cpu")
    assert ppl_trained < 10.0

    # 保存与 CLI 默认派生配置（hidden_size=64, num_hidden_layers=2）形状一致的双模型权重
    cli_moe = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=2, use_moe=True))
    cli_dense = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=2, use_moe=False))
    moe_w = tmp_path / "pretrain_64_moe.pth"
    dense_w = tmp_path / "pretrain_64.pth"
    torch.save({k: v.half().cpu() for k, v in cli_moe.state_dict().items()}, moe_w)
    torch.save({k: v.half().cpu() for k, v in cli_dense.state_dict().items()}, dense_w)

    val_jsonl = tmp_path / "val.jsonl"
    val_jsonl.write_text(
        json.dumps({"text": "今天天气很好，适合外出散步。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "eval" / "eval_moe.py"),
            "--moe_weight", str(moe_w),
            "--dense_weight", str(dense_w),
            "--tokenizer_path", str(TOKENIZER_DIR),
            "--data_path", str(val_jsonl),
            "--hidden_size", "64",
            "--num_hidden_layers", "2",
            "--max_seq_len", "32",
            "--max_new_tokens", "6",
            "--device", "cpu",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    out = proc.stdout
    assert "[Dense]" in out and "[MoE]" in out
    assert "MoE Routing Diagnostics" in out
    assert "MaxViol:" in out and "NormEnt:" in out
    assert "Token Routing Trace" in out
