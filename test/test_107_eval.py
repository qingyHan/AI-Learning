"""第 7 讲的检查：eval 模块结构、困惑度（Perplexity）加权计算与边界校验、Top-p 核采样截断、增量 KV Cache 自回归生成与训练前后对比。

在仓库根目录运行：python -m pytest test/test_107_eval.py -q
"""
import importlib
import math
from pathlib import Path

import pytest
import torch
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from eval.eval_utils import evaluate_perplexity, generate_text, sample_top_p
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import setup_seed

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "model"


def small_config(**kwargs):
    base = dict(
        vocab_size=6400,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=192,
        max_position_embeddings=64,
        dropout=0.0,
        flash_attn=False,
    )
    base.update(kwargs)
    return MiniMindConfig(**base)


def test_eval_module_structure():
    for rel_path in ["eval/__init__.py", "eval/eval_utils.py", "eval/eval_pretrain.py"]:
        assert (ROOT / rel_path).is_file(), f"缺少文件：{rel_path}"
    assert not (ROOT / "eval_llm.py").exists(), "根目录不应再保留散装的 eval_llm.py"
    importlib.import_module("eval.eval_utils")
    importlib.import_module("eval.eval_pretrain")


def test_perplexity_formula_and_weighted_token_averaging():
    setup_seed(42)
    cfg = small_config()
    model = MiniMindForCausalLM(cfg).eval()

    # 构造 2 条样本（batch_size=1，分 2 个批次）：
    # 样本 0 有 5 个有效预测位置，样本 1 只有 1 个有效预测位置（其余为 -100）
    input_ids = torch.tensor(
        [
            [1, 10, 20, 30, 40, 2],
            [1, 50, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    labels = torch.tensor(
        [
            [1, 10, 20, 30, 40, 2],
            [1, 50, -100, -100, -100, -100],
        ],
        dtype=torch.long,
    )
    loader = DataLoader(TensorDataset(input_ids, labels), batch_size=1, shuffle=False)

    avg_loss, ppl, total_tokens = evaluate_perplexity(model, loader, "cpu")
    assert total_tokens == 6

    # 手算 6 个有效预测步的平均交叉熵
    with torch.no_grad():
        logits = model(input_ids).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        manual_sum = F.cross_entropy(
            shift_logits.view(-1, cfg.vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        ).item()
        manual_avg = manual_sum / 6.0
        manual_ppl = math.exp(manual_avg)

    assert abs(avg_loss - manual_avg) < 1e-6
    assert math.isclose(ppl, manual_ppl, rel_tol=1e-5)
    # 随机初始化下困惑度应在 vocab_size=6400 附近
    assert 4000.0 < ppl < 10000.0


def test_perplexity_empty_validation_and_overflow_guards():
    cfg = small_config()
    model = MiniMindForCausalLM(cfg).eval()

    # 所有预测目标均为 -100 时，必须显式抛出 ValueError，不能静默返回 0 或 1
    input_ids = torch.tensor([[1, 0, 0, 0]], dtype=torch.long)
    all_masked_labels = torch.tensor([[1, -100, -100, -100]], dtype=torch.long)
    empty_loader = DataLoader(TensorDataset(input_ids, all_masked_labels), batch_size=1)
    with pytest.raises(ValueError, match="有效预测 token"):
        evaluate_perplexity(model, empty_loader, "cpu")

    # 构造极端错配 logits 使单步损失超过 709.0（双精度 exp 上限），应安全返回 math.inf 而不抛 OverflowError
    class ExtremeModel(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros(x.size(0), x.size(1), 6400)
            logits[:, :, 0] = 1000.0  # 目标词为 1，logit 差为 1000 > 709.78
            return type("Out", (), {"logits": logits})()

    valid_labels = torch.tensor([[1, 1, -100, -100]], dtype=torch.long)
    extreme_loader = DataLoader(TensorDataset(input_ids, valid_labels), batch_size=1)
    avg_loss, ppl, total_tokens = evaluate_perplexity(ExtremeModel(), extreme_loader, "cpu")
    assert total_tokens == 1
    assert avg_loss > 900.0
    assert math.isinf(ppl)


def test_sample_top_p_truncation_renormalization_and_bounds():
    setup_seed(0)
    # 词 2 概率 0.50，词 0 概率 0.30，词 3 概率 0.15，词 1 概率 0.05
    # 降序排列为 [词 2 (0.50), 词 0 (0.30), 词 3 (0.15), 词 1 (0.05)]，累积和 [0.50, 0.80, 0.95, 1.00]
    # 当 top_p = 0.75 时，仅保留词 2 和词 0（累积和 0.80 >= 0.75），词 3 和词 1 被截断为 0
    probs = torch.tensor([[0.30, 0.05, 0.50, 0.15]], dtype=torch.float32)
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for _ in range(600):
        idx = sample_top_p(probs.clone(), top_p=0.75).item()
        counts[idx] += 1

    assert counts[1] == 0 and counts[3] == 0
    assert counts[2] > counts[0] > 100

    for invalid_p in [0.0, -0.2, 1.5]:
        with pytest.raises(ValueError, match="top_p"):
            sample_top_p(probs.clone(), top_p=invalid_p)


def test_generate_text_greedy_matches_full_sequence_and_validates_args():
    setup_seed(11)
    cfg = small_config()
    model = MiniMindForCausalLM(cfg).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))

    prompt = "今天天气"
    out1 = generate_text(model, tokenizer, prompt, max_new_tokens=8, temperature=0.0, device="cpu")
    out2 = generate_text(model, tokenizer, prompt, max_new_tokens=8, temperature=0.0, device="cpu")
    assert out1 == out2
    assert isinstance(out1, str) and len(out1) > 0
    assert generate_text(model, tokenizer, prompt, max_new_tokens=0, device="cpu") == ""

    with pytest.raises(ValueError, match="temperature"):
        generate_text(model, tokenizer, prompt, temperature=-0.1, device="cpu")
    with pytest.raises(ValueError, match="max_new_tokens"):
        generate_text(model, tokenizer, prompt, max_new_tokens=-1, device="cpu")

    # 手写无 KV Cache 的全序列贪心生成，验证与 generate_text（启用 KV Cache）结果完全一致
    tokens = [tokenizer.bos_token_id] + tokenizer(prompt, add_special_tokens=False).input_ids
    seq = torch.tensor([tokens], dtype=torch.long)
    manual_ids = []
    with torch.no_grad():
        for _ in range(8):
            logits = model(seq, use_cache=False).logits[:, -1, :]
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
            if next_id.item() == tokenizer.eos_token_id:
                break
            manual_ids.append(next_id.item())
            seq = torch.cat([seq, next_id], dim=-1)

    assert tokenizer.decode(manual_ids, skip_special_tokens=True) == out1


def test_training_reduces_perplexity():
    setup_seed(42)
    cfg = small_config()
    model = MiniMindForCausalLM(cfg)
    seq = torch.tensor(
        [
            [1, 5640, 3660, 1574, 658, 2, 0, 0],
            [1, 5640, 3660, 1574, 658, 2, 0, 0],
        ],
        dtype=torch.long,
    )
    lbl = seq.clone()
    lbl[seq == 0] = -100
    loader = DataLoader(TensorDataset(seq, lbl), batch_size=2)

    _, ppl_before, _ = evaluate_perplexity(model, loader, "cpu")
    assert ppl_before > 3000.0

    optimizer = optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(25):
        out = model(seq, labels=lbl)
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    _, ppl_after, _ = evaluate_perplexity(model, loader, "cpu")
    assert ppl_after < 5.0
