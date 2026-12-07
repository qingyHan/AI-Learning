"""第 11 讲的检查：ChatML 对话模板、思考块前后处理、SFTDataset 损失掩码与截断边界。

在仓库根目录运行：python -m pytest test/test_301_sft_dataset.py -q
"""
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.lm_dataset import SFTDataset, post_processing_chat, pre_processing_chat
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "model"
VAL_128_PATH = ROOT / "dataset" / "sft_val_128.jsonl"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


def write_sft_jsonl(path: Path, records: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def test_chat_template_and_special_marker_ids():
    tokenizer = load_tokenizer()
    bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
    eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids

    assert bos_id == [1, 1388, 570, 811, 234]
    assert eos_id == [2, 234]
    assert tokenizer("<think>", add_special_tokens=False).input_ids == [25]
    assert tokenizer("</think>", add_special_tokens=False).input_ids == [26]

    plain_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert plain_prompt == "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n你好！<|im_end|>\n"

    think_prompt = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "1+1等于几？"},
            {"role": "assistant", "content": "等于2。", "reasoning_content": "计算1加1得2。"},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert "<think>\n计算1加1得2。\n</think>\n\n等于2。<|im_end|>\n" in think_prompt


def test_pre_and_post_processing_chat():
    base_convs = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]

    # add_system_ratio=0 不注入 system，add_system_ratio=1 必然注入
    assert pre_processing_chat(base_convs, add_system_ratio=0.0) == base_convs
    with_sys = pre_processing_chat(base_convs, add_system_ratio=1.0)
    assert len(with_sys) == 3 and with_sys[0]["role"] == "system"

    # 已有 system 或含 tools 时原样保留
    existing_sys = [{"role": "system", "content": "自定义提示"}] + base_convs
    assert pre_processing_chat(existing_sys, add_system_ratio=1.0) == existing_sys
    tool_convs = [{"role": "system", "content": "工具模式", "tools": "[]"}] + base_convs
    assert pre_processing_chat(tool_convs, add_system_ratio=1.0) == tool_convs

    # post_processing_chat 仅移除空思考块，不破坏非空思考内容
    empty_think = "<|im_start|>assistant\n<think>\n\n</think>\n\n你好！<|im_end|>\n"
    assert post_processing_chat(empty_think, remove_empty_think=True) == "<|im_start|>assistant\n你好！<|im_end|>\n"
    assert post_processing_chat(empty_think, remove_empty_think=False) == empty_think

    real_think = "<|im_start|>assistant\n<think>\n先算1+1\n</think>\n\n等于2。<|im_end|>\n"
    assert post_processing_chat(real_think, remove_empty_think=True) == real_think


def test_sft_dataset_exact_single_turn_mask(tmp_path, monkeypatch):
    tokenizer = load_tokenizer()
    data_file = tmp_path / "single.jsonl"
    write_sft_jsonl(
        data_file,
        [{"conversations": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]}],
    )

    # 固定随机分支：不注入 system，移除空思考块，复现讲义精确算例
    monkeypatch.setattr("dataset.lm_dataset.random.random", lambda: 0.9)
    ds = SFTDataset(str(data_file), tokenizer, max_length=20)
    assert len(ds) == 1

    input_ids, labels = ds[0]
    assert input_ids.shape == (20,)
    assert labels.shape == (20,)
    assert input_ids.dtype == torch.long
    assert labels.dtype == torch.long

    expected_in = [1, 832, 311, 234, 1968, 2, 234, 1, 1388, 570, 811, 234, 1968, 1364, 2, 234, 0, 0, 0, 0]
    expected_lbl = [-100] * 12 + [1968, 1364, 2, 234] + [-100] * 4
    assert input_ids.tolist() == expected_in
    assert labels.tolist() == expected_lbl


def test_sft_dataset_multi_turn_and_reasoning_mask(tmp_path, monkeypatch):
    tokenizer = load_tokenizer()
    data_file = tmp_path / "multi.jsonl"
    write_sft_jsonl(
        data_file,
        [
            {
                "conversations": [
                    {"role": "user", "content": "第一问"},
                    {"role": "assistant", "content": "第一答"},
                    {"role": "user", "content": "第二问"},
                    {"role": "assistant", "content": "第二答", "reasoning_content": "先想一步"},
                ]
            }
        ],
    )

    monkeypatch.setattr("dataset.lm_dataset.random.random", lambda: 0.9)
    ds = SFTDataset(str(data_file), tokenizer, max_length=80)
    input_ids, labels = ds[0]

    # 还原被监督的非 -100 token，应严格等于两轮助手回复（含第二轮思考块）与各自终止符
    supervised_ids = [t for t in labels.tolist() if t != -100]
    supervised_text = tokenizer.decode(supervised_ids, skip_special_tokens=False)
    assert "第一问" not in supervised_text
    assert "第二问" not in supervised_text
    assert "第一答<|im_end|>\n" in supervised_text
    assert "<think>\n先想一步\n</think>\n\n第二答<|im_end|>\n" in supervised_text

    # 所有 PAD 位置必须保持 -100
    pad_positions = input_ids == tokenizer.pad_token_id
    assert pad_positions.any()
    assert (labels[pad_positions] == -100).all()


def test_sft_dataset_truncation_boundary(tmp_path, monkeypatch):
    tokenizer = load_tokenizer()
    data_file = tmp_path / "trunc.jsonl"
    write_sft_jsonl(
        data_file,
        [
            {
                "conversations": [
                    {"role": "user", "content": "请详细介绍一下深度学习中的反向传播算法原理。"},
                    {"role": "assistant", "content": "反向传播利用链式法则逐层计算损失对参数的梯度，再由优化器更新权重。"},
                ]
            }
        ],
    )

    monkeypatch.setattr("dataset.lm_dataset.random.random", lambda: 0.9)

    # 情况 A：截断发生在助手回复中途，后半段未遇到 eos_id，但已落入窗口的回复前缀仍应参与监督
    ds_mid = SFTDataset(str(data_file), tokenizer, max_length=24)
    in_mid, lbl_mid = ds_mid[0]
    assert (in_mid == tokenizer.pad_token_id).sum().item() == 0
    assert (lbl_mid != -100).sum().item() > 0
    assert lbl_mid[-1].item() == in_mid[-1].item()

    # 情况 B：截断长度极短，尚未进入助手回复区，整条样本标签全为 -100
    ds_short = SFTDataset(str(data_file), tokenizer, max_length=10)
    _, lbl_short = ds_short[0]
    assert (lbl_short == -100).all()


def test_sft_dataset_causal_lm_loss_alignment(tmp_path, monkeypatch):
    torch.manual_seed(7)
    tokenizer = load_tokenizer()
    data_file = tmp_path / "batch.jsonl"
    write_sft_jsonl(
        data_file,
        [
            {"conversations": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]},
            {
                "conversations": [
                    {"role": "user", "content": "太阳从哪边升起？"},
                    {"role": "assistant", "content": "从东方升起。", "reasoning_content": "地球自西向东自转。"},
                ]
            },
        ],
    )

    monkeypatch.setattr("dataset.lm_dataset.random.random", lambda: 0.9)
    ds = SFTDataset(str(data_file), tokenizer, max_length=48)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    input_ids, labels = next(iter(loader))

    config = MiniMindConfig(
        vocab_size=6400,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=192,
        max_position_embeddings=64,
        dropout=0.0,
    )
    model = MiniMindForCausalLM(config).eval()
    out = model(input_ids, labels=labels)

    valid_step_losses = []
    for b in range(2):
        for t in range(47):
            if labels[b, t + 1].item() != -100:
                step_loss = F.cross_entropy(out.logits[b, t].unsqueeze(0), labels[b, t + 1].unsqueeze(0))
                valid_step_losses.append(step_loss)

    manual_mean_loss = torch.stack(valid_step_losses).mean()
    assert torch.allclose(out.loss, manual_mean_loss, atol=1e-6)

    # 修改第 0 条样本末尾 PAD 位置（位置 16 起）的输入 id，不应影响前面有效助手位置的损失
    perturbed_in = input_ids.clone()
    perturbed_in[0, 16:] = 1234
    out_perturbed = model(perturbed_in, labels=labels)
    assert torch.allclose(out.loss, out_perturbed.loss, atol=1e-6)


def test_sft_val_128_smoke():
    assert VAL_128_PATH.exists(), f"缺少固定 SFT 验证集：{VAL_128_PATH}"
    tokenizer = load_tokenizer()
    random.seed(42)
    ds = SFTDataset(str(VAL_128_PATH), tokenizer, max_length=768)
    assert len(ds) == 128

    valid_counts = [(ds[i][1] != -100).sum().item() for i in range(len(ds))]
    assert all(c > 0 for c in valid_counts)
    assert sum(valid_counts) > 15000
