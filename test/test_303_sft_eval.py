"""第 13 讲的检查：重复惩罚、多轮对话增量解码、SFT 评测脚本（Dense/MoE 双模式）与 Colab 实验本校验。

在仓库根目录运行：python -m pytest test/test_303_sft_eval.py -q
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from eval.eval_utils import apply_repetition_penalty, chat_generate
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "model"
EVAL_SCRIPT = ROOT / "eval" / "eval_sft.py"
COLAB_NB = ROOT / "colab" / "sft_mini.ipynb"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


def test_apply_repetition_penalty_math():
    logits = torch.tensor([[2.0, -2.0, 4.0, -1.0]])

    # penalty=1.0 时恒等不变
    assert torch.equal(apply_repetition_penalty(logits, [0, 1], penalty=1.0), logits)

    # penalty=2.0 时：正得分除以 2，负得分乘以 2，未出现词元保持不变
    out = apply_repetition_penalty(logits, [0, 1, 0], penalty=2.0)
    expected = torch.tensor([[1.0, -4.0, 4.0, -1.0]])
    assert torch.allclose(out, expected, atol=1e-6)
    # 原张量不被原地修改
    assert logits[0, 0].item() == 2.0

    with pytest.raises(ValueError):
        apply_repetition_penalty(logits, [0], penalty=0.8)


def test_chat_generate_eos_stop_and_max_tokens():
    tok = load_tokenizer()
    cfg = MiniMindConfig(
        vocab_size=6400,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=192,
        max_position_embeddings=128,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = MiniMindForCausalLM(cfg).eval()

    # 1. max_new_tokens=0 返回空结果
    zero_res = chat_generate(model, tok, [{"role": "user", "content": "你好"}], max_new_tokens=0, device="cpu")
    assert zero_res == {"text": "", "raw_text": "", "stopped_by_eos": False, "generated_tokens": 0}

    # 2. 贪心解码（temperature=0）在迷你随机模型下稳定产出 <= max_new_tokens 个词元
    res = chat_generate(
        model,
        tok,
        [{"role": "user", "content": "你好"}],
        max_new_tokens=6,
        temperature=0.0,
        repetition_penalty=1.1,
        open_thinking=False,
        device="cpu",
    )
    assert 0 <= res["generated_tokens"] <= 6
    assert isinstance(res["stopped_by_eos"], bool)

    # 3. 构造必出 EOS(2) 的微调输出头偏置，验证精准停机逻辑
    class AlwaysEosModel(torch.nn.Module):
        def forward(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=1):
            b, t = input_ids.shape
            logits = torch.full((b, 1, 6400), -10.0)
            logits[:, :, tok.eos_token_id] = 10.0

            class Out:
                pass

            o = Out()
            o.logits = logits
            o.past_key_values = [("dummy",)]
            return o

    eos_res = chat_generate(
        AlwaysEosModel(),
        tok,
        [{"role": "user", "content": "你好"}],
        max_new_tokens=10,
        temperature=0.0,
        device="cpu",
    )
    assert eos_res["stopped_by_eos"] is True
    assert eos_res["generated_tokens"] == 0
    assert eos_res["text"] == ""


def test_chat_template_open_thinking_switch():
    tok = load_tokenizer()
    msgs = [{"role": "user", "content": "1+1等于几？"}]

    closed = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    opened = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=True)
    assert closed.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert opened.endswith("<|im_start|>assistant\n<think>\n")


def test_eval_sft_cli_dense_and_moe(tmp_path):
    mini_val = tmp_path / "val.jsonl"
    with mini_val.open("w", encoding="utf-8") as f:
        for i in range(4):
            f.write(
                json.dumps(
                    {
                        "conversations": [
                            {"role": "user", "content": f"测试问题 {i}"},
                            {"role": "assistant", "content": f"测试回复 {i}"},
                        ]
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    for use_moe in (0, 1):
        cmd = [
            sys.executable,
            str(EVAL_SCRIPT),
            "--weight_path", "none",
            "--base_weight_path", "none",
            "--tokenizer_path", str(TOKENIZER_DIR),
            "--data_path", str(mini_val),
            "--hidden_size", "64",
            "--num_hidden_layers", "2",
            "--use_moe", str(use_moe),
            "--max_seq_len", "64",
            "--batch_size", "2",
            "--max_new_tokens", "6",
            "--temperature", "0.0",
            "--device", "cpu",
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
        assert "定量评测汇总" in res.stdout
        assert "单轮定性同屏对比" in res.stdout
        assert "多轮连续追问对比" in res.stdout
        if use_moe == 1:
            assert "助手词元路由健康报告" in res.stdout


def test_colab_sft_notebook_valid_json():
    assert COLAB_NB.exists()
    nb = json.loads(COLAB_NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "trainer/train_full_sft.py" in all_src
    assert "eval/eval_sft.py" in all_src
    assert "--from_resume" in all_src
