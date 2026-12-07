"""第 12 讲的检查：带预热的余弦学习率、基座热启动与主权重精度、Dense/MoE 双模式 SFT 端到端与断点续训。

在仓库根目录运行：python -m pytest test/test_302_sft_trainer.py -q
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import get_lr, init_model, setup_seed

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "model"
SFT_SCRIPT = ROOT / "trainer" / "train_full_sft.py"


def write_mini_sft_jsonl(path: Path, count: int = 8):
    records = []
    for i in range(count):
        records.append(
            {
                "conversations": [
                    {"role": "user", "content": f"问题编号 {i}：什么是监督微调？"},
                    {
                        "role": "assistant",
                        "content": f"回答编号 {i}：监督微调利用对话样本教会模型按指令作答。",
                        "reasoning_content": "先明确定义，再说明作用。",
                    },
                ]
            }
        )
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def test_get_lr_with_and_without_warmup():
    lr = 1e-5
    total = 100

    # warmup_ratio=0 时与经典余弦公式完全一致
    assert math.isclose(get_lr(0, total, lr, 0.0), lr, rel_tol=1e-9)
    assert math.isclose(get_lr(50, total, lr, 0.0), 0.55 * lr, rel_tol=1e-9)
    assert math.isclose(get_lr(100, total, lr, 0.0), 0.1 * lr, rel_tol=1e-9)

    # warmup_ratio=0.1 时前 10 步线性爬升至 lr，随后余弦衰减至 0.1 * lr
    assert math.isclose(get_lr(0, total, lr, 0.1), 0.0, abs_tol=1e-12)
    assert math.isclose(get_lr(5, total, lr, 0.1), 0.5 * lr, rel_tol=1e-9)
    assert math.isclose(get_lr(10, total, lr, 0.1), lr, rel_tol=1e-9)
    assert math.isclose(get_lr(55, total, lr, 0.1), 0.55 * lr, rel_tol=1e-9)
    assert math.isclose(get_lr(100, total, lr, 0.1), 0.1 * lr, rel_tol=1e-9)


def test_init_model_warm_start_and_fp32_master_weights(tmp_path):
    setup_seed(11)
    cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, use_moe=False)
    base_model = MiniMindForCausalLM(cfg)
    save_dir = tmp_path / "out"
    save_dir.mkdir()
    base_path = save_dir / "pretrain_64.pth"
    # 模拟预训练脚本以 float16 保存推理权重
    torch.save({k: v.half().cpu() for k, v in base_model.state_dict().items()}, base_path)

    loaded_model, tok = init_model(
        cfg,
        from_weight="pretrain",
        tokenizer_path=str(TOKENIZER_DIR),
        save_dir=str(save_dir),
        device="cpu",
    )
    assert len(tok) == 6400
    # 验证加载后所有参数均保持 float32 主权重，且数值与 fp16 权重精确对齐
    for name, param in loaded_model.named_parameters():
        assert param.dtype == torch.float32
        expected = base_model.state_dict()[name].half().float()
        assert torch.allclose(param.data, expected, atol=1e-6)


def test_train_full_sft_dense_and_moe_smoke_cli(tmp_path):
    data_file = tmp_path / "mini_sft.jsonl"
    write_mini_sft_jsonl(data_file, count=6)

    for use_moe in (0, 1):
        suffix = "_moe" if use_moe else ""
        save_dir = tmp_path / f"out_{use_moe}"
        ckp_dir = tmp_path / f"ckp_{use_moe}"
        save_dir.mkdir()
        ckp_dir.mkdir()

        # 先构造一份迷你预训练基座权重，验证热启动链路
        setup_seed(42)
        cfg = MiniMindConfig(hidden_size=64, num_hidden_layers=2, use_moe=bool(use_moe))
        base_model = MiniMindForCausalLM(cfg)
        torch.save(
            {k: v.half().cpu() for k, v in base_model.state_dict().items()},
            save_dir / f"pretrain_64{suffix}.pth",
        )

        cmd = [
            sys.executable,
            str(SFT_SCRIPT),
            "--data_path", str(data_file),
            "--tokenizer_path", str(TOKENIZER_DIR),
            "--save_dir", str(save_dir),
            "--checkpoint_dir", str(ckp_dir),
            "--save_weight", "full_sft",
            "--from_weight", "pretrain",
            "--hidden_size", "64",
            "--num_hidden_layers", "2",
            "--use_moe", str(use_moe),
            "--max_seq_len", "64",
            "--epochs", "1",
            "--batch_size", "2",
            "--accumulation_steps", "1",
            "--learning_rate", "1e-4",
            "--warmup_ratio", "0.2",
            "--log_interval", "1",
            "--save_interval", "2",
            "--num_workers", "0",
            "--device", "cpu",
            "--dtype", "bfloat16",
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
        assert "Epoch:[1/1](3/3)" in res.stdout

        out_weight = save_dir / f"full_sft_64{suffix}.pth"
        resume_ckp = ckp_dir / f"full_sft_64{suffix}_resume.pth"
        assert out_weight.exists()
        assert resume_ckp.exists()

        # 确认微调确实更新了基座权重
        after_sd = torch.load(out_weight, map_location="cpu", weights_only=True)
        before_sd = torch.load(save_dir / f"pretrain_64{suffix}.pth", map_location="cpu", weights_only=True)
        diff = sum((after_sd[k].float() - before_sd[k].float()).abs().sum().item() for k in after_sd)
        assert diff > 0.0


def test_train_full_sft_resume_consistency(tmp_path):
    data_file = tmp_path / "resume_sft.jsonl"
    write_mini_sft_jsonl(data_file, count=6)

    save_dir = tmp_path / "out_resume"
    ckp_dir = tmp_path / "ckp_resume"
    save_dir.mkdir()
    ckp_dir.mkdir()

    # 第 1 段：先跑完 1 轮并保存检查点
    base_cmd = [
        sys.executable,
        str(SFT_SCRIPT),
        "--data_path", str(data_file),
        "--tokenizer_path", str(TOKENIZER_DIR),
        "--save_dir", str(save_dir),
        "--checkpoint_dir", str(ckp_dir),
        "--save_weight", "full_sft",
        "--from_weight", "none",
        "--hidden_size", "64",
        "--num_hidden_layers", "2",
        "--use_moe", "0",
        "--max_seq_len", "64",
        "--batch_size", "2",
        "--accumulation_steps", "1",
        "--learning_rate", "1e-4",
        "--log_interval", "1",
        "--save_interval", "2",
        "--num_workers", "0",
        "--device", "cpu",
        "--dtype", "bfloat16",
    ]
    subprocess.run(base_cmd + ["--epochs", "1", "--from_resume", "0"], cwd=str(ROOT), capture_output=True, text=True, check=True)

    # 手动将检查点回拨到 epoch=0, step=1，模拟第 1 轮第 1 步后意外中断
    ckp_path = ckp_dir / "full_sft_64_resume.pth"
    ckp_data = torch.load(ckp_path, map_location="cpu", weights_only=False)
    ckp_data["epoch"] = 0
    ckp_data["step"] = 1
    torch.save(ckp_data, ckp_path)

    # 第 2 段：启用 --from_resume 1 续训，应跳过第 1 步，从 step 2 开始跑完本轮
    res = subprocess.run(base_cmd + ["--epochs", "1", "--from_resume", "1"], cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "跳过前1个step，从step 2开始" in res.stdout
    assert "Epoch:[1/1](2/3)" in res.stdout
    assert "Epoch:[1/1](3/3)" in res.stdout
    assert "Epoch:[1/1](1/3)" not in res.stdout
