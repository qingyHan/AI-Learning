"""第 6 讲的检查：SkipBatchSampler、lm_checkpoint 双文件原子保存与恢复、断点续训与不中断训练的逐元素等价性、以及完整 CLI 脚本运行。

在仓库根目录运行：python -m pytest test/test_106_checkpoint.py -q
"""
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

import trainer.train_pretrain as train_pretrain_mod
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import SkipBatchSampler, get_lr, lm_checkpoint, setup_seed

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "model"
TRAIN_SCRIPT = ROOT / "trainer" / "train_pretrain.py"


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


def test_skip_batch_sampler_skips_exact_batches():
    # 10 个样本，batch_size=3 -> 共 4 个批次：[0,1,2], [3,4,5], [6,7,8], [9]
    indices = list(range(10))
    full_sampler = SkipBatchSampler(indices, batch_size=3, skip_batches=0)
    full_batches = list(full_sampler)
    assert len(full_sampler) == 4
    assert full_batches == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]

    # 跳过前 2 个批次 -> 剩余后 2 个批次：[6,7,8], [9]
    skip2_sampler = SkipBatchSampler(indices, batch_size=3, skip_batches=2)
    skip2_batches = list(skip2_sampler)
    assert len(skip2_sampler) == 2
    assert skip2_batches == full_batches[2:]

    # 跳过全部 4 个批次 -> 空列表，长度为 0
    skip_all = SkipBatchSampler(indices, batch_size=3, skip_batches=5)
    assert len(skip_all) == 0
    assert list(skip_all) == []


def test_lm_checkpoint_atomic_save_load_and_world_size_scaling(tmp_path):
    setup_seed(42)
    cfg = small_config()
    model = MiniMindForCausalLM(cfg).train()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    # 先跑一步反向传播与更新，使 optimizer.state_dict() 中生成真实的一阶/二阶动量
    x = torch.randint(3, cfg.vocab_size, (2, 8))
    out = model(x, labels=x)
    out.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # 模拟外层包裹了 _orig_mod 外壳（类似 torch.compile）
    class DummyCompiledWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

    wrapped_model = DummyCompiledWrapper(model)

    save_dir = tmp_path / "ckp"
    lm_checkpoint(
        cfg,
        weight="pretrain",
        model=wrapped_model,
        optimizer=optimizer,
        scaler=scaler,
        epoch=1,
        step=12,
        save_dir=str(save_dir),
    )

    ckp_file = save_dir / f"pretrain_{cfg.hidden_size}.pth"
    resume_file = save_dir / f"pretrain_{cfg.hidden_size}_resume.pth"
    assert ckp_file.exists()
    assert resume_file.exists()
    # 验证无 .tmp 临时文件残留
    assert list(save_dir.glob("*.tmp")) == []

    # 验证轻量权重文件为 float16 且键名已剥离 _orig_mod 前缀
    half_weights = torch.load(ckp_file, map_location="cpu", weights_only=True)
    assert all(not k.startswith("_orig_mod.") for k in half_weights.keys())
    assert all(v.dtype == torch.float16 for v in half_weights.values())

    # 验证读取恢复分支
    ckp_data = lm_checkpoint(cfg, weight="pretrain", save_dir=str(save_dir))
    assert ckp_data is not None
    assert ckp_data["epoch"] == 1
    assert ckp_data["step"] == 12

    model_loaded = MiniMindForCausalLM(cfg)
    optimizer_loaded = optim.AdamW(model_loaded.parameters(), lr=1e-3)
    model_loaded.load_state_dict(ckp_data["model"])
    optimizer_loaded.load_state_dict(ckp_data["optimizer"])

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), model_loaded.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)

    # 验证优化器一阶动量 exp_avg 与二阶动量 exp_avg_sq 逐元素相等
    orig_opt_state = optimizer.state_dict()["state"]
    load_opt_state = optimizer_loaded.state_dict()["state"]
    assert len(orig_opt_state) == len(load_opt_state) > 0
    for k in orig_opt_state:
        assert torch.equal(orig_opt_state[k]["exp_avg"], load_opt_state[k]["exp_avg"])
        assert torch.equal(orig_opt_state[k]["exp_avg_sq"], load_opt_state[k]["exp_avg_sq"])

    # 验证保存时 world_size=4、恢复时单卡 world_size=1 的步数自动折算 (12 * 4 // 1 = 48)
    raw_resume = torch.load(resume_file, map_location="cpu", weights_only=False)
    raw_resume["world_size"] = 4
    torch.save(raw_resume, resume_file)
    scaled_data = lm_checkpoint(cfg, weight="pretrain", save_dir=str(save_dir))
    assert scaled_data["step"] == 48


def test_resume_training_matches_uninterrupted_step_by_step(tmp_path):
    cfg = small_config()
    # 构造 12 条样本，batch_size=3 -> 一轮共 4 个批次
    setup_seed(99)
    all_inputs = torch.randint(3, cfg.vocab_size, (12, 10))
    all_labels = all_inputs.clone()
    ds = TensorDataset(all_inputs, all_labels)

    epochs = 1
    batch_size = 3
    lr0 = 2e-3
    seed = 42

    # ========== 轨迹 A：不中断连续跑完 4 个 step ==========
    setup_seed(seed)
    model_a = MiniMindForCausalLM(cfg).train()
    opt_a = optim.AdamW(model_a.parameters(), lr=lr0)
    scaler_a = torch.amp.GradScaler("cpu", enabled=False)

    setup_seed(seed + 0)
    indices_a = torch.randperm(len(ds)).tolist()
    loader_a = DataLoader(ds, batch_sampler=SkipBatchSampler(indices_a, batch_size, 0))

    losses_a = []
    iters_a = len(loader_a)
    for step, (inp, lbl) in enumerate(loader_a, start=1):
        lr = get_lr(step, epochs * iters_a, lr0)
        for pg in opt_a.param_groups:
            pg["lr"] = lr
        res = model_a(inp, labels=lbl)
        losses_a.append(res.loss.item())
        scaler_a.scale(res.loss).backward()
        scaler_a.unscale_(opt_a)
        torch.nn.utils.clip_grad_norm_(model_a.parameters(), 1.0)
        scaler_a.step(opt_a)
        scaler_a.update()
        opt_a.zero_grad(set_to_none=True)

    # ========== 轨迹 B：跑完前 2 个 step 后保存断点，重建后再续训第 3、4 步 ==========
    setup_seed(seed)
    model_b1 = MiniMindForCausalLM(cfg).train()
    opt_b1 = optim.AdamW(model_b1.parameters(), lr=lr0)
    scaler_b1 = torch.amp.GradScaler("cpu", enabled=False)

    setup_seed(seed + 0)
    indices_b1 = torch.randperm(len(ds)).tolist()
    loader_b1 = DataLoader(ds, batch_sampler=SkipBatchSampler(indices_b1, batch_size, 0))

    losses_b = []
    ckp_dir = tmp_path / "resume_test"
    for step, (inp, lbl) in enumerate(loader_b1, start=1):
        lr = get_lr(step, epochs * len(loader_b1), lr0)
        for pg in opt_b1.param_groups:
            pg["lr"] = lr
        res = model_b1(inp, labels=lbl)
        losses_b.append(res.loss.item())
        scaler_b1.scale(res.loss).backward()
        scaler_b1.unscale_(opt_b1)
        torch.nn.utils.clip_grad_norm_(model_b1.parameters(), 1.0)
        scaler_b1.step(opt_b1)
        scaler_b1.update()
        opt_b1.zero_grad(set_to_none=True)
        if step == 2:
            lm_checkpoint(cfg, weight="pretrain", model=model_b1, optimizer=opt_b1, scaler=scaler_b1, epoch=0, step=step, save_dir=str(ckp_dir))
            break

    # 模拟进程重启：创建全新的模型与优化器，从检查点加载恢复并跳过前 2 个批次
    ckp_data = lm_checkpoint(cfg, weight="pretrain", save_dir=str(ckp_dir))
    assert ckp_data["epoch"] == 0 and ckp_data["step"] == 2

    model_b2 = MiniMindForCausalLM(cfg).train()
    opt_b2 = optim.AdamW(model_b2.parameters(), lr=lr0)
    scaler_b2 = torch.amp.GradScaler("cpu", enabled=False)
    model_b2.load_state_dict(ckp_data["model"])
    opt_b2.load_state_dict(ckp_data["optimizer"])
    scaler_b2.load_state_dict(ckp_data["scaler"])

    start_step = ckp_data["step"]
    setup_seed(seed + 0)
    indices_b2 = torch.randperm(len(ds)).tolist()
    sampler_b2 = SkipBatchSampler(indices_b2, batch_size, skip_batches=start_step)
    loader_b2 = DataLoader(ds, batch_sampler=sampler_b2)
    total_iters = len(loader_b2) + start_step

    for step, (inp, lbl) in enumerate(loader_b2, start=start_step + 1):
        lr = get_lr(step, epochs * total_iters, lr0)
        for pg in opt_b2.param_groups:
            pg["lr"] = lr
        res = model_b2(inp, labels=lbl)
        losses_b.append(res.loss.item())
        scaler_b2.scale(res.loss).backward()
        scaler_b2.unscale_(opt_b2)
        torch.nn.utils.clip_grad_norm_(model_b2.parameters(), 1.0)
        scaler_b2.step(opt_b2)
        scaler_b2.update()
        opt_b2.zero_grad(set_to_none=True)

    # 核对 4 步损失与最终全部参数权重逐元素相等
    assert len(losses_a) == len(losses_b) == 4
    for la, lb in zip(losses_a, losses_b):
        assert abs(la - lb) < 1e-6

    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b2.named_parameters()):
        assert na == nb
        assert torch.allclose(pa, pb, atol=1e-6), f"参数 {na} 在续训后不一致"


def test_run_full_train_pretrain_script_via_cli(tmp_path):
    data_path = tmp_path / "mini.jsonl"
    with data_path.open("w", encoding="utf-8") as f:
        for i in range(8):
            f.write(json.dumps({"text": f"今天天气很好，这是第 {i} 条用于测试预训练脚本的短文本样本。"}, ensure_ascii=False) + "\n")

    out_dir = tmp_path / "out"
    ckp_dir = tmp_path / "checkpoints"

    base_cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--save_dir", str(out_dir),
        "--checkpoint_dir", str(ckp_dir),
        "--tokenizer_path", str(TOKENIZER_DIR),
        "--data_path", str(data_path),
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--hidden_size", "64",
        "--num_hidden_layers", "2",
        "--max_seq_len", "24",
        "--batch_size", "4",
        "--accumulation_steps", "1",
        "--num_workers", "0",
        "--log_interval", "1",
        "--save_interval", "1",
    ]

    # 1. 先跑 1 个 epoch
    res1 = subprocess.run(base_cmd + ["--epochs", "1", "--from_resume", "0"], capture_output=True, text=True, check=False)
    assert res1.returncode == 0, f"stderr: {res1.stderr}\nstdout: {res1.stdout}"
    assert "Epoch:[1/1](2/2)" in res1.stdout
    assert (out_dir / "pretrain_64.pth").exists()
    assert (ckp_dir / "pretrain_64_resume.pth").exists()

    # 2. 修改保存的 resume 检查点模拟在第 0 轮 step=1 处中断，再用 --from_resume 1 跑完
    resume_file = ckp_dir / "pretrain_64_resume.pth"
    ckp_data = torch.load(resume_file, map_location="cpu", weights_only=False)
    ckp_data["epoch"] = 0
    ckp_data["step"] = 1
    torch.save(ckp_data, resume_file)

    res2 = subprocess.run(base_cmd + ["--epochs", "1", "--from_resume", "1"], capture_output=True, text=True, check=False)
    assert res2.returncode == 0, f"stderr: {res2.stderr}\nstdout: {res2.stdout}"
    assert "跳过前1个step，从step 2开始" in res2.stdout
    assert "Epoch:[1/1](2/2)" in res2.stdout

