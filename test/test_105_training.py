"""第 5 讲的检查：交叉熵与梯度闭式解、余弦退火 get_lr、梯度累积等价性、梯度裁剪与 train_epoch 小数据收敛。

在仓库根目录运行：python -m pytest test/test_105_training.py -q
"""
import copy
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import trainer.train_pretrain as train_pretrain_mod
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import get_lr, init_model, setup_seed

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


def test_cross_entropy_formula_and_gradient_closed_form():
    # 1. 验证笔记第 1.2 节中的 4 词迷你词表算例
    z = torch.tensor([[1.0, 2.0, 0.0, -1.0]], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([1], dtype=torch.long)

    loss = F.cross_entropy(z, y)
    loss.backward()

    # 手算 Log-Sum-Exp 与概率 p
    m = z.detach().max()
    exp_shifted = torch.exp(z.detach() - m)
    p = exp_shifted / exp_shifted.sum()
    manual_loss = -(z.detach()[0, 1] - m) + torch.log(exp_shifted.sum())

    assert torch.allclose(loss.detach(), manual_loss, atol=1e-6)
    assert abs(loss.item() - 0.4402) < 1e-4

    one_hot = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    expected_grad = p - one_hot
    assert torch.allclose(z.grad, expected_grad, atol=1e-6)
    assert abs(z.grad.sum().item()) < 1e-6
    assert abs(z.grad[0, 1].item() - (-0.3561)) < 1e-4

    # 2. 验证带 -100 屏蔽的批量错位交叉熵梯度等于 (p - I) / N_valid
    bsz, seq_len, vocab = 2, 5, 16
    logits = torch.randn(bsz, seq_len, vocab, requires_grad=True)
    labels = torch.tensor(
        [
            [1, 4, 7, 2, -100],
            [1, 3, 2, -100, -100],
        ],
        dtype=torch.long,
    )
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    ce = F.cross_entropy(shift_logits.view(-1, vocab), shift_labels.view(-1), ignore_index=-100)
    ce.backward()

    valid_mask = shift_labels != -100
    n_valid = valid_mask.sum().item()
    probs = torch.softmax(shift_logits.detach(), dim=-1)
    manual_logits_grad = torch.zeros_like(logits)
    for b in range(bsz):
        for t in range(seq_len - 1):
            target = shift_labels[b, t].item()
            if target != -100:
                g = probs[b, t].clone()
                g[target] -= 1.0
                manual_logits_grad[b, t] = g / n_valid

    assert torch.allclose(logits.grad, manual_logits_grad, atol=1e-6)


def test_cosine_lr_schedule_values_and_monotonicity():
    lr0 = 5e-4
    total = 1000

    assert math.isclose(get_lr(0, total, lr0), lr0, rel_tol=1e-9)
    assert math.isclose(get_lr(total // 2, total, lr0), 0.55 * lr0, rel_tol=1e-9)
    assert math.isclose(get_lr(total, total, lr0), 0.10 * lr0, rel_tol=1e-9)

    vals = [get_lr(step, total, lr0) for step in range(total + 1)]
    for i in range(len(vals) - 1):
        assert vals[i] >= vals[i + 1]


def test_setup_seed_and_init_model():
    cfg = small_config()
    setup_seed(123)
    m1 = MiniMindForCausalLM(cfg)
    setup_seed(123)
    m2 = MiniMindForCausalLM(cfg)

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)

    model, tokenizer = init_model(cfg, from_weight="none", tokenizer_path=str(TOKENIZER_DIR), device="cpu")
    assert isinstance(model, MiniMindForCausalLM)
    assert len(tokenizer) == 6400


def test_gradient_accumulation_matches_large_batch():
    setup_seed(42)
    cfg = small_config()
    model_large = MiniMindForCausalLM(cfg).train()
    model_accum = copy.deepcopy(model_large).train()

    # 构造 8 条无填充定长样本（保证每个微步的有效 token 数完全一致）
    total_bsz, seq_len = 8, 10
    input_ids = torch.randint(3, cfg.vocab_size, (total_bsz, seq_len))
    labels = input_ids.clone()

    # 1. 单次大批量 (B=8) 前向与反向
    out_large = model_large(input_ids, labels=labels)
    out_large.loss.backward()

    # 2. 拆分为 K=4 个微批量 (每个 B=2)，每步损失除以 K=4 后反向累加
    accum_steps = 4
    micro_bsz = total_bsz // accum_steps
    for i in range(accum_steps):
        start = i * micro_bsz
        end = start + micro_bsz
        out_micro = model_accum(input_ids[start:end], labels=labels[start:end])
        (out_micro.loss / accum_steps).backward()

    for (name, p_large), (_, p_accum) in zip(model_large.named_parameters(), model_accum.named_parameters()):
        assert torch.allclose(p_large.grad, p_accum.grad, atol=1e-5), f"{name} 梯度不一致"


def test_gradient_clipping_norm_and_direction():
    setup_seed(0)
    cfg = small_config()
    model = MiniMindForCausalLM(cfg).train()
    input_ids = torch.randint(3, cfg.vocab_size, (2, 8))
    out = model(input_ids, labels=input_ids)
    # 故意将损失放大 100 倍，使梯度全局范数远超 1.0
    (out.loss * 100.0).backward()

    orig_vec = torch.cat([p.grad.detach().flatten().clone() for p in model.parameters()])
    orig_norm = orig_vec.norm(2).item()
    assert orig_norm > 5.0

    max_norm = 1.0
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    clipped_vec = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
    clipped_norm = clipped_vec.norm(2).item()

    assert abs(clipped_norm - max_norm) < 1e-5
    cos_sim = F.cosine_similarity(orig_vec.double().unsqueeze(0), clipped_vec.double().unsqueeze(0)).item()
    assert abs(cos_sim - 1.0) < 1e-6
    scale = max_norm / (orig_norm + 1e-6)
    assert torch.allclose(clipped_vec, orig_vec * scale, atol=1e-5)


def test_train_epoch_overfits_small_dataset(tmp_path):
    setup_seed(7)
    cfg = small_config()
    model = MiniMindForCausalLM(cfg).train()
    lr0 = 1e-2
    optimizer = optim.AdamW(model.parameters(), lr=lr0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    # 构造 4 条固定规律的短序列样本，批量大小 B=2，累积步数 K=2
    seq = torch.tensor(
        [
            [1, 10, 20, 30, 40, 2, 0, 0],
            [1, 10, 20, 30, 40, 2, 0, 0],
            [1, 50, 60, 70, 80, 2, 0, 0],
            [1, 50, 60, 70, 80, 2, 0, 0],
        ],
        dtype=torch.long,
    )
    lbl = seq.clone()
    lbl[seq == 0] = -100

    with torch.no_grad():
        init_loss = model(seq, labels=lbl).loss.item()
    assert init_loss > 7.5

    ds = TensorDataset(seq, lbl)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    save_dir = tmp_path / "out"
    ckp_dir = tmp_path / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = 35
    train_pretrain_mod.args = SimpleNamespace(
        device="cpu",
        epochs=epochs,
        learning_rate=lr0,
        accumulation_steps=2,
        grad_clip=1.0,
        log_interval=100,
        save_interval=1000,
        use_moe=0,
        save_dir=str(save_dir),
        checkpoint_dir=str(ckp_dir),
        save_weight="pretrain_test",
    )
    train_pretrain_mod.lm_config = cfg
    train_pretrain_mod.model = model
    train_pretrain_mod.optimizer = optimizer
    train_pretrain_mod.autocast_ctx = nullcontext()
    train_pretrain_mod.scaler = scaler

    for ep in range(epochs):
        train_pretrain_mod.train_epoch(ep, loader, len(loader), start_step=0, wandb=None)

    with torch.no_grad():
        final_loss = model(seq, labels=lbl).loss.item()

    assert final_loss < 1.0
    # 最后一步学习率应衰减至 0.1 * lr0
    assert math.isclose(optimizer.param_groups[0]["lr"], 0.1 * lr0, rel_tol=1e-6)

