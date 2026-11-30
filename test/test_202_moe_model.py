"""第 9 讲（202）的检查：MoE 模型组装、四本参数与缓存账目、跨层 aux_loss 汇总、双路梯度分工与 --use_moe 1 训练续训闭环。

在仓库根目录运行：python -m pytest test/test_202_moe_model.py -q
"""
import json
import math
import subprocess
import sys

import torch
from torch import optim
from torch.utils.data import DataLoader, TensorDataset

from model.model_minimind import (
    MOEFeedForward,
    MiniMindBlock,
    MiniMindConfig,
    MiniMindForCausalLM,
)
from trainer.trainer_utils import SkipBatchSampler, get_lr, get_model_params, lm_checkpoint, setup_seed


def small_moe_model_config(**kwargs):
    base = dict(
        vocab_size=6400,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_intermediate_size=128,
        use_moe=True,
        num_experts=4,
        num_experts_per_tok=1,
        norm_topk_prob=True,
        router_aux_loss_coef=5e-4,
        max_position_embeddings=128,
        dropout=0.0,
        flash_attn=False,
    )
    base.update(kwargs)
    return MiniMindConfig(**base)


def test_moe_four_ledgers_and_get_model_params(capsys):
    moe_cfg = MiniMindConfig(use_moe=True, num_experts=4, num_experts_per_tok=1)
    with torch.device("meta"):
        block = MiniMindBlock(0, moe_cfg)
        moe_model = MiniMindForCausalLM(moe_cfg)

    # 1. 单层 MiniMindBlock（use_moe=True）精确账目
    assert isinstance(block.mlp, MOEFeedForward)
    attn_params = sum(p.numel() for p in block.self_attn.parameters())
    norm_params = block.input_layernorm.weight.numel() + block.post_attention_layernorm.weight.numel()
    mlp_params = sum(p.numel() for p in block.mlp.parameters())
    assert attn_params == 1_769_664
    assert norm_params == 1_536
    assert mlp_params == 22_416_384  # 3,072 (gate) + 4 * 5,603,328 (experts)
    assert sum(p.numel() for p in block.parameters()) == 24_187_584

    # 2. 8 层全模型总参数量与激活参数量精确账目
    total_params = sum(p.numel() for p in moe_model.parameters())
    all_experts_params = sum(
        p.numel() for name, p in moe_model.named_parameters() if ".mlp.experts." in name
    )
    single_expert_across_layers = sum(
        p.numel() for name, p in moe_model.named_parameters() if "mlp.experts.0." in name
    )
    active_params = total_params - single_expert_across_layers * (moe_cfg.num_experts - moe_cfg.num_experts_per_tok)

    assert total_params == 198_416_640  # 4,915,200 + 8 * 24,187,584 + 768
    assert all_experts_params == 179_306_496  # 8 * 4 * 5,603,328（占全模型 90.37%）
    assert active_params == 63_936_768  # Dense 63,912,192 + 8 层门控 24,576

    # state_dict 包含共享词嵌入的两个键（model.embed_tokens.weight 与 lm_head.weight）
    serialized_numel = sum(t.numel() for t in moe_model.state_dict().values())
    assert serialized_numel == total_params + 6400 * 768 == 203_331_840

    # 3. 核对 get_model_params 在 MoE 与 Dense 下的格式化日志输出
    get_model_params(moe_model, moe_cfg)
    moe_log = capsys.readouterr().out.strip()
    assert moe_log == "Model Params: 198.42M-A63.94M"

    dense_cfg = MiniMindConfig(use_moe=False)
    with torch.device("meta"):
        dense_model = MiniMindForCausalLM(dense_cfg)
    assert sum(p.numel() for p in dense_model.parameters()) == 63_912_192
    get_model_params(dense_model, dense_cfg)
    dense_log = capsys.readouterr().out.strip()
    assert dense_log == "Model Params: 63.91M"


def test_cross_layer_aux_loss_aggregation_train_and_eval():
    torch.manual_seed(11)
    cfg = small_moe_model_config(num_hidden_layers=4, router_aux_loss_coef=1e-2)
    model = MiniMindForCausalLM(cfg)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 9))
    labels = input_ids.clone()

    # 训练模式下：模型返回的 aux_loss 应严格等于全部 4 层 layer.mlp.aux_loss 之和，且大于 0
    model.train()
    out_train = model(input_ids, labels=labels)
    manual_sum = sum(layer.mlp.aux_loss for layer in model.model.layers)
    assert out_train.aux_loss.item() > 0.0
    assert torch.allclose(out_train.aux_loss, manual_sum, atol=1e-7)
    assert abs(out_train.loss.item() - math.log(cfg.vocab_size)) < 0.5

    # 评估模式下：每层及汇总后的 aux_loss 均恒为 0
    model.eval()
    out_eval = model(input_ids)
    assert out_eval.aux_loss.item() == 0.0

    # 稠密模型（use_moe=False）在训练模式下 aux_loss 亦恒为 0
    dense_model = MiniMindForCausalLM(small_moe_model_config(use_moe=False)).train()
    out_dense = dense_model(input_ids, labels=labels)
    assert out_dense.aux_loss.item() == 0.0


def test_moe_incremental_kv_cache_matches_full_and_has_zero_moe_overhead():
    torch.manual_seed(23)
    moe_cfg = small_moe_model_config(num_experts=4, num_experts_per_tok=2)
    dense_cfg = small_moe_model_config(use_moe=False)
    moe_model = MiniMindForCausalLM(moe_cfg).eval()
    dense_model = MiniMindForCausalLM(dense_cfg).eval()

    bsz, seq_len = 2, 7
    input_ids = torch.randint(0, moe_cfg.vocab_size, (bsz, seq_len))

    # 全序列无缓存前向与 logits_to_keep=1 切片核对
    out_full = moe_model(input_ids, use_cache=False)
    out_last = moe_model(input_ids, logits_to_keep=1)
    assert out_last.logits.shape == (bsz, 1, moe_cfg.vocab_size)
    assert torch.allclose(out_last.logits, out_full.logits[:, -1:, :], atol=1e-5)

    # 分两段增量 KV Cache 推理（前 4 个位置 + 后 3 个位置）应与全序列逐元素一致
    step1 = moe_model(input_ids[:, :4], use_cache=True)
    step2 = moe_model(input_ids[:, 4:], past_key_values=step1.past_key_values, use_cache=True)
    assert torch.allclose(out_full.logits[:, :4, :], step1.logits, atol=1e-5)
    assert torch.allclose(out_full.logits[:, 4:, :], step2.logits, atol=1e-5)

    # KV Cache 仅由注意力层决定，形状与元素总数同稠密模型完全相等（零增长）
    dense_step = dense_model(input_ids, use_cache=True)
    moe_kv_numel = sum(k.numel() + v.numel() for k, v in step2.past_key_values)
    dense_kv_numel = sum(k.numel() + v.numel() for k, v in dense_step.past_key_values)
    expected_per_tok = 2 * moe_cfg.num_hidden_layers * moe_cfg.num_key_value_heads * moe_cfg.head_dim
    assert moe_kv_numel == dense_kv_numel == bsz * seq_len * expected_per_tok


def test_dual_loss_backward_roles_and_idle_expert_grad_safety():
    torch.manual_seed(31)
    cfg = small_moe_model_config(num_hidden_layers=2, num_experts=4, num_experts_per_tok=1, router_aux_loss_coef=1e-2)
    model = MiniMindForCausalLM(cfg).train()

    # 仅输入 B=1, T=2 共 2 个位置（k=1）：在 E=4 个专家中至多命中 2 个，至少有 2 个专家必然空载
    input_ids = torch.randint(0, cfg.vocab_size, (1, 2))
    last_layer = model.model.layers[-1]
    captured = {}

    def record_normed_in(_mod, args):
        captured["x_flat"] = args[0].detach().view(-1, cfg.hidden_size)

    handle = last_layer.mlp.register_forward_pre_hook(record_normed_in)
    out = model(input_ids, labels=input_ids)
    handle.remove()

    with torch.no_grad():
        picked = set(torch.argmax(last_layer.mlp.gate(captured["x_flat"]).float(), dim=-1).tolist())
    idle_ids = set(range(cfg.num_experts)) - picked
    assert len(idle_ids) >= 2

    # 1. 单独验证本层辅助损失对本层参数的作用边界：更新本层门控，绝不直接触碰本层专家参数
    last_layer.mlp.aux_loss.backward(retain_graph=True)
    assert last_layer.mlp.gate.weight.grad is not None
    assert last_layer.mlp.gate.weight.grad.abs().sum().item() > 0.0
    assert all(p.grad is None for p in last_layer.mlp.experts.parameters())

    # 2. 清零后对总损失 (loss + aux_loss) 反向传播：全模型所有参数（含空载专家）均获得有限且非 None 的梯度
    model.zero_grad(set_to_none=True)
    total_loss = out.loss + out.aux_loss
    total_loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"参数 {name} 的梯度为 None"
        assert torch.isfinite(param.grad).all(), f"参数 {name} 的梯度含非有限值"

    # 被命中的专家梯度非零，本批未命中的空载专家梯度为全 0 张量（防 DDP 同步死锁）
    for active_id in picked:
        assert any(p.grad.abs().sum().item() > 0 for p in last_layer.mlp.experts[active_id].parameters())
    for idle_id in idle_ids:
        for p in last_layer.mlp.experts[idle_id].parameters():
            assert p.grad.abs().sum().item() == 0.0


def test_moe_checkpoint_resume_step_equivalence_and_cli(tmp_path):
    cfg = small_moe_model_config(num_hidden_layers=2, router_aux_loss_coef=5e-4)
    setup_seed(77)
    all_inputs = torch.randint(3, cfg.vocab_size, (12, 10))
    ds = TensorDataset(all_inputs, all_inputs.clone())

    epochs, batch_size, lr0, seed = 1, 3, 2e-3, 42

    # 轨迹 A：不中断连续跑完 4 个 step（总损失 = res.loss + res.aux_loss）
    setup_seed(seed)
    model_a = MiniMindForCausalLM(cfg).train()
    opt_a = optim.AdamW(model_a.parameters(), lr=lr0)
    setup_seed(seed)
    indices_a = torch.randperm(len(ds)).tolist()
    loader_a = DataLoader(ds, batch_sampler=SkipBatchSampler(indices_a, batch_size, 0))
    iters_a = len(loader_a)
    losses_a = []
    for step, (inp, lbl) in enumerate(loader_a, start=1):
        lr = get_lr(step, epochs * iters_a, lr0)
        for pg in opt_a.param_groups:
            pg["lr"] = lr
        res = model_a(inp, labels=lbl)
        tot = res.loss + res.aux_loss
        losses_a.append(tot.item())
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model_a.parameters(), 1.0)
        opt_a.step()
        opt_a.zero_grad(set_to_none=True)

    # 轨迹 B：前 2 步后保存 _moe_resume.pth，重建全新 MoE 模型与优化器恢复跑完后 2 步
    setup_seed(seed)
    model_b1 = MiniMindForCausalLM(cfg).train()
    opt_b1 = optim.AdamW(model_b1.parameters(), lr=lr0)
    setup_seed(seed)
    indices_b1 = torch.randperm(len(ds)).tolist()
    loader_b1 = DataLoader(ds, batch_sampler=SkipBatchSampler(indices_b1, batch_size, 0))
    ckp_dir = tmp_path / "moe_ckp"
    losses_b = []
    for step, (inp, lbl) in enumerate(loader_b1, start=1):
        lr = get_lr(step, epochs * len(loader_b1), lr0)
        for pg in opt_b1.param_groups:
            pg["lr"] = lr
        res = model_b1(inp, labels=lbl)
        tot = res.loss + res.aux_loss
        losses_b.append(tot.item())
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model_b1.parameters(), 1.0)
        opt_b1.step()
        opt_b1.zero_grad(set_to_none=True)
        if step == 2:
            lm_checkpoint(cfg, weight="pretrain", model=model_b1, optimizer=opt_b1, epoch=0, step=step, save_dir=str(ckp_dir))
            break

    assert (ckp_dir / "pretrain_64_moe.pth").exists()
    assert (ckp_dir / "pretrain_64_moe_resume.pth").exists()

    ckp_data = lm_checkpoint(cfg, weight="pretrain", save_dir=str(ckp_dir))
    model_b2 = MiniMindForCausalLM(cfg).train()
    opt_b2 = optim.AdamW(model_b2.parameters(), lr=lr0)
    model_b2.load_state_dict(ckp_data["model"])
    opt_b2.load_state_dict(ckp_data["optimizer"])

    start_step = ckp_data["step"]
    setup_seed(seed)
    indices_b2 = torch.randperm(len(ds)).tolist()
    loader_b2 = DataLoader(ds, batch_sampler=SkipBatchSampler(indices_b2, batch_size, start_step))
    total_iters = len(loader_b2) + start_step
    for step, (inp, lbl) in enumerate(loader_b2, start=start_step + 1):
        lr = get_lr(step, epochs * total_iters, lr0)
        for pg in opt_b2.param_groups:
            pg["lr"] = lr
        res = model_b2(inp, labels=lbl)
        tot = res.loss + res.aux_loss
        losses_b.append(tot.item())
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model_b2.parameters(), 1.0)
        opt_b2.step()
        opt_b2.zero_grad(set_to_none=True)

    assert len(losses_a) == len(losses_b) == 4
    for la, lb in zip(losses_a, losses_b):
        assert abs(la - lb) < 1e-6
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b2.named_parameters()):
        assert na == nb
        assert torch.allclose(pa, pb, atol=1e-6), f"MoE 参数 {na} 在断点续训后不一致"

    # CLI 端到端验证：--use_moe 1 打印 -A 激活参数、拆分 logits_loss/aux_loss 并生成 _moe 检查点
    data_file = tmp_path / "moe_cli.jsonl"
    samples = [{"text": f"混合专家预训练命令行验证样本 {i}。"} for i in range(6)]
    data_file.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in samples), encoding="utf-8")
    cli_out, cli_ckp = tmp_path / "cli_out", tmp_path / "cli_ckp"
    proc = subprocess.run(
        [
            sys.executable,
            "trainer/train_pretrain.py",
            "--data_path", str(data_file),
            "--tokenizer_path", "./model",
            "--save_dir", str(cli_out),
            "--checkpoint_dir", str(cli_ckp),
            "--hidden_size", "64",
            "--num_hidden_layers", "2",
            "--max_seq_len", "24",
            "--use_moe", "1",
            "--epochs", "1",
            "--batch_size", "3",
            "--accumulation_steps", "1",
            "--device", "cpu",
            "--dtype", "bfloat16",
            "--num_workers", "0",
            "--log_interval", "1",
            "--save_interval", "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "-A" in proc.stdout
    assert "logits_loss:" in proc.stdout and "aux_loss:" in proc.stdout
    assert (cli_out / "pretrain_64_moe.pth").exists()
    assert (cli_ckp / "pretrain_64_moe_resume.pth").exists()
    assert list(cli_out.glob("*.tmp")) == [] and list(cli_ckp.glob("*.tmp")) == []
