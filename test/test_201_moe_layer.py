"""第 8 讲（201）的检查：稀疏混合专家层 MOEFeedForward、k=1 直通梯度估计（STE）、Top-k 重归一化、负载均衡辅助损失与空载专家梯度保活。

在仓库根目录运行：python -m pytest test/test_201_moe_layer.py -q
"""
import math

import torch
from torch.nn import functional as F

from model.model_minimind import MOEFeedForward, MiniMindConfig


def small_moe_config(**kwargs):
    base = dict(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        moe_intermediate_size=64,
        use_moe=True,
        num_experts=4,
        num_experts_per_tok=1,
        norm_topk_prob=True,
        router_aux_loss_coef=5e-4,
        dropout=0.0,
    )
    base.update(kwargs)
    return MiniMindConfig(**base)


def test_moe_parameter_count_and_shapes():
    cfg = MiniMindConfig(use_moe=True, num_experts=4, num_experts_per_tok=1)
    with torch.device("meta"):
        moe = MOEFeedForward(cfg)

    # 路由器 gate: 768 * 4 = 3,072；单个专家: 3 * 768 * 2432 = 5,603,328；4 个专家合计 22,413,312
    gate_params = moe.gate.weight.numel()
    experts_params = sum(p.numel() for p in moe.experts.parameters())
    assert gate_params == 3_072
    assert experts_params == 4 * 5_603_328
    assert sum(p.numel() for p in moe.parameters()) == 22_416_384

    small_moe = MOEFeedForward(small_moe_config()).eval()
    x = torch.randn(2, 5, 32)
    y = small_moe(x)
    assert y.shape == x.shape
    assert small_moe.aux_loss.item() == 0.0  # eval 模式下 aux_loss 恒为 0


def test_top1_ste_preserves_forward_scale_and_passes_gradient_to_gate():
    torch.manual_seed(42)
    # 关闭 aux_loss，单独验证主损失经 k=1 STE 向 gate 回传梯度的性质
    cfg = small_moe_config(num_experts=4, num_experts_per_tok=1, norm_topk_prob=True, router_aux_loss_coef=0.0)
    moe = MOEFeedForward(cfg).train()

    x = torch.randn(2, 3, 32, requires_grad=True)
    y = moe(x)

    # 1. 前向验证：k=1 且 norm_topk_prob=True 时，每个 token 的输出应严格等于其选中专家的原始输出（权重恒为 1.0）
    with torch.no_grad():
        x_flat = x.view(-1, 32)
        top1_idx = torch.argmax(moe.gate(x_flat), dim=-1)
        expected_flat = torch.stack([moe.experts[idx.item()](x_flat[n : n + 1]).squeeze(0) for n, idx in enumerate(top1_idx)])
    assert torch.allclose(y.view(-1, 32), expected_flat, atol=1e-6)

    # 2. 反向验证：即使关闭了 aux_loss，主任务损失依然能通过 STE 使 gate.weight 获得非零梯度
    target = torch.randn_like(y)
    main_loss = F.mse_loss(y, target)
    main_loss.backward()

    assert moe.gate.weight.grad is not None
    assert torch.isfinite(moe.gate.weight.grad).all()
    assert moe.gate.weight.grad.abs().sum().item() > 1e-6

    # 3. 验证 x_flat.detach() 阻断了 STE 近似项对输入 x 的污染：x.grad 应严格等于直接穿过选中专家的导数
    x_ref = x.detach().clone().requires_grad_(True)
    x_ref_flat = x_ref.view(-1, 32)
    y_ref_flat = torch.stack([moe.experts[idx.item()](x_ref_flat[n : n + 1]).squeeze(0) for n, idx in enumerate(top1_idx)])
    F.mse_loss(y_ref_flat.view_as(y), target).backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-6)


def test_topk_renormalization_matches_manual_weighted_sum():
    torch.manual_seed(7)
    cfg = small_moe_config(num_experts=4, num_experts_per_tok=2, norm_topk_prob=True)
    moe = MOEFeedForward(cfg).eval()

    x = torch.randn(2, 4, 32)
    y = moe(x)

    with torch.no_grad():
        x_flat = x.view(-1, 32)
        probs = F.softmax(moe.gate(x_flat).float(), dim=-1)
        top2_vals, top2_idx = torch.topk(probs, k=2, dim=-1)
        weights = top2_vals / top2_vals.sum(dim=-1, keepdim=True)
        manual = torch.zeros_like(x_flat)
        for n in range(x_flat.size(0)):
            for j in range(2):
                exp_id = top2_idx[n, j].item()
                manual[n] += weights[n, j] * moe.experts[exp_id](x_flat[n : n + 1]).squeeze(0)

    assert torch.allclose(y.view(-1, 32), manual, atol=1e-6)


def test_load_balancing_aux_loss_balanced_vs_collapsed():
    alpha = 0.01
    cfg = small_moe_config(num_experts=4, num_experts_per_tok=1, router_aux_loss_coef=alpha)
    moe = MOEFeedForward(cfg).train()

    # 构造 4 个正交单位输入 token（对应第 0..3 维为 1，其余为 0）
    x = torch.zeros(1, 4, 32)
    for i in range(4):
        x[0, i, i] = 10.0

    # 情形 A（理想均衡态，对应笔记第 3 节算例）：
    # 令 gate 把第 i 个 token 以极高置信度路由至第 i 号专家 -> f = [0.25, 0.25, 0.25, 0.25], P ≈ [0.25, 0.25, 0.25, 0.25]
    with torch.no_grad():
        moe.gate.weight.zero_()
        for i in range(4):
            moe.gate.weight[i, i] = 1.0  # 第 i 个 token 在专家 i 得分为 10，其余为 0
    _ = moe(x)
    # 理论值：α * 4 * 4 * (0.25 * 0.25) = α * 1.0 = 0.01
    assert math.isclose(moe.aux_loss.item(), alpha * 1.0, rel_tol=1e-3)

    # 情形 B（完全坍缩态，所有 token 全部挤入 0 号专家）：
    # f = [1, 0, 0, 0]，且 P_0 ≈ 1 -> α * 4 * (1 * 1) = 4 * α = 0.04（惩罚放大 E=4 倍）
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[0, :4] = 1.0  # 所有 4 个 token 在专家 0 得分均为 10，其余专家为 0
    _ = moe(x)
    assert math.isclose(moe.aux_loss.item(), alpha * 4.0, rel_tol=1e-3)


def test_unused_experts_receive_zero_gradients_in_training_for_ddp_safety():
    torch.manual_seed(0)
    cfg = small_moe_config(num_experts=4, num_experts_per_tok=1)
    moe = MOEFeedForward(cfg).train()

    # 强制令门控只选中 0 号专家，使 1、2、3 号专家完全空载
    with torch.no_grad():
        moe.gate.weight.zero_()
        moe.gate.weight[0, 0] = 100.0

    x = torch.ones(2, 3, 32)
    y = moe(x)
    loss = y.sum() + moe.aux_loss
    loss.backward()

    # 0 号被激活专家拥有非零梯度；1、2、3 号空载专家的 .grad 也必须为全 0 张量（绝不能是 None，否则 DDP 会死锁）
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in moe.experts[0].parameters())
    for idle_id in (1, 2, 3):
        for name, p in moe.experts[idle_id].named_parameters():
            assert p.grad is not None, f"空载专家 {idle_id} 的参数 {name}.grad 为 None，会导致 DDP 死锁"
            assert p.grad.abs().sum().item() == 0.0


def test_half_precision_stability_and_ste_closed_form_gradient():
    torch.manual_seed(19)
    cfg = small_moe_config(num_experts=4, num_experts_per_tok=1, router_aux_loss_coef=0.0)

    # 1. 验证 k=1 STE 下损失对门控权重 gate.weight 的梯度严格匹配解析闭式解：
    # ∂L/∂z_m = <∂L/∂y, E_{i*}(x)> * p* * (I(m == i*) - p_m)
    moe = MOEFeedForward(cfg).train()
    x = torch.randn(1, 1, 32)  # 单 token 精确比对解析公式
    y = moe(x)
    grad_out = torch.randn_like(y)
    (y * grad_out).sum().backward()

    with torch.no_grad():
        x_vec = x.view(32)
        logits = moe.gate(x_vec.unsqueeze(0)).float().squeeze(0)
        probs = F.softmax(logits, dim=-1)
        i_star = torch.argmax(probs).item()
        p_star = probs[i_star]
        e_out = moe.experts[i_star](x_vec.unsqueeze(0)).squeeze(0)
        dot_val = torch.dot(grad_out.view(32), e_out)
        indicator = F.one_hot(torch.tensor(i_star), num_classes=4).float()
        grad_z = dot_val * p_star * (indicator - probs)  # [4]
        expected_gate_grad = torch.outer(grad_z, x_vec)  # [4, 32]

    assert torch.allclose(moe.gate.weight.grad, expected_gate_grad, atol=1e-5)

    # 2. 验证 float16 半精度模型（含大幅值空载专家权重，单张量求和超过 65504）不会产生 0 * inf = NaN
    moe_fp16 = MOEFeedForward(small_moe_config()).half().train()
    with torch.no_grad():
        moe_fp16.gate.weight.zero_()
        moe_fp16.gate.weight[0, 0] = 10.0  # 仅激活 0 号专家，1..3 号专家空载
        moe_fp16.experts[1].gate_proj.weight.fill_(50.0)  # 64 * 32 * 50 = 102,400 > 65,504 (fp16 上限)

    x_fp16 = torch.ones(1, 2, 32, dtype=torch.float16)
    y_fp16 = moe_fp16(x_fp16)
    assert y_fp16.dtype == torch.float16
    assert torch.isfinite(y_fp16).all(), "float16 空载专家大权重引发了 NaN/Inf 溢出"
    (y_fp16.float().sum() + moe_fp16.aux_loss).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in moe_fp16.parameters())
