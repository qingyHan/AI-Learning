"""第 2 讲的检查：RMSNorm、RoPE、GQA、因果 mask 与 SwiGLU。

在仓库根目录运行：python -m pytest test/test_102_attention.py -q
"""
import math

import pytest
import torch
from torch.nn import functional as F

from model.model_minimind import (
    Attention,
    FeedForward,
    MiniMindConfig,
    RMSNorm,
    apply_rotary_pos_emb,
    precompute_freqs_cis,
    repeat_kv,
)


def small_config(**kwargs):
    base = dict(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        dropout=0.0,
        flash_attn=False,
    )
    base.update(kwargs)
    return MiniMindConfig(**base)


def test_rmsnorm_matches_formula_and_rms_near_one():
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-6)
    x = torch.randn(4, 7, 16) * 5
    y = norm(x)
    variance = x.float().pow(2).mean(-1, keepdim=True)
    expected = (x.float() * torch.rsqrt(variance + norm.eps) * norm.weight).type_as(x)
    assert y.shape == x.shape
    assert torch.allclose(y, expected, atol=1e-6)
    rms = y.pow(2).mean(-1).sqrt()
    assert torch.all(rms > 0.999)


def test_attention_qk_norm_uses_config_eps():
    attn = Attention(small_config())
    assert attn.q_norm.eps == 1e-6
    assert attn.k_norm.eps == 1e-6
    assert attn.q_norm.weight.shape == (8,)


def test_rope_frequency_formula_and_duplicated_halves():
    dim = 96
    base = 1e6
    cos, sin = precompute_freqs_cis(dim, end=8, rope_base=base)
    assert cos.shape == (8, dim)
    assert torch.equal(cos[:, : dim // 2], cos[:, dim // 2 :])
    assert torch.equal(sin[:, : dim // 2], sin[:, dim // 2 :])
    # 位置 0 的角度为 0，旋转是恒等
    assert torch.allclose(cos[0], torch.ones(dim), atol=1e-6)
    assert torch.allclose(sin[0], torch.zeros(dim), atol=1e-6)
    # θ_i = base^{-2i/dim}，位置 t 的角度为 t·θ_i
    for i in (0, 1, 17):
        theta = base ** (-(2 * i) / dim)
        t = torch.arange(8).float()
        assert torch.allclose(cos[:, i], torch.cos(t * theta), atol=1e-6)
        assert torch.allclose(sin[:, i], torch.sin(t * theta), atol=1e-6)


def test_rope_inner_product_depends_only_on_relative_position():
    torch.manual_seed(0)
    dim = 16
    cos, sin = precompute_freqs_cis(dim, end=40, rope_base=1e6)
    q = torch.randn(1, 1, 1, dim)
    k = torch.randn(1, 1, 1, dim)

    def rotated(vec, pos):
        out, _ = apply_rotary_pos_emb(vec, vec, cos[pos : pos + 1], sin[pos : pos + 1])
        return out

    def dot(m, n):
        return (rotated(q, m) * rotated(k, n)).sum()

    # 相对位移同为 3
    assert torch.allclose(dot(2, 5), dot(10, 13), atol=1e-5)
    # ⟨R_m q, R_n k⟩ = ⟨q, R_{n-m} k⟩，位置 0 的旋转是恒等
    assert torch.allclose(dot(2, 5), dot(0, 3), atol=1e-5)
    # 相对位移不同，内积一般不同
    assert not torch.allclose(dot(2, 5), dot(2, 6), atol=1e-4)


def test_rope_scaling_none_is_base_and_dict_changes_angles():
    base_cos, _ = precompute_freqs_cis(32, end=16, rope_base=1e4, rope_scaling=None)
    theta0 = 1e4 ** 0
    assert torch.allclose(base_cos[:, 0], torch.cos(torch.arange(16).float() * theta0), atol=1e-5)
    scaled_cos, _ = precompute_freqs_cis(
        32,
        end=16,
        rope_base=1e4,
        rope_scaling={
            "factor": 16,
            "max_position_embeddings": 8,
            "beta_fast": 32,
            "beta_slow": 1,
            "attention_factor": 1.0,
        },
    )
    assert scaled_cos.shape == base_cos.shape
    assert not torch.allclose(base_cos, scaled_cos, atol=1e-5)


def test_repeat_kv_duplicates_each_head():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 4, 8)
    y = repeat_kv(x, 2)
    assert y.shape == (2, 5, 8, 8)
    assert torch.equal(y[:, :, 0::2], x)
    assert torch.equal(y[:, :, 1::2], x)
    assert torch.equal(repeat_kv(x, 1), x)


def test_feedforward_shape_and_swiglu_formula():
    torch.manual_seed(0)
    config = small_config()
    ff = FeedForward(config)
    x = torch.randn(2, 6, config.hidden_size)
    y = ff(x)
    manual = ff.down_proj(F.silu(ff.gate_proj(x)) * ff.up_proj(x))
    assert y.shape == x.shape
    assert ff.gate_proj.out_features == config.intermediate_size
    assert ff.gate_proj.bias is None
    assert torch.allclose(y, manual, atol=1e-6)


def _positions(config, seq_len):
    cos, sin = precompute_freqs_cis(config.head_dim, end=seq_len, rope_base=config.rope_theta)
    return cos, sin


@pytest.mark.parametrize("flash_attn", [False, True])
def test_attention_shape_and_future_tokens_do_not_affect_earlier_outputs(flash_attn):
    torch.manual_seed(0)
    config = small_config(flash_attn=flash_attn)
    attn = Attention(config).eval()
    bsz, seq_len = 2, 6
    x = torch.randn(bsz, seq_len, config.hidden_size)
    y, past = attn(x, _positions(config, seq_len))
    assert y.shape == x.shape
    assert past is None

    _, cached = attn(x, _positions(config, seq_len), use_cache=True)
    assert cached[0].shape == (bsz, seq_len, config.num_key_value_heads, config.head_dim)
    assert cached[1].shape == cached[0].shape

    x2 = x.clone()
    x2[:, 4:] = torch.randn(bsz, seq_len - 4, config.hidden_size)
    y2, _ = attn(x2, _positions(config, seq_len))
    assert torch.allclose(y[:, :4], y2[:, :4], atol=1e-5)
    assert not torch.allclose(y[:, 4:], y2[:, 4:], atol=1e-4)


def test_all_ones_padding_mask_matches_no_mask():
    torch.manual_seed(0)
    config = small_config(flash_attn=False)
    attn = Attention(config).eval()
    x = torch.randn(2, 5, config.hidden_size)
    pos = _positions(config, 5)
    y, _ = attn(x, pos)
    mask = torch.ones(2, 5)
    y_mask, _ = attn(x, pos, attention_mask=mask)
    assert torch.allclose(y, y_mask, atol=1e-5)


def test_padding_mask_zeros_ignore_masked_key_positions():
    torch.manual_seed(0)
    config = small_config(flash_attn=False)
    attn = Attention(config).eval()
    x1 = torch.randn(1, 5, config.hidden_size)
    x2 = x1.clone()
    x2[:, 4, :] = torch.randn(1, config.hidden_size) * 10
    pos = _positions(config, 5)
    # 屏蔽位置 4，修改位置 4 的输入不应影响位置 0..3 的输出
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
    y1, _ = attn(x1, pos, attention_mask=mask)
    y2, _ = attn(x2, pos, attention_mask=mask)
    assert torch.allclose(y1[:, :4], y2[:, :4], atol=1e-5)


def test_kv_cache_incremental_matches_full_sequence():
    torch.manual_seed(0)
    config = small_config(flash_attn=False)
    attn = Attention(config).eval()
    x = torch.randn(2, 6, config.hidden_size)
    cos, sin = _positions(config, 6)
    y_full, _ = attn(x, (cos, sin), use_cache=False)

    # 先跑前 4 个位置并保存缓存，再跑后 2 个位置并传入缓存
    y_part1, past_kv = attn(x[:, :4], (cos[:4], sin[:4]), use_cache=True)
    y_part2, past_kv2 = attn(x[:, 4:], (cos[4:6], sin[4:6]), past_key_value=past_kv, use_cache=True)
    assert past_kv2[0].shape == (2, 6, config.num_key_value_heads, config.head_dim)
    assert torch.allclose(y_full[:, :4], y_part1, atol=1e-5)
    assert torch.allclose(y_full[:, 4:], y_part2, atol=1e-5)


def test_worked_example_in_note():
    q = torch.tensor([1.0, 1.0, 0.0]).unsqueeze(1)
    k = torch.tensor([0.0, 1.0, 5.0]).unsqueeze(1)
    v = torch.tensor([10.0, 40.0, 90.0]).unsqueeze(1)
    scores = q @ k.T
    mask = torch.full((3, 3), float("-inf")).triu(1)
    weights = F.softmax(scores + mask, dim=-1)
    out = (weights @ v).squeeze(-1)
    expected = torch.tensor([10.0, (10.0 + 40.0 * math.e) / (1.0 + math.e), 140.0 / 3.0])
    assert torch.allclose(out, expected, atol=1e-5)

