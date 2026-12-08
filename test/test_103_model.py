"""第 3 讲的检查：MiniMindBlock、MiniMindModel、MiniMindForCausalLM 与 63,912,192 参数核对。

在仓库根目录运行：python -m pytest test/test_103_model.py -q
"""
import math

import torch

from model.model_minimind import (
    MiniMindBlock,
    MiniMindConfig,
    MiniMindForCausalLM,
    MiniMindModel,
)


def small_config(**kwargs):
    base = dict(
        vocab_size=6400,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=192,
        max_position_embeddings=128,
        dropout=0.0,
        flash_attn=False,
    )
    base.update(kwargs)
    return MiniMindConfig(**base)


def test_single_block_parameter_breakdown():
    config = MiniMindConfig()
    block = MiniMindBlock(0, config)

    attn_params = sum(p.numel() for p in block.self_attn.parameters())
    mlp_params = sum(p.numel() for p in block.mlp.parameters())
    norm_params = block.input_layernorm.weight.numel() + block.post_attention_layernorm.weight.numel()
    total_block_params = sum(p.numel() for p in block.parameters())

    assert attn_params == 1_769_664
    assert mlp_params == 5_603_328
    assert norm_params == 1_536
    assert total_block_params == 7_374_528


def test_full_model_parameter_count_and_weight_tying():
    config_tied = MiniMindConfig(tie_word_embeddings=True)
    model_tied = MiniMindForCausalLM(config_tied)

    # 共享权重确为同一 Parameter 对象
    assert model_tied.model.embed_tokens.weight is model_tied.lm_head.weight
    total_tied = sum(p.numel() for p in model_tied.parameters())
    assert total_tied == 63_912_192

    # 不共享权重时多出一份 6400 × 768 = 4,915,200
    config_untied = MiniMindConfig(tie_word_embeddings=False)
    model_untied = MiniMindForCausalLM(config_untied)
    assert model_untied.model.embed_tokens.weight is not model_untied.lm_head.weight
    total_untied = sum(p.numel() for p in model_untied.parameters())
    assert total_untied == 68_827_392
    assert total_untied - total_tied == 6400 * 768


def test_rope_buffers_are_non_persistent_and_auto_recompute():
    config = small_config()
    model = MiniMindForCausalLM(config)

    buffers = dict(model.model.named_buffers())
    assert "freqs_cos" in buffers and "freqs_sin" in buffers
    assert buffers["freqs_cos"].shape == (config.max_position_embeddings, config.head_dim)
    assert torch.isclose(buffers["freqs_cos"][0, 0], torch.tensor(1.0))

    # persistent=False 的缓冲区不进入 state_dict
    state_keys = set(model.state_dict().keys())
    assert not any("freqs_cos" in k or "freqs_sin" in k for k in state_keys)

    # 模拟 meta-device 初始化导致表首元变为 0，前向时应自动重算恢复
    model.model.freqs_cos.zero_()
    assert model.model.freqs_cos[0, 0].item() == 0.0
    input_ids = torch.randint(0, config.vocab_size, (1, 4))
    model(input_ids)
    assert torch.isclose(model.model.freqs_cos[0, 0], torch.tensor(1.0))


def test_forward_shapes_logits_to_keep_and_incremental_kv_cache():
    torch.manual_seed(0)
    config = small_config()
    model = MiniMindForCausalLM(config).eval()

    bsz, seq_len = 2, 7
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))

    # 全序列前向
    out_full = model(input_ids, use_cache=False)
    assert out_full.loss is None
    assert out_full.logits.shape == (bsz, seq_len, config.vocab_size)
    assert out_full.hidden_states.shape == (bsz, seq_len, config.hidden_size)
    assert all(p is None for p in out_full.past_key_values)

    # logits_to_keep=1 只计算最后一个位置的 logits
    out_last = model(input_ids, logits_to_keep=1)
    assert out_last.logits.shape == (bsz, 1, config.vocab_size)
    assert torch.allclose(out_last.logits, out_full.logits[:, -1:, :], atol=1e-5)

    # 分两步增量推理（先跑前 4 个 token，再跑后 3 个 token）与全序列结果一致
    out_step1 = model(input_ids[:, :4], use_cache=True)
    assert len(out_step1.past_key_values) == config.num_hidden_layers
    assert out_step1.past_key_values[0][0].shape == (bsz, 4, config.num_key_value_heads, config.head_dim)

    out_step2 = model(input_ids[:, 4:], past_key_values=out_step1.past_key_values, use_cache=True)
    assert out_step2.past_key_values[0][0].shape == (bsz, seq_len, config.num_key_value_heads, config.head_dim)
    assert torch.allclose(out_full.logits[:, :4, :], out_step1.logits, atol=1e-5)
    assert torch.allclose(out_full.logits[:, 4:, :], out_step2.logits, atol=1e-5)


def test_random_init_loss_near_ln_vocab_and_gradients_reach_all_params():
    torch.manual_seed(42)
    config = small_config()
    model = MiniMindForCausalLM(config).train()

    bsz, seq_len = 4, 16
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    labels = input_ids.clone()
    # 末尾两个位置设为填充标记 -100
    labels[:, -2:] = -100

    out = model(input_ids, labels=labels)
    assert out.loss is not None
    expected_loss = math.log(config.vocab_size)  # ln(6400) ≈ 8.764
    assert abs(out.loss.item() - expected_loss) < 0.35

    out.loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"参数 {name} 未收到梯度"
        assert torch.isfinite(param.grad).all(), f"参数 {name} 的梯度包含非有限值"
        assert param.grad.abs().sum().item() > 0, f"参数 {name} 的梯度全为 0"

