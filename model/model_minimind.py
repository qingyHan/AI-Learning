import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig
from transformers.activations import ACT2FN


class MiniMindConfig(PretrainedConfig):
    """MiniMind 的全部超参数。后续所有模块都从这里读取配置。"""

    model_type = "minimind"

    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)

        # ===== 与模型结构直接对应的字段 =====
        self.hidden_size = hidden_size  # 隐藏层维度 d，每个 token 用 768 个数表示
        self.num_hidden_layers = num_hidden_layers  # Transformer Block 的层数
        self.vocab_size = kwargs.get("vocab_size", 6400)  # 词表大小，决定 Embedding 的行数和输出层的宽度
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)  # Query 头数
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)  # Key/Value 头数（GQA）
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)  # 每个头的维度
        self.intermediate_size = kwargs.get(
            "intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64
        )  # 前馈网络的中间层宽度，约为 π·d，并向上取整到 64 的倍数
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)  # 输入 Embedding 与输出层是否共享权重

        # ===== 以下字段在后续各讲中说明，此处给出默认值 =====
        self.use_moe = use_moe  # 是否使用 MoE 前馈网络（前 7 讲始终为 False）
        self.hidden_act = kwargs.get("hidden_act", "silu")  # 前馈网络的激活函数
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)  # RMSNorm 的数值稳定项
        self.rope_theta = kwargs.get("rope_theta", 1e6)  # RoPE 的基础频率
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)  # RoPE 预计算的最大位置
        self.dropout = kwargs.get("dropout", 0.0)  # Dropout 比例，预训练中为 0
        self.flash_attn = kwargs.get("flash_attn", True)  # 是否使用 PyTorch 的 SDPA 注意力
        self.bos_token_id = kwargs.get("bos_token_id", 1)  # 序列开始 token 的 id
        self.eos_token_id = kwargs.get("eos_token_id", 2)  # 序列结束 token 的 id

        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)  # 推理时是否启用 YaRN 外推
        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )

        ### MoE 相关配置（use_moe=False 时不使用）
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

class RMSNorm(nn.Module):
    """按最后一维的均方根缩放。权重长度为该维的宽度。"""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # float32 中计算，再转回输入的 dtype。w 沿最后一维广播
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * y).type_as(x)


def precompute_freqs_cis(dim, end=32 * 1024, rope_base=1e6, rope_scaling=None):
    """预计算 RoPE 的 cos、sin，形状 [end, dim]。前后半段共用同一组角度。"""
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))  # θ_i = base^{-2i/dim}
    attn_factor = 1.0
    if rope_scaling is not None:  # 键名 max_position_embeddings；配置里是 original_max_position_embeddings，缺省都是 2048
        orig_max, factor = rope_scaling.get("max_position_embeddings", 2048), rope_scaling.get("factor", 16)
        beta_fast, beta_slow = rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0)
        attn_factor = rope_scaling.get("attention_factor", 1.0)
        if end / orig_max > 1.0:  # i 小的分量乘数为 1，i 大的分量为 1/factor
            inv_dim = lambda beta: (dim * math.log(orig_max / (beta * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    angles = torch.outer(torch.arange(end, device=freqs.device), freqs).float()  # 位置 m 的角度是 m·θ_i
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1) * attn_factor
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1) * attn_factor
    return cos, sin


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """对 Q、K 成对旋转。cos、sin 在 unsqueeze_dim 处插入一维后与 [B, T, H, D] 广播。"""
    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)  # (-v, u)

    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos + rotate_half(q) * sin).to(q.dtype)
    k_embed = (k * cos + rotate_half(k) * sin).to(k.dtype)
    return q_embed, k_embed


def repeat_kv(x, n_rep):
    """[B, T, H_kv, D] → [B, T, H_kv * n_rep, D]。头的顺序是每头连续重复 n_rep 次。"""
    if n_rep == 1:
        return x
    bsz, seq_len, n_kv, head_dim = x.shape
    return x[:, :, :, None, :].expand(bsz, seq_len, n_kv, n_rep, head_dim).reshape(bsz, seq_len, n_kv * n_rep, head_dim)


class Attention(nn.Module):
    """因果自注意力。含 QK-Norm、RoPE 与 GQA。"""

    def __init__(self, config):
        super().__init__()
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim, self.dropout, self.is_causal = config.head_dim, config.dropout, True
        self.q_proj = nn.Linear(config.hidden_size, self.n_local_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.n_local_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.n_local_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_local_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout, self.resid_dropout = nn.Dropout(config.dropout), nn.Dropout(config.dropout)
        self.flash = hasattr(F, "scaled_dot_product_attention") and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.view(bsz, seq_len, self.n_local_heads, self.head_dim)       # [B, T, 8, 96]
        k = k.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)    # [B, T, 4, 96]
        v = v.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        q, k = self.q_norm(q), self.k_norm(k)                             # V 不归一化
        cos, sin = position_embeddings                                    # 当前步的余弦与正弦表 [T, 96]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)                       # V 不旋转
        if past_key_value is not None:
            k = torch.cat((past_key_value[0], k), dim=1)
            v = torch.cat((past_key_value[1], v), dim=1)
        past_kv = (k, v) if use_cache else None                          # 重复头之前，[B, T_total, 4, 96]
        q = q.transpose(1, 2)                                             # [B, 8, T, 96]，矩阵乘在最后两维
        k = repeat_kv(k, self.n_rep).transpose(1, 2)
        v = repeat_kv(v, self.n_rep).transpose(1, 2)
        # 序列长度 > 1、无缓存、mask 为空或全 1 时走 SDPA，否则手写得分
        use_flash = self.flash and seq_len > 1 and past_key_value is None and (attention_mask is None or torch.all(attention_mask == 1))
        if use_flash:
            output = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)  # [B, 8, T, T_k]
            if self.is_causal:  # 上三角（不含对角线）为 -inf；有缓存时只加在本次新增的列上
                scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None:  # [B, T_k]，1 有效，0 填充
                scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(q)) @ v
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)        # [B, T, 768]
        return self.resid_dropout(self.o_proj(output)), past_kv


class FeedForward(nn.Module):
    """SwiGLU。三支线性层均无偏置，SiLU 只作用在 gate 支。"""

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
