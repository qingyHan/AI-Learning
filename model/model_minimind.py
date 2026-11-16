import math

from transformers import PretrainedConfig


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
