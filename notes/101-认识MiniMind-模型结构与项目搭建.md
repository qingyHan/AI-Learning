# 第 1 讲　认识 MiniMind：模型结构与项目搭建

本讲说明 MiniMind 的任务与 Transformer 的整体结构，建立项目目录，并写出配置类 `MiniMindConfig`。各模块的计算见第 2、3 讲。

## 1. 语言模型与预训练

语言模型（language model）是 token 序列上的概率分布。token 是文本切分后的基本单位，切分规则见第 2 节。给定已有的 token，模型给出下一个 token 的概率分布。生成文本时，从该分布中取出一个 token，接在已有序列之后，再对新序列作同样的计算。图 1-1 以输入「今天天气」为例。

<div align="center">
  <img src="./images/101-generation.svg" alt="逐个 token 预测并接续的生成过程" width="80%">
  <p>图 1-1　逐 token 生成</p>
</div>

MiniMind 是参数量约 6400 万的语言模型。参数是模型中可由训练修改的数值。以预测下一个 token 为目标，在大规模文本上更新参数，这一过程称为预训练。本部分前 7 讲完成一次预训练。

## 2. 文本的数值表示

模型的输入是整数。分词器（tokenizer）将文本切分为 token，并将每个 token 映射为一个整数 id。全部 token 的集合称为词表（vocabulary）。MiniMind 的词表大小为 6400。「今天天气很好」的切分结果如下。

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <tr><th align="center" style="text-align:center;white-space:nowrap">token</th><td align="center">今天</td><td align="center">天气</td><td align="center">很</td><td align="center">好</td></tr>
  <tr><th align="center" style="text-align:center;white-space:nowrap">id</th><td align="center">5640</td><td align="center">3660</td><td align="center">1574</td><td align="center">658</td></tr>
</table>

一个 token 不必对应一个汉字，「今天」即是一例。词表中另有特殊 token：BOS 标记序列开始，id 为 1；EOS 标记序列结束，id 为 2。

设 token 序列为 $x_1, x_2, \dots, x_T$。由条件概率的链式法则，

$$
P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

第 $t$ 项 $P(x_t \mid x_1, \dots, x_{t-1})$ 是前文已知时 $x_t$ 的概率，即模型在该步所要计算的分布。

模型对词表中的每个 token 输出一个实数分数，称为 logits。softmax 将 logits 变换为取值在 0 与 1 之间、总和为 1 的概率，即图 1-1 中的分布。

训练时，模型同时处理 $B$ 条长度为 $T$ 的序列。输入是形状为 `[B, T]` 的整数张量。后文用 $B$ 表示批大小，用 $T$ 表示序列长度。

## 3. Transformer 的整体结构

MiniMind 采用 Transformer 的 Decoder-only 结构，如图 1-2 所示。

<div align="center">
  <img src="./images/101-structure.svg" alt="MiniMind 的整体结构与 Transformer Block 的内部结构" width="80%">
  <p>图 1-2　MiniMind 的模型结构</p>
</div>

图 1-2 左侧为整体结构。输入是 token id，形状为 `[B, T]`。Embedding 层将每个 id 映射为 $d = 768$ 维向量，输出形状为 `[B, T, 768]`。其后是 8 个 Transformer Block，顺序堆叠，每个 Block 的输入与输出形状均为 `[B, T, 768]`。8 个 Block 之后再作一次 RMSNorm，即图中的最终 RMSNorm。线性输出层将 768 维映射为 6400 维，得到 logits，形状为 `[B, T, 6400]`。softmax 将 logits 变为概率。

图 1-2 右侧为 Block 的内部结构。每个 Block 含两个子层。子层之前作一次 RMSNorm，子层之后作残差连接，即将子层的输入与输出相加。

第一个子层是因果自注意力。它按位置之间的相关程度，将其他位置的向量汇入当前位置。因果约束规定：每个位置只使用自身及其之前的位置，因而该位置的结果不依赖其后的 token。768 维向量分为 8 个头，并行计算，每头维度为 96。Query 有 8 头，Key 与 Value 各有 4 头，每 2 个 Query 头共用一组 Key 与 Value。此结构称为分组查询注意力（Grouped-Query Attention，GQA），计算过程见第 2 讲。

第二个子层是前馈网络。它对每个位置的向量单独变换：先将 768 维映射到 2432 维，经非线性变换后再映射回 768 维。MiniMind 的前馈网络采用 SwiGLU，计算见第 2 讲。该子层不在位置之间传递信息。

RMSNorm 按向量的均方根对其缩放。残差连接将子层的输入加到子层的输出上。

Embedding 权重的形状为 $6400 \times 768$，输出层权重的形状与之相同。二者共用同一张量，参数因此减少约 491 万。

## 4. MiniMind 的规格

默认规格如下。参数量在第 3 讲核算。

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead><tr><th align="center" style="text-align:center;white-space:nowrap">项目</th><th align="center" style="text-align:center;white-space:nowrap">数值</th></tr></thead>
  <tbody>
    <tr><td align="center">隐藏层维度 d</td><td align="center">768</td></tr>
    <tr><td align="center">Transformer Block 层数</td><td align="center">8</td></tr>
    <tr><td align="center">词表大小</td><td align="center">6400</td></tr>
    <tr><td align="center">Query 头数 / Key、Value 头数</td><td align="center">8 / 4</td></tr>
    <tr><td align="center">每个头的维度</td><td align="center">96</td></tr>
    <tr><td align="center">前馈网络中间层宽度</td><td align="center">2432</td></tr>
    <tr><td align="center">参数量</td><td align="center">约 6400 万（第 3 讲核对）</td></tr>
  </tbody>
</table>

## 5. 预训练的整体流程

预训练分为数据、模型、训练与评测三步，如图 1-3 所示。

<div align="center">
  <img src="./images/101-pipeline.svg" alt="预训练的整体流程：数据、模型、训练与评测" width="80%">
  <p>图 1-3　预训练的整体流程</p>
</div>

JSONL 文本经分词器变为 token id，并补齐到长度 $T$，得到 `input_ids` 与 `labels`，形状均为 `[B, T]`。模型以 `input_ids` 按第 3 节计算 logits，形状为 `[B, T, 6400]`。损失由 logits 与 labels 算得，再经反向传播更新参数，并保存检查点。训练结束后评测模型。

前 7 讲的划分如下。

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead><tr><th align="center" style="text-align:center;white-space:nowrap">讲</th><th align="center" style="text-align:center;white-space:nowrap">内容</th></tr></thead>
  <tbody>
    <tr><td align="center">第 1 讲</td><td align="center">认识 MiniMind：模型结构与项目搭建</td></tr>
    <tr><td align="center">第 2 讲</td><td align="center">注意力、RoPE 与前馈网络</td></tr>
    <tr><td align="center">第 3 讲</td><td align="center">模型组装与参数核对</td></tr>
    <tr><td align="center">第 4 讲</td><td align="center">预训练数据处理</td></tr>
    <tr><td align="center">第 5 讲</td><td align="center">损失函数与参数更新</td></tr>
    <tr><td align="center">第 6 讲</td><td align="center">训练脚本与断点续训</td></tr>
    <tr><td align="center">第 7 讲</td><td align="center">预训练实战与效果评测</td></tr>
  </tbody>
</table>

## 6. 项目目录

图 1-3 的三步对应目录 `model`、`dataset`、`trainer` 与 `eval`。本讲建立目录和文件，后续各讲在这些文件中写入实现。

```text
.
├── model/
│   ├── __init__.py
│   ├── model_minimind.py     配置与全部模型结构
│   ├── tokenizer.json        分词器（词表大小 6400）
│   └── tokenizer_config.json
├── dataset/
│   ├── __init__.py
│   └── lm_dataset.py         预训练数据集
├── trainer/
│   ├── trainer_utils.py      学习率、检查点等训练工具
│   └── train_pretrain.py     预训练脚本
├── eval/
│   ├── __init__.py
│   ├── eval_utils.py         困惑度与核采样解码工具
│   └── eval_pretrain.py      预训练评测与生成脚本
├── notes/                    讲解笔记
└── test/                     每一讲对应的测试
```

各文件的完成位置如下。

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead><tr><th align="center" style="text-align:center;white-space:nowrap">文件</th><th align="center" style="text-align:center;white-space:nowrap">内容</th><th align="center" style="text-align:center;white-space:nowrap">完成于</th></tr></thead>
  <tbody>
    <tr><td align="center"><code>model/model_minimind.py</code></td><td align="center">配置、注意力、前馈、整体模型</td><td align="center">第 1–3 讲</td></tr>
    <tr><td align="center"><code>dataset/lm_dataset.py</code></td><td align="center">预训练数据集</td><td align="center">第 4 讲</td></tr>
    <tr><td align="center"><code>trainer/trainer_utils.py</code></td><td align="center">学习率、检查点</td><td align="center">第 5、6 讲</td></tr>
    <tr><td align="center"><code>trainer/train_pretrain.py</code></td><td align="center">训练循环与保存恢复</td><td align="center">第 5、6 讲</td></tr>
    <tr><td align="center"><code>eval/eval_utils.py</code></td><td align="center">困惑度计算与核采样解码</td><td align="center">第 7 讲</td></tr>
    <tr><td align="center"><code>eval/eval_pretrain.py</code></td><td align="center">预训练效果评测与续写对比</td><td align="center">第 7 讲</td></tr>
  </tbody>
</table>

建立目录与空文件的跨平台命令如下。

```bash
python -c "from pathlib import Path; [Path(d).mkdir(exist_ok=True) for d in ('model','dataset','trainer','eval','notes','test')]; [Path(f).touch() for f in ('model/__init__.py','model/model_minimind.py','dataset/__init__.py','dataset/lm_dataset.py','trainer/trainer_utils.py','trainer/train_pretrain.py','eval/__init__.py','eval/eval_utils.py','eval/eval_pretrain.py')]"
```

`__init__.py` 将 `model`、`dataset` 与 `eval` 声明为 Python 包，因此可以写 `from model.model_minimind import MiniMindConfig`。尚未实现的各模块文件先以一行文档字符串标明用途，实现分别留到后面各讲。

分词器取自 MiniMind 仓库的 commit `233d00f`，放入 `model/`。分词器不在本仓库中训练。

```bash
curl -L -o model/tokenizer.json https://raw.githubusercontent.com/jingyaogong/minimind/233d00f/model/tokenizer.json
curl -L -o model/tokenizer_config.json https://raw.githubusercontent.com/jingyaogong/minimind/233d00f/model/tokenizer_config.json
```

数据集、模型权重和检查点不纳入版本库。

## 7. 模型配置 `MiniMindConfig`

注意力、前馈网络和整体模型从同一个配置对象读取超参数。该对象的类为 `MiniMindConfig`，定义于 `model/model_minimind.py`。

类中包含后续各讲才使用的字段。本讲说明与图 1-2 对应的字段。其余字段在相应章节定义，代码中先写入默认值。

### 7.1 结构字段

下表给出图 1-2 中的数量在配置类中的字段名。

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead><tr><th align="center" style="text-align:center;white-space:nowrap">字段</th><th align="center" style="text-align:center;white-space:nowrap">默认值</th><th align="center" style="text-align:center;white-space:nowrap">对应图 1-2 中的位置</th></tr></thead>
  <tbody>
    <tr><td align="center"><code>hidden_size</code></td><td align="center">768</td><td align="center">每个 token 的向量宽度，贯穿 Embedding、Block 与残差连接</td></tr>
    <tr><td align="center"><code>num_hidden_layers</code></td><td align="center">8</td><td align="center">Transformer Block 的个数</td></tr>
    <tr><td align="center"><code>vocab_size</code></td><td align="center">6400</td><td align="center">Embedding 表的行数，也是输出层的宽度</td></tr>
    <tr><td align="center"><code>num_attention_heads</code></td><td align="center">8</td><td align="center">注意力的 Query 头数</td></tr>
    <tr><td align="center"><code>num_key_value_heads</code></td><td align="center">4</td><td align="center">注意力的 Key/Value 头数</td></tr>
    <tr><td align="center"><code>head_dim</code></td><td align="center">96</td><td align="center">每个头的维度，等于 <code>hidden_size</code> 除以 Query 头数</td></tr>
    <tr><td align="center"><code>intermediate_size</code></td><td align="center">2432</td><td align="center">前馈网络扩展后的宽度</td></tr>
    <tr><td align="center"><code>tie_word_embeddings</code></td><td align="center">True</td><td align="center">Embedding 与输出层共享权重</td></tr>
  </tbody>
</table>

8 个头与每头 96 维的乘积等于隐藏层维度 768。`num_attention_heads` 必须能被 `num_key_value_heads` 整除，每组 Key、Value 才对应整数个 Query 头。

`intermediate_size` 的默认值由下式确定：

$$
\text{intermediate\_size} = \left\lceil \frac{d \times \pi}{64} \right\rceil \times 64
$$

当 $d = 768$ 时，$768\pi / 64 \approx 37.70$，向上取整为 38，故取 $38 \times 64 = 2432$。宽度取 64 的整数倍，以使矩阵宽度适合 GPU 计算。该倍数是实现上的约定。

构造函数只将 `hidden_size` 与 `num_hidden_layers` 列为显式参数，其余字段由 `kwargs.get(名称, 默认值)` 读取。调用时只传入需要改动的字段。`MiniMindConfig(hidden_size=64, num_hidden_layers=2)` 给出较小的配置，后续测试使用这一配置。

### 7.2 其余字段

下表各字段的定义见右列所标讲次。本讲的代码写入其默认值。

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead><tr><th align="center" style="text-align:center;white-space:nowrap">字段</th><th align="center" style="text-align:center;white-space:nowrap">作用</th><th align="center" style="text-align:center;white-space:nowrap">讲解于</th></tr></thead>
  <tbody>
    <tr><td align="center"><code>hidden_act</code></td><td align="center">前馈网络的激活函数</td><td align="center">第 2 讲</td></tr>
    <tr><td align="center"><code>rms_norm_eps</code></td><td align="center">RMSNorm 的数值稳定项</td><td align="center">第 2 讲</td></tr>
    <tr><td align="center"><code>rope_theta</code>、<code>max_position_embeddings</code></td><td align="center">RoPE 位置编码的参数</td><td align="center">第 2 讲</td></tr>
    <tr><td align="center"><code>flash_attn</code></td><td align="center">是否使用 PyTorch 内置的注意力实现</td><td align="center">第 2 讲</td></tr>
    <tr><td align="center"><code>dropout</code></td><td align="center">Dropout 比例，预训练中为 0</td><td align="center">第 2 讲</td></tr>
    <tr><td align="center"><code>bos_token_id</code>、<code>eos_token_id</code></td><td align="center">序列开始与结束 token 的 id</td><td align="center">第 4 讲</td></tr>
    <tr><td align="center"><code>use_moe</code> 及 <code>num_experts</code> 等 MoE 字段</td><td align="center">混合专家结构，前 7 讲不使用</td><td align="center">—</td></tr>
    <tr><td align="center"><code>inference_rope_scaling</code>、<code>rope_scaling</code></td><td align="center">推理时的长度外推，前 7 讲不使用</td><td align="center">—</td></tr>
  </tbody>
</table>

### 7.3 完整代码

```python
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
        rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "rope_theta": self.rope_theta,
                "rope_type": "yarn",
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )
        if isinstance(getattr(PretrainedConfig, "rope_scaling", None), property):  # 兼容 transformers 5.x，避免触发 rope_scaling 弃用警告
            self.rope_parameters = rope_scaling
        else:
            self.rope_scaling = rope_scaling

        ### MoE 相关配置（use_moe=False 时不使用）
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)
```

## 8. 运行测试

在仓库根目录运行下列命令，检查目录、配置类与分词器。

```bash
python -m pytest test/test_101_config.py -q
```

测试通过后进入第 2 讲。

## 思考题

1. 「今天天气很好」被切成几个 token？设 $B = 1$，输入张量的形状是什么？
    <details>
    <summary>参考</summary>
    4 个 token：今天、天气、很、好。输入形状为 `[1, 4]`。
    </details>

2. 每个 Transformer Block 的输入与输出形状为何必须相同？
    <details>
    <summary>参考</summary>
    8 个 Block 顺序堆叠，前一个 Block 的输出即后一个 Block 的输入。残差连接将子层的输入与输出相加，二者的形状也必须相同。
    </details>

3. 注意力与前馈网络各作何种计算？
    <details>
    <summary>参考</summary>
    因果自注意力在位置之间传递信息，每个位置只使用自身及其之前的位置。前馈网络对每个位置的向量单独变换，不使用其他位置的向量。
    </details>

4. 8 个头、每头 96 维，拼接后是多少维？
    <details>
    <summary>参考</summary>
    $8 \times 96 = 768$，等于隐藏层维度 `hidden_size`。
    </details>

5. 输出层的输出形状为何是 `[B, T, 6400]`？最后一维表示什么？
    <details>
    <summary>参考</summary>
    输出层将每个位置的 768 维向量映射到词表大小 6400，故形状为 `[B, T, 6400]`。最后一维的每个分量是词表中对应 token 的 logit。
    </details>

6. Embedding 与输出层共享权重，参数减少多少？
    <details>
    <summary>参考</summary>
    二者形状均为 $6400 \times 768$。共享后不再单独存储一份输出层权重，故减少 $6400 \times 768 = 4{,}915{,}200$ 个参数，约 491 万。
    </details>

7. 若 `hidden_size` 改为 512，且 Query 头数仍为 8，则 `head_dim` 与 `intermediate_size` 各是多少？
    <details>
    <summary>参考</summary>
    `head_dim` $= 512 / 8 = 64$。`intermediate_size` $= \lceil 512\pi / 64 \rceil \times 64 = 26 \times 64 = 1664$。
    </details>
