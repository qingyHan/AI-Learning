# 第 1 讲　认识 MiniMind：模型结构与项目搭建

> **本讲目标**：读完本讲后，你将明白语言模型「逐词预测」的工作原理，看懂 MiniMind 64M 模型的整体数据流与核心规格，并亲手搭好项目目录、写出配置类 `MiniMindConfig`。
>
> **前置知识**：只需会基础 Python；如果不熟悉多维张量或连乘符号 $\prod$，可随时查看 [附录 A.1：张量与形状](./appendix/A-pytorch-basics.md#a1-张量与形状tensor--shape) 与 [附录 B.3：条件概率与交叉熵](./appendix/B-math-essentials.md#b3-条件概率链式法则与交叉熵)；环境与测试运行方式见 [附录 C.1–C.2](./appendix/C-env-and-colab.md#c1-本地环境检查与-pytest-验收)。

本讲先带大家鸟瞰 MiniMind 的任务目标与 Transformer 的整体结构，再把整个工程的目录骨架和配置类 `MiniMindConfig` 搭起来。各个子模块内部怎么算，我们会在第 2、3 讲逐一拆解并实现。

---

## 1. 语言模型与预训练

用一句话概括，**语言模型（language model）**做的事情就是「文字接龙」：读完前面已经出现的文字，预测下一个词最可能是什么。

计算机没法直接读汉字，它会先把句子切成一小块一小块的基本单位，称为 **token**（词元，具体切分规则见第 2 节）。给定已有的 token 序列，模型会给词表里所有候选 token 打出各自的概率；生成文本时，我们从这个分布里挑出一个 token 接在句子末尾，再把拼好的新句子送回模型继续猜下一个。图 1-1 以输入「今天天气」为例展示了这一循环：

<div align="center">
  <img src="./images/101-generation.svg" alt="逐个 token 预测并接续的生成过程" width="80%">
  <p>图 1-1　逐 token 生成</p>
</div>

MiniMind 是一个参数量约 6400 万的小型语言模型。所谓**参数**，就是模型内部那些可以通过训练不断修改的浮点数。以「预测下一个 token」为目标，在海量文本上反复调整这些参数的过程，就叫做**预训练（Pretraining）**。本教程前 7 讲会带你从零走完一次完整的预训练。

---

## 2. 文本的数值表示

神经网络只能吃数字，不能吃字符串。把文字变成整数的工具叫**分词器（tokenizer）**，它会把文本切成一个个 token，再查字典把每个 token 换成对应的整数 id。全部 token 组成的集合叫**词表（vocabulary）**。MiniMind 的词表大小是 6400，「今天天气很好」的切分结果如下：

| token | 今天 | 天气 | 很 | 好 |
| :-: | :-: | :-: | :-: | :-: |
| id | 5640 | 3660 | 1574 | 658 |

可以看到，一个 token 不必刚好对应一个汉字，「今天」作为一个高频词整体占了一个 id。词表里还预留了特殊标记：`BOS`（id 为 1）标记一句话的开始，`EOS`（id 为 2）标记一句话的结束。

把「逐词接龙」写成数学形式，假设一句话切分后有 $T$ 个 token，依次记作 $x_1, x_2, \dots, x_T$。整句话一起出现的概率，可以拆成「每一步在前文已知条件下猜中当前词」的概率连乘起来（条件概率链式法则）：

$$
P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

这里的 $\prod$ 表示「把 $t$ 从 1 到 $T$ 的每一项相乘」（类似求和符号 $\sum$，只是把加号换成乘号）；竖线 $\mid$ 读作「在……已知的条件下」（更多直觉见 [附录 B.3](./appendix/B-math-essentials.md#b3-条件概率链式法则与交叉熵)）。第 $t$ 项 $P(x_t \mid x_1, \dots, x_{t-1})$ 正是模型在第 $t$ 步要算的概率分布。

在内部计算时，模型先给词表里的 6400 个 token 各打出一个任意实数分数，称为 **logits**（未归一化的原始分数）；再通过 **softmax** 函数把这 6400 个分数变成取值在 0 到 1 之间、总和恰好为 1 的概率分布（公式见第 2 讲，直觉见 [附录 B.2](./appendix/B-math-essentials.md#b2-softmax-与-log-sum-exp-数值稳定)）。

训练时，为了发挥 GPU 并行能力，模型不会一条条读句子，而是同时处理 $B$ 条长度为 $T$ 的序列。因此输入是一个形状为 `[B, T]` 的整数**张量**（多维数组，见 [附录 A.1](./appendix/A-pytorch-basics.md#a1-张量与形状tensor--shape)）。后文统一用 $B$ 表示批大小，用 $T$ 表示序列长度。

---

## 3. Transformer 的整体结构

MiniMind 采用 Transformer 的 **Decoder-only**（仅解码器）架构——所谓 Decoder-only，就是模型只负责「根据上文往后接续生成」，这也是 GPT、LLaMA 等现代大语言模型的主流选择。整体结构如图 1-2 所示：

<div align="center">
  <img src="./images/101-structure.svg" alt="MiniMind 的整体结构与 Transformer Block 的内部结构" width="80%">
  <p>图 1-2　MiniMind 的模型结构</p>
</div>

本节我们只做鸟瞰，记住每个积木的「输入形状、职责和输出形状」即可，内部公式都会在第 2、3 讲逐一拆解。沿着图 1-2 左侧从下往上看，一条文本会依次经过四个阶段：

1. **词嵌入（Embedding 层）**：输入的整数 id（`[B, T]`）只是编号，没有语义。Embedding 层像查字典一样，把每个 id 换成一条 $d = 768$ 维的浮点数向量，输出形状变为 `[B, T, 768]`。
2. **主体堆叠（8 个 Transformer Block）**：向量依次穿过 8 个结构相同的处理模块，逐层提炼语义。每个 Block 的输入与输出形状都保持 `[B, T, 768]`。
3. **最终整理（最终 RMSNorm）**：经过 8 层计算后，按向量的均方根做一次幅度缩放，防止数值过大或过小（详解见第 2 讲）。
4. **输出打分（线性输出层 + Softmax）**：把每个位置 768 维向量映射到词表大小的 6400 维，得到原始分数 `logits`（`[B, T, 6400]`），最后由 Softmax 转成概率分布。

再看图 1-2 右侧单个 Transformer Block 的内部结构。每个 Block 里包含两个核心子层；每个子层入口前都做一次 **RMSNorm**（数值缩放），出口处都做一次**残差连接**（直接把子层的输入加到输出上，防止深层网络梯度消失，详解见第 3 讲）：

- **第一个子层：因果自注意力**。负责在句子不同位置之间「互相传话」：按相关程度把前面位置的向量加权汇入当前位置，且严格遵守「每个位置只能看自己和前面，不能偷看后面」。MiniMind 把 768 维拆成 8 个头并行算（每头 96 维）：Query 有 8 头，Key 和 Value 各有 4 头，每 2 个 Query 头共用一组 Key/Value——这种省参数又省显存的设计叫**分组查询注意力（Grouped-Query Attention，简称 GQA）**，第 2 讲详解。
- **第二个子层：前馈网络（FFN）**。不在位置之间传话，而是对每个位置的 768 维向量各自做一次非线性加工：先扩展到 2432 维，经过非线性激活函数变换后再压回 768 维。MiniMind 采用 **SwiGLU** 结构，第 2 讲详解。

另外有一个巧妙的省参设计：输入 Embedding 层的权重表形状是 $6400 \times 768$，最后线性输出层的权重形状也是 $6400 \times 768$。MiniMind 让这两层**共享同一张权重张量**（权重共享，Weight Tying），直接省下了约 491.5 万个参数。

---

## 4. MiniMind 的规格

默认配置规格汇总如下（精确参数量会在第 3 讲逐层核算）：

| 项目 | 数值 |
| :-: | :-: |
| 隐藏层维度 d | 768 |
| Transformer Block 层数 | 8 |
| 词表大小 | 6400 |
| Query 头数 / Key、Value 头数 | 8 / 4 |
| 每个头的维度 | 96 |
| 前馈网络中间层宽度 | 2432 |
| 参数量 | 约 6400 万（第 3 讲核对） |

---

## 5. 预训练的整体流程

把一个模型从零训起来，整个预训练工程分为**数据、模型、训练与评测**四个环节，如图 1-3 所示：

<div align="center">
  <img src="./images/101-pipeline.svg" alt="预训练的整体流程：数据、模型、训练与评测" width="80%">
  <p>图 1-3　预训练的整体流程</p>
</div>

顺着数据流来看这四个环节：首先，我们用分词器把原始 JSONL 文件（每行一条 JSON 文本）切成 token id，统一补齐到长度 $T$，组装成模型输入 `input_ids` 和标准答案 `labels`（形状都是 `[B, T]`，第 4 讲实现）。接着，把 `input_ids` 送进第 3 节的模型算出 `logits`（`[B, T, 6400]`）。然后，拿 `logits` 和 `labels` 算出预测误差（**损失**），通过**反向传播**更新模型参数，并定期把参数存盘（**检查点**，第 5、6 讲实现）。最后，训练结束后评测模型的生成效果（第 7 讲实现）。

前 7 讲的课程安排如下：

| 讲 | 内容 |
| :-: | :-: |
| 第 1 讲 | 认识 MiniMind：模型结构与项目搭建 |
| 第 2 讲 | 注意力、RoPE 与前馈网络 |
| 第 3 讲 | 模型组装与参数核对 |
| 第 4 讲 | 预训练数据处理 |
| 第 5 讲 | 损失函数与参数更新 |
| 第 6 讲 | 训练脚本与断点续训 |
| 第 7 讲 | 预训练实战与效果评测 |

---

## 6. 项目目录

图 1-3 的四个环节分别对应仓库里的 `dataset`、`model`、`trainer` 和 `eval` 四个目录。本讲我们先把目录和空文件骨架建起来，后续各讲再往里逐个填代码：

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

各核心文件的完成进度如下：

| 文件 | 内容 | 完成于 |
| :-: | :-: | :-: |
| `model/model_minimind.py` | 配置、注意力、前馈、整体模型 | 第 1–3 讲 |
| `dataset/lm_dataset.py` | 预训练数据集 | 第 4 讲 |
| `trainer/trainer_utils.py` | 学习率、检查点 | 第 5、6 讲 |
| `trainer/train_pretrain.py` | 训练循环与保存恢复 | 第 5、6 讲 |
| `eval/eval_utils.py` | 困惑度计算与核采样解码 | 第 7 讲 |
| `eval/eval_pretrain.py` | 预训练效果评测与续写对比 | 第 7 讲 |

在仓库根目录运行下面这条跨平台 Python 命令，就能一次建好所有目录与空文件：

```bash
python -c "from pathlib import Path; [Path(d).mkdir(exist_ok=True) for d in ('model','dataset','trainer','eval','notes','test')]; [Path(f).touch() for f in ('model/__init__.py','model/model_minimind.py','dataset/__init__.py','dataset/lm_dataset.py','trainer/trainer_utils.py','trainer/train_pretrain.py','eval/__init__.py','eval/eval_utils.py','eval/eval_pretrain.py')]"
```

`__init__.py` 把 `model`、`dataset`、`eval` 声明为 Python 包，这样后面就能直接写 `from model.model_minimind import MiniMindConfig`。还没实现的空文件可以先放一行文档字符串标明用途。

分词器直接复用 MiniMind 仓库 commit `233d00f` 的现成文件，放入 `model/`（本教程不从头训练分词器）：

```bash
curl -L -o model/tokenizer.json https://raw.githubusercontent.com/jingyaogong/minimind/233d00f/model/tokenizer.json
curl -L -o model/tokenizer_config.json https://raw.githubusercontent.com/jingyaogong/minimind/233d00f/model/tokenizer_config.json
```

> **提示**：Windows PowerShell 旧版本下若 `curl` 报错，可改用 `curl.exe -L -o ...`（详见 [附录 C.2](./appendix/C-env-and-colab.md#c2-windows--linux-常见依赖与下载排错)）。数据集、模型权重和检查点体积较大，不纳入版本库。

---

## 7. 模型配置 `MiniMindConfig`

训练开始前由人预先定好的结构数字（层数、维度、头数等）称为**超参数**（区别于训练中自动更新的模型**参数**）。为了让注意力、前馈网络和整体模型都从同一份配置读取超参数，我们在 `model/model_minimind.py` 中定义配置类 `MiniMindConfig`。

### 7.1 结构字段

下表把图 1-2 中的核心数字与配置类的字段名一一对应起来：

| 字段 | 默认值 | 对应图 1-2 中的位置 |
| :-: | :-: | :-: |
| `hidden_size` | 768 | 每个 token 的向量宽度，贯穿 Embedding、Block 与残差连接 |
| `num_hidden_layers` | 8 | Transformer Block 的个数 |
| `vocab_size` | 6400 | Embedding 表的行数，也是输出层的宽度 |
| `num_attention_heads` | 8 | 注意力的 Query 头数 |
| `num_key_value_heads` | 4 | 注意力的 Key/Value 头数 |
| `head_dim` | 96 | 每个头的维度，等于 `hidden_size` 除以 Query 头数 |
| `intermediate_size` | 2432 | 前馈网络扩展后的宽度 |
| `tie_word_embeddings` | True | Embedding 与输出层共享权重 |

注意两个约束：8 个头乘以每头 96 维正好等于 `hidden_size = 768`；而且 `num_attention_heads` 必须能被 `num_key_value_heads` 整除，每组 Key/Value 才能对应整数个 Query 头。

前馈网络中间宽度 `intermediate_size` 的默认值由下面公式算出（目的是让三矩阵的 SwiGLU 总参数量均衡，并对齐到 64 的倍数方便 GPU 计算）：

$$
\text{intermediate\_size} = \left\lceil \frac{d \times \pi}{64} \right\rceil \times 64
$$

代入 $d = 768$，$768\pi / 64 \approx 37.70$，向上取整（符号 $\lceil \cdot \rceil$）得 38，所以 $38 \times 64 = 2432$。

构造函数将 `hidden_size`、`num_hidden_layers` 与 `use_moe` 三个最常切换的选项列为显式参数，其余字段都通过 `kwargs.get(名称, 默认值)` 读取。这样写单测时，只需一行 `MiniMindConfig(hidden_size=64, num_hidden_layers=2)` 就能造出一个迷你模型快速验证。

### 7.2 其余字段

配置类里还提前预留了后续讲次会用到的字段，本讲先写入默认值即可，用到时再逐一讲解：

| 字段 | 作用 | 讲解于 |
| :-: | :-: | :-: |
| `hidden_act` | 前馈网络的激活函数 | 第 2 讲 |
| `rms_norm_eps` | RMSNorm 的数值稳定项 | 第 2 讲 |
| `rope_theta`、`max_position_embeddings` | RoPE 位置编码的参数 | 第 2 讲 |
| `flash_attn` | 是否使用 PyTorch 内置的注意力实现 | 第 2 讲 |
| `dropout` | Dropout 比例，预训练中为 0 | 第 2 讲 |
| `bos_token_id`、`eos_token_id` | 序列开始与结束 token 的 id | 第 4 讲 |
| `use_moe` 及 `num_experts` 等 MoE 字段 | 混合专家结构，前 7 讲不使用 | — |
| `inference_rope_scaling`、`rope_scaling` | 推理时的长度外推，前 7 讲不使用 | — |

### 7.3 完整代码

> **阅读指南**：初次阅读只需重点看前半段「与模型结构直接对应的 8 个字段」。后半段关于 YaRN 长度外推、transformers 5.x 属性兼容以及 MoE 字段的代码直接照抄保留即可，后续讲次会逐一解锁。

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

---

## 8. 常见错误与排查

> **常见错误 1：直接敲 `pytest` 报 `ModuleNotFoundError: No module named 'model'`**。
> 务必先切到仓库根目录，并使用 `python -m pytest test/test_101_config.py -q`（`-m` 会把当前目录加入模块搜索路径）。

> **常见错误 2：分词器文件下载失败导致 JSON 解析报错**。
> 若下载 `tokenizer.json` 时遇到网络中断或重定向失败，文件里可能只存了一段 HTML 错误页。打开检查前几行是否为 `{` 开头的合法 JSON，或在 Windows 下改用 `curl.exe` 重下（见 [附录 C.2](./appendix/C-env-and-colab.md#c2-windows--linux-常见依赖与下载排错)）。

---

## 9. 运行测试

在仓库根目录运行下列命令，检查目录结构、配置类与分词器是否就绪：

```bash
python -m pytest test/test_101_config.py -q
```

看到全部测试通过（无 `FAILED`）后，就可以进入第 2 讲。

---

## 10. 本讲小结

- **语言模型**以「给定上文预测下一个 token」为目标，经分词器把文字转为整数 id（`[B, T]`），输出词表维度的原始分数 `logits`（`[B, T, 6400]`）再经 Softmax 转成概率。
- **MiniMind 64M** 采用 Decoder-only 架构：Embedding（768 维）→ 8 个 Transformer Block（因果自注意力 GQA + SwiGLU 前馈网络，Pre-Norm + 残差连接）→ 最终 RMSNorm → 与 Embedding 共享权重的线性输出层。
- 整个预训练工程按**数据、模型、训练、评测**四个环节对应 `dataset`、`model`、`trainer`、`eval` 四个目录，全部超参数统一由 `MiniMindConfig` 管理。

---

## 11. 思考题与练习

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
    二者形状均为 $6400 \times 768$。共享后不再单独存储一份输出层权重，故减少 $6400 \times 768 = 4{,}915{,}200$ 个参数，约 491.5 万。
    </details>

7. 若 `hidden_size` 改为 512，且 Query 头数仍为 8，则 `head_dim` 与 `intermediate_size` 各是多少？
    <details>
    <summary>参考</summary>
    `head_dim` $= 512 / 8 = 64$。`intermediate_size` $= \lceil 512\pi / 64 \rceil \times 64 = 26 \times 64 = 1664$。
    </details>

8. **动手练习**：在仓库根目录运行一行 Python，实例化 `cfg = MiniMindConfig(hidden_size=512, num_hidden_layers=4)`，打印 `cfg.head_dim` 和 `cfg.intermediate_size`，验证是否与第 7 题手算结果一致。
    <details>
    <summary>参考</summary>
    运行 `python -c "from model.model_minimind import MiniMindConfig; c = MiniMindConfig(hidden_size=512, num_hidden_layers=4); print(c.head_dim, c.intermediate_size)"`，输出 `64 1664`，与手算完全一致。
    </details>
