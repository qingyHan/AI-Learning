# 第 2 讲　注意力、RoPE 与前馈网络

> **本讲目标**：读完本讲后，你将理解因果自注意力、RMSNorm、旋转位置编码（RoPE）、分组查询注意力（GQA）与 SwiGLU 前馈网络各自解决什么问题，并能独立写出 MiniMind 的核心计算模块。
>
> **前置知识**：需要了解张量形状、`view`/`transpose` 与广播机制，见 [附录 A.1–A.4](./appendix/A-pytorch-basics.md#a1-张量与形状tensor--shape)；若对向量点积、Softmax 不熟悉，可先看下文直觉说明或快速回顾基础线性代数。

第 1 讲搭好了 MiniMind 的整体骨架：每个 Transformer Block 包含「因果自注意力」和「前馈网络」两个子层。本讲我们走进 Block 内部，把这两个核心子层以及它们依赖的基础组件逐个推导并实现出来。至于子层外围的入口归一化与残差相加，留在第 3 讲组装完整 Block 时再接上。

本讲沿用第 1 讲的默认规格：隐藏层维度 $d = 768$，Query 头数 8，Key 与 Value 头数 4，单头维度 $d_h = 96$，前馈网络中间层宽度 2432。后文张量形状中的 $B$ 表示批大小（一次并行处理的句子条数），$T$ 表示序列长度（每条句子的 token 数）。

全讲按计算依赖关系分为六节：第 1 节讲清因果自注意力的基本算法与多头结构；第 2 至第 4 节依次实现内积之前所需的均方根归一化、旋转位置编码与分组查询注意力；第 5 节把这些组件装成完整的注意力模块；第 6 节实现基于 SwiGLU 的前馈网络。

---

## 1. 因果自注意力

同一个词在不同句子里含义截然不同（比如「吃一个苹果」和「买一台苹果」）。经过 Embedding 查表后，每个位置拿到的只是一个孤立的静态词向量。模型怎么结合上下文，把「周围词的线索」融入当前词的向量里？这正是**因果自注意力**子层要做的事。

它的输入和输出张量形状都是 `[B, T, d]`（默认 `d = 768`）。保持进出形状一致，第 3 讲才能直接把输入加到输出上，完成残差连接。

我们把序列中位置 $t$ 的输入向量记作 $x_t \in \mathbb{R}^{d}$（表示长度为 $d$ 的实数向量）。MiniMind 会把 768 维拆成 8 个并行计算的注意力头，每头维度 $d_h = 96$。本节先聚焦在**单个注意力头**上：它的输出记作 $y_t \in \mathbb{R}^{d_h}$，而且受「因果」约束，位置 $t$ 只能参考自己和之前的输入 $x_0, \ldots, x_t$，绝不能偷看后面的词。

### 1.1 查询、键与值

要让当前词主动去前文里「找线索、取信息」，同一个词向量 $x_t$ 需要同时扮演三种角色。

> **直觉理解**：可以把自注意力想成「在图书馆查资料」。当前词拿着一个**查询（Query，$q_t$）**去检索（我在找什么线索？）；每个历史词身上都贴着一张**键（Key，$k_j$）**作为索引标签（我包含什么特征？）；一旦标签匹配成功，就把这个历史词对应的**值（Value，$v_j$）**作为正文内容提取出来，按匹配程度做加权平均。

为了从同一个 $d$ 维向量 $x_t$ 里投影出这三种不同角色，我们准备三张独立的权重矩阵 $W_Q$、$W_K$、$W_V$（形状均为 $d_h \times d$，不含常数偏置项 $+b$）。把刚才的思路写成线性投影公式，就是：

$$
q_t = W_Q x_t, \qquad k_t = W_K x_t, \qquad v_t = W_V x_t.
$$

式中的 $q_t$、$k_t$、$v_t$ 都是长度为 $d_h$（默认 96）的向量。矩阵的每一行与 $x_t$ 做内积，就得到输出向量的一个分量——这和第 1 讲把 768 维映射到 6400 维的输出层是同一种运算。因为三张矩阵各自独立训练，同一个 $x_t$ 投影出的 $q_t$、$k_t$、$v_t$ 一般互不相同；而在同一个头里，所有位置 $t = 0, \ldots, T-1$ 共用同一套 $W_Q, W_K, W_V$。

接下来怎么衡量「当前查询 $q_t$ 和历史键 $k_j$ 有多匹配」？我们用两个向量的**内积（点积）**，也就是把对应位置的数字两两相乘再全部加起来：

$$
q_t^{\mathsf T} k_j = \sum_{i=1}^{d_h} (q_t)_i (k_j)_i.
$$

读法上，$q_t^{\mathsf T} k_j$ 就是两个 $d_h$ 维向量的逐项乘积之和。两向量方向越接近且长度越大，内积正值越大（越匹配）；当两向量互相垂直（正交，内积为 0）时，说明这一对查询与键不产生额外偏向。

### 1.2 得分、缩放与因果掩码

算出内积之后，能不能直接送进 Softmax 变成权重？不能——我们必须先除以 $\sqrt{d_h}$，得到缩放后的**注意力得分** $s_{tj}$：

$$
s_{tj} = \frac{q_t^{\mathsf T} k_j}{\sqrt{d_h}}.
$$

为什么一定要除以 $\sqrt{d_h}$？因为内积是把 $d_h$ 对数字相乘后再累加。维度 $d_h$ 越大，累加出来的分数波动幅度就越大（在 $d_h = 96$ 时，典型波动会放大到约 $\sqrt{96} \approx 9.8$ 倍）。

我们紧接着要用 Softmax 把这一行得分 $z_0, \ldots, z_{n-1}$ 转成非负且总和为 1 的概率权重：

$$
\mathrm{softmax}(z)_j = \frac{\exp(z_j)}{\sum_{i} \exp(z_i)}.
$$

由于指数函数 $e^z$ 增长极快，只要两个得分相差 10，它们的指数之比就会高达 $e^{10} \approx 22026$。如果不除以 $\sqrt{d_h}$，动辄相差 10 以上的内积会让权重几乎 100% 坍缩到最大那一项，其余位置全归零，梯度也就传不动了；反之，如果错除成 $d_h$，得分会被压得太扁（标准差仅约 $0.10$），权重又会退化成近乎均匀平均。除以 $\sqrt{d_h}$ 恰好把得分的波动范围拉回 1 附近。

<details>
<summary>数学推导：为什么缩放因子恰好是 √d_h 而不是 d_h？</summary>

内积是 $d_h$ 项分量乘积 $(q_t)_i (k_j)_i$ 的总和。若假定查询与键的各个分量相互独立、均值均为 $0$、方差均为 $1$，则单项乘积 $(q_t)_i (k_j)_i$ 的均值仍为 $0$，方差仍为 $1$：

$$
\mathbb{E}[(q_t)_i (k_j)_i] = 0, \qquad \mathrm{Var}((q_t)_i (k_j)_i) = 1.
$$

再假定不同维度上的乘积互不相关，则 $d_h$ 个不相关随机变量相加后，总和的方差等于各分量方差之和 $d_h$，标准差随之扩大为 $\sqrt{d_h}$：

$$
\mathrm{Var}(q_t^{\mathsf T} k_j) = \sum_{i=1}^{d_h} \mathrm{Var}\big((q_t)_i (k_j)_i\big) = d_h,
\qquad
\mathrm{Std}(q_t^{\mathsf T} k_j) = \sqrt{d_h}.
$$

在默认规格 $d_h = 96$ 下，未缩放内积的标准差约为 $\sqrt{96} \approx 9.80$。将内积除以标准差 $\sqrt{d_h}$ 后，得分方差严格回到 $1$；若误除以 $d_h$，标准差会缩小为 $1/\sqrt{d_h} \approx 0.10$，导致 Softmax 输出接近均匀分布。

</details>

解决了数值缩放，还要解决第二个问题：**怎么防止模型「偷看未来」？**

语言模型按从左到右逐词生成（这种只看前文、不看后文的规则称为**自回归**）。但在训练时，为了发挥 GPU 的并行算力，我们会把整句话一次性送进矩阵里算。如果不加限制，位置 $t$ 就能直接看到后面位置 $j > t$ 的词，模型学会的只是「抄答案」。

解决办法非常巧妙：在送进 Softmax 之前，给得分矩阵加上一张同样大小（$T \times T$）的**因果掩码（causal mask）矩阵** $M$，把所有未来位置（$j > t$）的得分直接压成 $-\infty$：

$$
M_{tj} =
\begin{cases}
0, & j \le t, \\
-\infty, & j > t.
\end{cases}
$$

对于可见位置（$j \le t$），得分加 0 保持不变；对于未来位置（$j > t$），得分加上 $-\infty$ 后变成 $-\infty$，送进 Softmax 时因为 $\exp(-\infty) = 0$，它分得的权重严格为 0。而且每一行在对角线 $j = t$ 处都加 0，至少保留了「自己」这个有限得分，分母绝不会除以 0。（顺带一提，如果把 $M$ 全取 0，任意位置都能互看，那就是 BERT 用的双向注意力。）

加上掩码后，位置 $t$ 的权重分布 $\alpha_{t,\cdot}$ 和单头输出 $y_t$ 就是：

$$
\alpha_{t,\cdot} = \mathrm{softmax}(s_{t,\cdot} + M_{t,\cdot}),
\qquad
y_t = \sum_{j=0}^{t} \alpha_{tj}\, v_j.
$$

因为 $\alpha_{tj} \ge 0$ 且总和为 1，输出 $y_t$ 本质就是位置 0 到位置 $t$ 所有值向量的加权平均。当序列长度 $T = 4$ 时，掩码矩阵 $M$ 长这样（表中是加在得分上的掩码项，不是归一化后的权重）：

| 查询位置 t \ 键位置 j | 0 | 1 | 2 | 3 |
| :-: | :-: | :-: | :-: | :-: |
| 0 | 0 | −∞ | −∞ | −∞ |
| 1 | 0 | 0 | −∞ | −∞ |
| 2 | 0 | 0 | 0 | −∞ |
| 3 | 0 | 0 | 0 | 0 |

你可以快速扫一眼第 0 行和第 2 行：第 0 行只有第 0 列是有限数，过完 Softmax 位置 0 对自身的权重恒为 1，输出直接等于 $v_0$；第 2 行只有键 0、1、2 能分到正权重。

最后，我们把全部 $T$ 个位置的查询、键、值按行排成矩阵 $Q$、$K$、$V$（形状均为 `[T, d_h]`），就能把刚才这一整套计算压缩成一行紧凑的矩阵公式：

$$
\mathrm{Attention}(Q, K, V)
= \mathrm{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_h}} + M\right) V.
$$

对照张量形状来读这个公式：`Q`（`[T, d_h]`）乘以 `K` 的转置（`[d_h, T]`），得到 `[T, T]` 的原始得分矩阵，其第 $t$ 行第 $j$ 列正是内积 $q_t^{\mathsf T} k_j$。缩放并加上掩码后，按行做 Softmax 得到 `[T, T]` 的权重矩阵。最后右乘 `V`（`[T, d_h]`），输出仍为 `[T, d_h]`，第 $t$ 行就是位置 $t$ 的输出 $y_t$。

> 前置：当输入扩展到多条句子、多个注意力头（形状 `[B, H, T, d_h]`）时，PyTorch 的批量矩阵乘法 `@` 会把前面的 `B` 和 `H` 当作并行批处理外框，只在最后两维做 `[T, d_h] @ [d_h, T] -> [T, T]`。不熟悉高维矩阵乘法可花 2 分钟看 [附录 A.4：批量矩阵乘法](./appendix/A-pytorch-basics.md#a4-批量矩阵乘法与-torchmatmul)。

### 1.3 数值例子

光看符号容易发虚，我们亲手算一个极小的例子。取序列长度 $T = 3$、单头维度 $d_h = 1$（此时 $\sqrt{d_h} = 1$，缩放得分就等于内积本身），直接给定三个位置的标量查询、键与值：

| 量 | 位置 0 | 位置 1 | 位置 2 |
| :-: | :-: | :-: | :-: |
| `q` | 1 | 1 | 0 |
| `k` | 0 | 1 | 5 |
| `v` | 10 | 40 | 90 |

第一步，用 $s_{tj} = q_t k_j$ 算出未加掩码前的 $3 \times 3$ 原始得分矩阵：

| 查询 \ 键 | 0 | 1 | 2 |
| :-: | :-: | :-: | :-: |
| 0 | 0 | 1 | 5 |
| 1 | 0 | 1 | 5 |
| 2 | 0 | 0 | 0 |

因为位置 0 和位置 1 的查询都是 1，前两行得分就等于键序列本身；位置 2 的查询是 0，第 2 行全为 0。

第二步，加上因果掩码 $M$，把主对角线上方的未来项 $(0,1)$、$(0,2)$、$(1,2)$ 全部替换为 $-\infty$：

| 查询 \ 键 | 0 | 1 | 2 |
| :-: | :-: | :-: | :-: |
| 0 | 0 | −∞ | −∞ |
| 1 | 0 | 1 | −∞ |
| 2 | 0 | 0 | 0 |

第三步，按行做 Softmax 再乘以值向量 $v = (10, 40, 90)^{\mathsf T}$，我们逐行看三个位置的结果：

- **位置 0**：只有 $j = 0$ 处有有限得分 0，权重 $\alpha_{00} = 1$，其余为 0。因此 $y_0 = 1 \times 10 = 10 = v_0$，后面的 $v_1$ 和 $v_2$ 完全不参与计算。
- **位置 1**：保留了 $j = 0$（得分 0）和 $j = 1$（得分 1），权重为：

$$
\alpha_{10} = \frac{e^0}{e^0 + e^1} = \frac{1}{1+e} \approx 0.269, \qquad
\alpha_{11} = \frac{e^1}{e^0 + e^1} = \frac{e}{1+e} \approx 0.731.
$$

加权平均输出为：

$$
y_1 = \alpha_{10} \cdot 10 + \alpha_{11} \cdot 40 = \frac{10 + 40e}{1+e} \approx 31.93.
$$

因为 $q_1$ 与 $k_1$ 的匹配分更高，$y_1$ 更偏向 $v_1 = 40$。对比一下如果不加因果掩码会发生什么：位置 1 会看见未来位置 2 的高分键 $k_2 = 5$，三项得分变成 $0, 1, 5$，最大项与次大项的指数比高达 $e^4 \approx 54.6$，位置 2 会一口吞掉约 $0.976$ 的权重！因果掩码正好堵住了这条偷看通道。

- **位置 2**：三个可见位置得分都是 0，权重平分为 $1/3$，输出是三个值的算术平均：

$$
y_2 = \frac{10 + 40 + 90}{3} = \frac{140}{3} \approx 46.67.
$$

图 2-1 把刚才的矩阵计算流和这组 $T = 3$ 数值算例画在了一起。你可以验证一个关键性质：如果把位置 2 的 $v_2 = 90$ 改成任意数字，$y_0$ 和 $y_1$ 的算式里根本不含 $v_2$，前两个位置的输出纹丝不动。

<div align="center">
  <img src="./images/102-causal-mech.svg" alt="单头因果自注意力的矩阵计算流程与 T=3 数值算例" width="92%">
  <p>图 2-1　单头因果自注意力的计算与算例</p>
</div>

> **动手实验**：前往配套博客的「因果注意力掩码与 RoPE 相对位置实验台」，尝试关闭因果掩码或关闭缩放因子 $\sqrt{d_h}$，亲眼观察未来位置如何泄露信息、以及大维度下 Softmax 权重如何坍缩。

### 1.4 多头并行与机制演进

单个注意力头在每个位置上只能算出一套权重，好比只戴一副眼镜看句子——只能关注一种关联（比如指代关系，或者动词和宾语的搭配）。为了在同一层里同时捕捉多种语言关系，模型把 $d = 768$ 维拆成 **8 个注意力头**，每头维度 $d_h = 96$（$8 \times 96 = 768$）。

第 $h$ 个头拥有独立的参数矩阵 $W_Q^{(h)}, W_K^{(h)}, W_V^{(h)} \in \mathbb{R}^{96 \times 768}$，各自按 1.2 节算出单头输出 $y_t^{(h)} \in \mathbb{R}^{96}$。随后，我们把 8 个头的输出拼回 768 维向量 $z_t$，再乘上一张 $768 \times 768$ 的无偏置输出矩阵 $W_O$，把各个头提取到的线索混合回全部 768 个维度，得到最终输出 $W_O z_t$。

在实现上，我们不需要写 `for` 循环算 8 次：把 8 个查询头的矩阵上下叠成一张 $768 \times 768$ 的大矩阵，做一次矩阵乘法就能算出全部 8 个头，再把最后一维按 96 切开变成 `[B, T, 8, 96]`。

不过，现代大模型并不会把刚投影出来的 $q_t$ 和 $k_j$ 直接拿去算内积。MiniMind 在「切分多头」和「计算内积」之间，依次加入了三项关键演进机制：

| 演进机制 | 解决的问题 | 具体做法 | 对应章节 |
| :-: | :-: | :-: | :-: |
| 1. 头内归一化（QK-Norm） | 训练中查询与键的向量模长可能急剧增大，导致内积过大、softmax 权重饱和 | 分头后对每个头的 96 维查询和键分别按均方根缩放至 1 附近（值向量不作缩放） | 第 2 节 |
| 2. 旋转位置编码（RoPE） | 词嵌入仅由 token id 决定，纯内积与因果掩码均无法区分两个可见位置之间的相对距离 | 将每个头的 96 维查询和键分成 48 对，按位置编号作正交旋转，使内积仅依赖相对位移 | 第 3 节 |
| 3. 分组查询注意力（GQA） | 8 套独立的键和值参数量较大，且逐 token 生成时保存历史键值占用显存过多 | 查询保持 8 头，键与值缩减为 4 头（合并矩阵为 384×768），每 2 个查询头共用一组键值 | 第 4 节 |

> **易混辨析**：第 1.2 节除以 $\sqrt{d_h}$ 和这里的 QK-Norm 都在稳定数值，但管的不是同一件事——QK-Norm 把单个 96 维向量自身的均方根长度拉回 1，而除以 $\sqrt{d_h}$ 抵消的是 96 项乘积相加带来的方差放大；两步都不会破坏向量的方向信息。

---

## 2. RMSNorm

训练深层神经网络时，向量里的数字经过多层乘法容易越滚越大或越缩越小。为了把向量尺度稳住，我们需要归一化层。传统 Transformer 用的是 LayerNorm（先减均值，再除标准差），而现代大模型（LLaMA、MiniMind 等）普遍改用更轻快的 **RMSNorm**（Root Mean Square Layer Normalization，均方根层归一化）。

> **直觉理解**：RMSNorm 省去了「减均值」这一步，直接算出向量各分量的均方根（可以理解成这串数字的平均幅度），把整个向量除以它，把幅度统一拉回 1 附近，最后再乘上一组可学习的微调系数 $w$。

先看一个小例子：假设不加微调（$w$ 全为 1、稳定项 $\epsilon = 0$），输入一个 4 维向量 $x = (2, 0, 0, 0)$。各分量平方的均值是 $(4 + 0 + 0 + 0)/4 = 1$，开根号还是 1，除完后输出仍是 $(2, 0, 0, 0)$，均方根恰好为 1。如果输入放大 10 倍变成 $(20, 0, 0, 0)$，平方均值变成 100，开根号是 10，除完后立刻拉回 $(2, 0, 0, 0)$——方向完全没变，幅度稳住了。

把这个计算过程写成公式：对最后一维宽度为 $d$ 的向量 $x = (x_1, \ldots, x_d)$，设可学习缩放权重为 $w \in \mathbb{R}^{d}$（初值全 1），数值稳定项为极小正数 $\epsilon > 0$（本模型取 $10^{-6}$），则：

$$
\mathrm{RMSNorm}(x)
= w \odot \frac{x}{\sqrt{\displaystyle\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}.
$$

式中的 $\odot$ 表示逐元素相乘；分母根号里加上 $\epsilon$ 是为了防止 $x$ 恰好全为 0 时出现除以 0 的崩溃。

如图 2-2 所示，MiniMind 在两类位置上复用 RMSNorm：
1. **注意力内部（QK-Norm）**：分头后对查询 `[B, T, 8, 96]` 和键 `[B, T, 4, 96]` 沿最后一维（$d = 96$）分别归一化，值向量 `V` 不做归一化；查询的 8 个头共用一组 96 维权重，键的 4 个头共用另一组 96 维权重。
2. **Block 入口与模型出口**：对整条隐藏状态 `[B, T, 768]` 沿最后一维（$d = 768$）归一化，缩放权重长度为 768。

<div align="center">
  <img src="./images/102-rmsnorm.svg" alt="RMSNorm 的计算流程以及在头内 96 维与隐藏层 768 维上的作用位置" width="92%">
  <p>图 2-2　RMSNorm 的计算与作用位置</p>
</div>

本讲的全部代码写入 `model/model_minimind.py`，接在第 1 讲的 `MiniMindConfig` 之后。下面给出文件顶部的导入语句和 `RMSNorm` 类的实现——核心逻辑只有两步：先升到 `float32` 算均方根倒数，再乘上可学习权重并转回原精度。

```python
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig
from transformers.activations import ACT2FN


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
```

我们按两段拆解这段代码：

- **参数注册（`__init__`）**：`dim` 对应最后一维宽度 $d$，`torch.ones(dim)` 生成全 1 初始权重。只有用 `nn.Parameter` 包起来，PyTorch 才会把 `self.weight` 当作可训练参数在反向传播中更新。类默认 `eps=1e-5`，实际实例化时会传入 `config.rms_norm_eps`（$10^{-6}$）覆盖。
- **前向计算（`forward`）**：半精度浮点数（`bfloat16`/`float16`，第 5 讲详解）算平方和容易上溢或丢精度，所以先用 `x.float()` 升到 32 位浮点数。`pow(2).mean(-1, keepdim=True)` 沿最后一维求平方均值，并把 `[B, T, 8, 96]` 保留尾维成 `[B, T, 8, 1]`，方便通过**广播机制**直接与 `x.float()` 逐元素相乘（见 [附录 A.3：广播机制](./appendix/A-pytorch-basics.md#a3-广播机制broadcasting)）。`torch.rsqrt` 一步算出 $1/\sqrt{\cdot}$，乘完 `self.weight` 后用 `.type_as(x)` 转回原数据类型。

---

## 3. 旋转位置编码

现在我们遇到一个新问题：第 1 节算的注意力内积 $q_t^{\mathsf T} k_j$ 只看两个词的内容，不看它们的位置。同一个词「猫」不管出现在第 1 个字还是第 100 个字，算出来的查询和键都一模一样；因果掩码也只能挡住后面的词，分不清前面两个词离当前词「隔了 1 个字」还是「隔了 50 个字」。

怎么把位置信息自然地编码进内积里？MiniMind 采用**旋转位置编码（Rotary Position Embedding，简称 RoPE）**：在算内积之前，按每个词的位置编号，给它的查询和键施加一个「旋转」；值向量 $v_j$ 不旋转。

> **直觉理解**：把 96 维向量两两配对，拆成 48 根二维平面上的小指针（就像 48 块转速不同的时钟）。词排在第 $m$ 个位置，就把第 $i$ 块表的指针逆时针转 $m\theta_i$ 角度。当位置 $m$ 的查询和位置 $n$ 的键算内积时，因为两根指针只关心它们之间的**夹角差**，内积结果天然只取决于相对距离 $n - m$！

看一个极简二维例子：取一对分量 $(u, v) = (1, 0)$，逆时针旋转 $\varphi = 1$ 弧度，新坐标变成 $(\cos 1, \sin 1) \approx (0.540, 0.841)$。算一下长度：$0.540^2 + 0.841^2 = 1$，旋转只改方向，**不改变向量长度**，所以完全不会破坏前一步 QK-Norm 建立的尺度。

现在我们把这 48 块「位置时钟」的数学定义写清楚。MiniMind 的配对方式是跨半区配对：前半段下标 $i$ 和后半段下标 $i + 48$ 配成第 $i$ 对（$i = 0, 1, \ldots, 47$），记作 $u = x_i$、$v = x_{i+48}$。第 $i$ 对的基础转速（角频率）定义为：

$$
\theta_i = (10^{6})^{-2i/96}.
$$

当 token 位于位置 $m$（$m = 0, 1, \ldots, T-1$）时，这一对分量逆时针旋转 $\varphi = m\theta_i$，新分量 $(u', v')$ 为：

$$
\begin{aligned}
u' &= u \cos m\theta_i - v \sin m\theta_i, \\
v' &= u \sin m\theta_i + v \cos m\theta_i.
\end{aligned}
$$

把全部 48 对分量的旋转合写为 $R_m$，则位置 $m$ 的查询与位置 $n$ 的键在旋转后的内积严格满足：

$$
\langle R_m q,\, R_n k \rangle = \langle q,\, R_{n-m} k \rangle.
$$

一句话读懂这个核心结论：旋转后，查询和键的内积不再依赖绝对位置 $m$ 和 $n$，而**只依赖相对位移 $n - m$**。特别地，在位置 0 处转角为 0（$R_0 = I$ 单位矩阵），所以 $\langle R_m q, R_n k \rangle = \langle R_0 q, R_{n-m} k \rangle$。

<details>
<summary>数学推导：二维旋转为何保长，且内积只依赖相对位移 n − m？</summary>

将 $(u', v')$ 写成 $2 \times 2$ 旋转矩阵左乘的形式（$\varphi = m\theta_i$）：

$$
\begin{pmatrix} u' \\ v' \end{pmatrix}
=
\begin{pmatrix}
\cos\varphi & -\sin\varphi \\
\sin\varphi & \cos\varphi
\end{pmatrix}
\begin{pmatrix} u \\ v \end{pmatrix}.
$$

将两行平方相加，交叉项 $\pm 2uv\cos\varphi\sin\varphi$ 恰好抵消，由 $\cos^2\varphi + \sin^2\varphi = 1$ 得：

$$
u'^2 + v'^2 = u^2 + v^2.
$$

这说明二维旋转是**等距变换**，不改变任意一对分量的欧氏长度，也不改变整个 96 维向量的均方根。

同时，旋转矩阵的两列模长均为 1 且彼此垂直，因此是**正交矩阵**。几何上，把两个二维向量同时旋转相同角度，它们的夹角和内积不变。当位置 $m$ 的查询转了 $m\theta_i$、位置 $n$ 的键转了 $n\theta_i$ 后，把两者同时反向转 $-m\theta_i$，查询回到未旋转状态，键的净转角恰好是 $(n - m)\theta_i$。将 48 对分量的内积相加，即得 $\langle R_m q, R_n k \rangle = \langle q, R_{n-m} k \rangle$。

</details>

写代码时，如果循环做 48 次 $2\times 2$ 矩阵乘法会很慢。观察上面的展开式，把 96 维向量写成前后两半拼接 $\mathbf{x} = [\mathbf{u}, \mathbf{v}]$，再把后半段取负号挪到前面拼成 $[-\mathbf{v}, \mathbf{u}]$，同时把 48 维的 $\cos(m\boldsymbol{\theta})$ 和 $\sin(m\boldsymbol{\theta})$ 各自复制拼接成 96 维，就能用两次逐元素乘法和一次加法一步算完：

$$
\begin{bmatrix} \mathbf{u} \\ \mathbf{v} \end{bmatrix} \odot
\begin{bmatrix} \cos m\boldsymbol{\theta} \\ \cos m\boldsymbol{\theta} \end{bmatrix}
+
\begin{bmatrix} -\mathbf{v} \\ \mathbf{u} \end{bmatrix} \odot
\begin{bmatrix} \sin m\boldsymbol{\theta} \\ \sin m\boldsymbol{\theta} \end{bmatrix}
=
\begin{bmatrix}
\mathbf{u}\cos m\boldsymbol{\theta} - \mathbf{v}\sin m\boldsymbol{\theta} \\
\mathbf{v}\cos m\boldsymbol{\theta} + \mathbf{u}\sin m\boldsymbol{\theta}
\end{bmatrix}
=
\begin{bmatrix} \mathbf{u}' \\ \mathbf{v}' \end{bmatrix}.
$$

图 2-3 汇总了二维等长旋转、96 维跨半区配对以及整向量合成的全过程。

<div align="center">
  <img src="./images/102-rope.svg" alt="RoPE 的二维旋转几何性质、96 维跨半区配对与整向量旋转合成" width="92%">
  <p>图 2-3　一对分量的旋转与向量化计算</p>
</div>

再看这 48 块时钟的转速分布。对 $\theta_i = (10^6)^{-2i/96}$ 两边取以 10 为底的对数：

$$
\log_{10}\theta_i = -6 \times \frac{2i}{96} = -\frac{i}{8}.
$$

随着序号 $i$ 从 0 增到 47，$\log_{10}\theta_i$ 从 0 均匀降到 $-5.875$，如图 2-4 所示：
- **低序号（如 $i = 0$，秒针）**：$\theta_0 = 1$ 弧度/步，约 $6.28$ 个词就转完一整圈，对相邻词的局部次序极度敏感；
- **中序号（如 $i = 8$，分针）**：$\theta_8 = 0.1$ 弧度/步，周期约 $62.8$ 个词，负责分辨中等距离；
- **高序号（如 $i = 16 \sim 47$，时针）**：转速降至 $10^{-2}$ 到 $10^{-5.875}$ 弧度/步，跨越成百上千个 token 时仍平滑变化，帮助模型分辨长距离先后次序。

<div align="center">
  <img src="./images/102-rope-freq.svg" alt="RoPE 对数频率直线衰减与不同维度对随位置变化的余弦波形" width="92%">
  <p>图 2-4　RoPE 频率与位置波形</p>
</div>

> **动手实验**：前往配套博客的「因果注意力掩码与 RoPE 相对位置实验台」，固定相对位移 $n - m$、同时拖动绝对位置 $m$ 与 $n$，验证旋转后的内积 $\langle R_m q, R_n k \rangle$ 是否始终保持不变。

### 3.1 频率表

旋转角度 $m\theta_i$ 只跟位置下标 $m$ 和超参数有关，跟输入文本内容无关。因此模型启动时只需提前算好 $m = 0, \ldots, L-1$（默认 $L = 32768$）的余弦表和正弦表（把 48 维复制拼接成 96 维，形状均为 `[L, 96]`），训练时直接按位置切片查表即可。一般形式写为 $\theta_i = \mathrm{base}^{-2i/\mathrm{dim}}$。

<details>
<summary>选读扩展：推理期 YaRN 长度外推（前 7 讲预训练不启用）</summary>

如果推理时遇到超出原始训练长度 $\mathrm{orig}$（默认 2048）的超长文本，低频分量会落入训练时没见过的角度区间。YaRN 外推方法在 $L > \mathrm{orig}$ 时按维度序号分段缩放频率：高频分量（小 $i$）在原始长度内已经转过多圈，乘数保持 1；低频分量（大 $i$）频率乘上 $1/\mathrm{factor}$（默认 `factor = 16`）拉长周期。

高低频分界由波长比参数 $\beta_{\mathrm{fast}} = 32$ 与 $\beta_{\mathrm{slow}} = 1$ 通过反函数确定：

$$
\mathrm{inv}(\beta)
= \mathrm{dim}\cdot
\frac{\log\big(\mathrm{orig}/(\beta\cdot 2\pi)\big)}{2\log(\mathrm{base})}.
$$

将 $\mathrm{inv}(\beta_{\mathrm{fast}})$ 向下取整、$\mathrm{inv}(\beta_{\mathrm{slow}})$ 向上取整并截断到 $[0, \mathrm{dim}/2 - 1]$ 得到分界下标 $\mathrm{low}$ 与 $\mathrm{high}$：$i \le \mathrm{low}$ 乘数为 1，$i \ge \mathrm{high}$ 乘数为 $1/\mathrm{factor}$，中间按线性斜坡 `ramp` 平滑过渡；最后整张表乘上注意力温度系数 `attention_factor`（默认 1.0）。

</details>

下面的 `precompute_freqs_cis` 先算出 48 个基础频率，再通过外积一步生成所有位置的角度矩阵并拼接为 `[end, 96]` 的 `cos` 和 `sin` 表（前 7 讲中 `rope_scaling=None`，中间的 `if` 选读分支不会执行）：

```python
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
```

核心三步拆解如下：
- **算基础频率**：`torch.arange(0, dim, 2)[: dim // 2].float() / dim` 生成偶数序列 $0, 2, \ldots, 94$ 并除以 96，算出长度为 48 的 `freqs`。
- **算全位置角度表**：`torch.outer` 计算位置向量 `[0, 1, ..., end-1]` 与 `freqs` 的外积，一步得到 `[end, 48]` 的角度矩阵 `angles`（第 $m$ 行第 $i$ 列正是 $m\theta_i$）。
- **复制拼接成 96 维**：分别求余弦、正弦后，用 `torch.cat(..., dim=-1)` 沿尾维拼接两次，返回形状均为 `[end, 96]` 的 `cos` 和 `sin`。（当传入 `rope_scaling` 且启用 YaRN 时，代码里读取的键名为 `"max_position_embeddings"`，与 `MiniMindConfig` 中的 `"original_max_position_embeddings"` 默认值均为 2048。）

### 3.2 旋转查询与键

前向计算时，我们从频率表切片取出当前步所需的 `cos` 与 `sin`（形状 `[T, 96]`）。由于同一批里的不同句子、同一位置的不同注意力头都用相同的旋转角度，只需用 `.unsqueeze(1)` 把 `[T, 96]` 变成 `[T, 1, 96]`，就能通过广播与 `q`（`[B, T, 8, 96]`）和 `k`（`[B, T, 4, 96]`）直接对齐相乘：

```python
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """对 Q、K 成对旋转。cos、sin 在 unsqueeze_dim 处插入一维后与 [B, T, H, D] 广播。"""
    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)  # (-v, u)

    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos + rotate_half(q) * sin).to(q.dtype)
    k_embed = (k * cos + rotate_half(k) * sin).to(k.dtype)
    return q_embed, k_embed
```

`rotate_half(x)` 把后半段取负号放到前半段之前，构造 $[-\mathbf{v}, \mathbf{u}]$；随后按整向量旋转公式算出 `q_embed` 和 `k_embed`。因为预计算的 `cos`/`sin` 是 `float32`，最后用 `.to(q.dtype)` 把结果转回查询和键原本的精度。

---

## 4. 分组查询注意力

传统多头注意力（MHA）给 8 个查询头配上 8 套独立的键和值。但在大模型推理生成文本时，每生成一个新词都要把历史所有词的键和值缓存在显存里，键值头越多，显存占用越大、搬运越慢。

**分组查询注意力（Grouped-Query Attention，简称 GQA）**用一个折中方案解决这个痛点：保持查询 8 个头不变，把键和值减半到 4 个头，让**每 2 个相邻的查询头共用 1 组键和值**。这样既省了一半的键值参数和缓存显存，又几乎不损失效果。

做完 QK-Norm 和 RoPE 后，`q` 的形状是 `[B, T, 8, 96]`，而 `k` 和 `v` 是 `[B, T, 4, 96]`。要让它们进入点积注意力，需要把 `k` 和 `v` 的每个头连续重复 $n_{\mathrm{rep}}$ 次，对齐到 8 头：

$$
n_{\mathrm{rep}} = \frac{8}{4} = 2.
$$

重复后，键头排列从 `(K0, K1, K2, K3)` 变为 `(K0, K0, K1, K1, K2, K2, K3, K3)`，形状随之从 `[B, T, 4, 96]` 变为 `[B, T, 8, 96]`（若 $n_{\mathrm{rep}} = 1$ 则原样返回）。如图 2-5 所示，这一重排通过「插新轴 → 扩展视图 → 合并两维」三步完成：

<div align="center">
  <img src="./images/102-gqa.svg" alt="分组查询注意力中 8 个 Query 头与 4 组 KV 的映射关系及键值头连续重复过程" width="92%">
  <p>图 2-5　分组查询注意力</p>
</div>

```python
def repeat_kv(x, n_rep):
    """[B, T, H_kv, D] → [B, T, H_kv * n_rep, D]。头的顺序是每头连续重复 n_rep 次。"""
    if n_rep == 1:
        return x
    bsz, seq_len, n_kv, head_dim = x.shape
    return x[:, :, :, None, :].expand(bsz, seq_len, n_kv, n_rep, head_dim).reshape(bsz, seq_len, n_kv * n_rep, head_dim)
```

代码中的三步形状变化非常清晰：
1. `x[:, :, :, None, :]` 在头维和特征维之间插入长度为 1 的新轴：`[B, T, 4, 96]` → `[B, T, 4, 1, 96]`；
2. `.expand(..., n_rep, head_dim)` 把新轴拉长为 2：`[B, T, 4, 2, 96]`（`expand` 只改步长元数据，不额外拷贝显存，见 [附录 A.2：维度变换与内存连续性](./appendix/A-pytorch-basics.md#a2-维度变换与内存连续性view--transpose--contiguous)）；
3. `.reshape(bsz, seq_len, n_kv * n_rep, head_dim)` 把相邻的 `4` 和 `2` 合并成 `8`。因为内侧下标先递增，同一头的两份数据天然紧挨在一起，正好得到 `K0, K0, K1, K1, K2, K2, K3, K3`。

---

## 5. 注意力模块

齐备了 RMSNorm、RoPE 与 GQA 三个积木，我们就可以把它们组装成完整的 `Attention` 类了。

### 5.1 核心主干（7 步必懂）

如图 2-6 所示，输入隐藏状态 `[B, T, 768]` 和当前步的角度表 `[T, 96]` 进入模块后，顺着主干走完 7 步：

1. **线性投影**：用无偏置矩阵 $W_Q$（$768 \to 768$）、$W_K$（$768 \to 384$）、$W_V$（$768 \to 384$）算出合并后的查询、键、值；
2. **切分多头**：查询切成 `[B, T, 8, 96]`，键和值各切成 `[B, T, 4, 96]`；
3. **QK-Norm**：对查询和键的 96 维头做 RMSNorm（$\epsilon = 10^{-6}$），值保持不动；
4. **RoPE 旋转**：给归一化后的查询和键施加旋转位置编码，值依然不动；
5. **GQA 扩展与换轴**：把 4 头键值扩展为 8 头，并将三者的「头维」换到「序列维」之前，形状统一为 `[B, 8, T, 96]`；
6. **缩放点积与掩码**：在最后两维计算得分、加因果掩码、求 Softmax 权重并乘 `V`，得到 `[B, 8, T, 96]`；
7. **拼头输出**：换回 `[B, T, 8, 96]` 并合并成 `[B, T, 768]`，最后乘输出矩阵 $W_O$（$768 \to 768$）。

<div align="center">
  <img src="./images/102-attention.svg" alt="注意力模块从输入线性映射到多头合并输出的完整数据流与张量形状变化" width="94%">
  <p>图 2-6　因果自注意力的数据流</p>
</div>

### 5.2 三项工程扩展（推理缓存、填充屏蔽与融合加速）

在 7 步主干之外，真实的 `Attention` 模块还包含三项工程机制（初次阅读只需先记住它们各自解决什么问题，第 4、7 讲会反复用到）：

- **历史键值缓存（KV Cache）**：逐字生成文本时，前面已经算过的历史键和值不会再变，每步重算太浪费。因此模块支持把历史缓存沿序列维拼在当前新算的 `k, v` 前面（总长记为 $T_k = T_{\text{past}} + T$）。**注意缓存保存节点必须放在 `repeat_kv` 之前**——只存 4 头的 `[B, T_k, 4, 96]`，既省一半显存，又防止下一步把 8 头缓存再次重复成 16 头！同时，历史位置对新查询全部可见，所以 $T \times T$ 的上三角 $-\infty$ 掩码只加在得分矩阵最后新增的 $T$ 列上（见图 2-7）。预训练阶段一次喂入整句，不启用缓存（$T_k = T$）。
- **填充掩码（Padding Mask）与 Dropout**：一个批次里短句末尾补有填充 token（PAD），外部可传入 `[B, T_k]` 的 0/1 掩码（1 有效、0 填充）。在 Softmax 前给填充列加上 $-10^9$，让其权重趋近于 0。另外在权重矩阵和输出矩阵后各放一层 Dropout（训练时按比例 $p$ 随机置零防过拟合；预训练默认 $p = 0$ 不生效）。
- **双计算路径（SDPA 融合算子 vs 手写分步）**：当 PyTorch 支持 **SDPA（Scaled Dot-Product Attention，缩放点积注意力融合算子）**，且同时满足 `seq_len > 1`、无历史缓存、无填充掩码时，模块会直接调用底层融合算子。这样可以省去在显存中显式存储整张 `[B, 8, T, T]` 得分矩阵的开销。其余情况（如单步生成 `T = 1`、带缓存或带填充掩码）则走手写分步路径。两条路径数学等价，仅存在微小的浮点舍入差异。

<div align="center">
  <img src="./images/102-kv-cache-mask.svg" alt="KV Cache 在 4 头阶段保存的节点以及得分矩阵最后 T 列叠加局域因果掩码的示意图" width="94%">
  <p>图 2-7　KV Cache 保存节点与局域因果掩码</p>
</div>

完整实现如下（代码按「初始化 → 投影与位置旋转 → 缓存拼接与扩头 → 双路径算注意力 → 拼回输出」五段组织）：

```python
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
        q = q.view(bsz, seq_len, self.n_local_heads, self.head_dim)  # [B, T, 8, 96]
        k = k.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)  # [B, T, 4, 96]
        v = v.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        q, k = self.q_norm(q), self.k_norm(k)  # V 不归一化
        cos, sin = position_embeddings  # 当前步的余弦与正弦表 [T, 96]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)  # V 不旋转
        if past_key_value is not None:
            k = torch.cat((past_key_value[0], k), dim=1)
            v = torch.cat((past_key_value[1], v), dim=1)
        past_kv = (k, v) if use_cache else None  # 重复头之前，[B, T_total, 4, 96]
        q = q.transpose(1, 2)  # [B, 8, T, 96]，矩阵乘在最后两维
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
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)  # [B, T, 768]
        return self.resid_dropout(self.o_proj(output)), past_kv
```

按这五个阶段逐段对照源码：

1. **初始化（`__init__`）**：读取 8 个查询头与 4 个键值头，算出重复倍数 `self.n_rep = 2`。四个投影层全部设置 `bias=False`，其中 `q_proj`、`o_proj` 宽 768，`k_proj`、`v_proj` 宽 384。`self.q_norm` 和 `self.k_norm` 宽度都是单头 96。`self.flash` 检查当前 PyTorch 是否内置 SDPA 并与配置开关取与。
2. **投影、分头、QK-Norm 与 RoPE**：投影后用 `.view(...)` 切出头维（`q` 为 `[B, T, 8, 96]`，`k, v` 为 `[B, T, 4, 96]`），依次对 `q, k` 做 `q_norm`/`k_norm` 和 `apply_rotary_pos_emb`（`v` 始终不动）。
3. **缓存拼接与扩头换轴**：若有 `past_key_value`，用 `torch.cat(..., dim=1)` 把历史键值拼在序列维前面，并抢在 `repeat_kv` 之前把 4 头键值存进 `past_kv`。随后把 `k, v` 扩成 8 头，三者一起 `.transpose(1, 2)` 变成 `[B, 8, 序列长, 96]`。
4. **双路径计算注意力**：
   - **SDPA 快路径**：当 `use_flash` 四个条件同时满足时，直接调 `F.scaled_dot_product_attention(..., is_causal=True)`，仅训练态启用 `dropout_p`。
   - **手写路径**：先算 `scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.head_dim)`（形状 `[B, 8, T, T_k]`）。接着用 `torch.full(...).triu(1)` 生成严格上三角 $-\infty$ 方阵，加在 `scores[:, :, :, -seq_len:]` 上（见 [附录 A.5：掩码与索引操作](./appendix/A-pytorch-basics.md#a5-掩码与索引操作triu--masked_fill--布尔索引)）。若传入 `[B, T_k]` 的 `attention_mask`，两次 `.unsqueeze` 扩成 `[B, 1, 1, T_k]` 后，广播加上 `(1.0 - mask) * -1e9`。最后按尾维做 Softmax、转回原精度并右乘 `v`。
5. **拼回输出**：`output` 从 `[B, 8, T, 96]` 经 `.transpose(1, 2).reshape(bsz, seq_len, -1)` 拼回 `[B, T, 768]`，过 `o_proj` 与 `resid_dropout` 后和 `past_kv` 一起返回。

---

## 6. 前馈网络

注意力子层虽然把上下文信息汇集到了当前位置，但它的核心操作（加权求和 + 线性投影）本质上都是**线性组合**。如果整张网络只有线性变换，哪怕叠 100 层也等价于一层矩阵乘法，表达能力非常有限。

因此，每个 Transformer Block 在注意力之后紧接第二个子层——**前馈网络（Feed-Forward Network，简称 FFN）**。它不在词与词之间传话，而是对每个位置的 768 维向量各自做一次高维的**非线性特征加工**。

> **直觉理解**：MiniMind 用的 **SwiGLU** 前馈网络像一扇「智能调节闸门」。它把输入向量同时送进两条支路扩展到 2432 维：右路（`up` 支）负责提出 2432 维候选特征，左路（`gate` 支）经过平滑的非线性激活函数 **SiLU** 充当「开关阀门」，两者逐元素相乘决定哪些特征放行、哪些抑制，最后再压回 768 维。

先看左路用的激活函数 **SiLU**（Sigmoid Linear Unit，又称 Swish）。记 Sigmoid 函数为 $\sigma(z) = 1 / (1 + e^{-z})$（输出恒在 0 到 1 之间），SiLU 定义为输入与自身 Sigmoid 值的乘积：

$$
\mathrm{SiLU}(z) = z\,\sigma(z) = \frac{z}{1 + e^{-z}}.
$$

看三个典型点就能记住它的脾气：$z$ 是较大的正数时，$\sigma(z) \approx 1$，几乎原样放行；$z$ 是较大的负数时，$\sigma(z) \approx 0$，响应被压到 0；在 $z = 0$ 附近则平滑过渡且处处可导（在 $z \approx -1.28$ 处取到极小值约 $-0.28$）。

基于 SiLU，SwiGLU 准备了三张无偏置线性矩阵（默认 $d = 768$，$d_{\mathrm{ff}} = 2432$）：门控矩阵 $W_{\mathrm{gate}} \in \mathbb{R}^{d_{\mathrm{ff}} \times d}$、候选特征矩阵 $W_{\mathrm{up}} \in \mathbb{R}^{d_{\mathrm{ff}} \times d}$ 与压缩矩阵 $W_{\mathrm{down}} \in \mathbb{R}^{d \times d_{\mathrm{ff}}}$。单个位置向量 $x \in \mathbb{R}^{d}$ 的计算公式为：

$$
\mathrm{SwiGLU}(x)
= W_{\mathrm{down}}\big(\mathrm{SiLU}(W_{\mathrm{gate}} x) \odot W_{\mathrm{up}} x\big).
$$

注意括号里的 $\odot$ 是逐元素相乘，不是矩阵乘法。也正是因为 SwiGLU 比传统两层 FFN 多了一张矩阵，第 1 讲才把中间宽度设成约 $\pi d \approx 2432$（而不是传统两层网络的 $4d = 3072$），让整体参数量保持均衡。双支路结构与 SiLU 曲线见图 2-8：

<div align="center">
  <img src="./images/102-swiglu.svg" alt="SwiGLU 前馈网络的双支路门控结构与 SiLU 激活函数曲线" width="92%">
  <p>图 2-8　SwiGLU 与门控曲线</p>
</div>

实现非常简洁，直接对照公式写出三个无偏置线性层和激活函数即可：

```python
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
```

- **可选参数预留**：`intermediate_size = intermediate_size or config.intermediate_size` 在未传入时回退到默认值 2432；留出这个参数是为了第 8 讲扩展混合专家（MoE）时，能按需指定不同的专家宽度。
- **激活函数查表与前向形状**：`ACT2FN` 是 `transformers.activations` 提供的激活函数字典，按 `config.hidden_act`（默认 `"silu"`）取出 `SiLU`。前向时，`x`（`[B, T, 768]`）经 `gate_proj` 和 `up_proj` 并行变成两个 `[B, T, 2432]` 张量，左路激活后用 `*` 逐元素相乘，再由 `down_proj` 压回 `[B, T, 768]`。

---

## 7. 常见错误与排查

实现本讲模块时，初学者最容易踩中以下三个坑：

> **常见错误 1：因果掩码的屏蔽位置填成 `0` 而不是 `-inf`**。
> 因为 $\exp(0) = 1 \neq 0$，填 `0` 会让未来位置依然分到正权重，模型在训练时直接偷看下文导致损失虚低、生成胡言乱语。正确写法是填 `float("-inf")`，确保 $\exp(-\infty) = 0$。

> **常见错误 2：KV Cache 保存在 `repeat_kv` 之后**。
> 如果把已经扩展成 8 头的键值存进缓存，下一轮解码传入后 `repeat_kv` 会再乘一次 2，直接变成 16 头导致维度报错。缓存必须保存在 `repeat_kv` 之前（4 头）。

> **常见错误 3：对 `transpose` 后的张量直接调 `.view(...)` 报错**。
> `transpose(1, 2)` 只改步长元数据，内存不再连续，直接 `.view(...)` 会抛 `RuntimeError: view size is not compatible...`。应当像本讲第 5 节那样改用 `.reshape(...)`，或者先调 `.contiguous()` 再 `.view(...)`（见 [附录 A.2](./appendix/A-pytorch-basics.md#a2-维度变换与内存连续性view--transpose--contiguous)）。

---

## 8. 运行测试

在仓库根目录运行第 2 讲的配套测试脚本：

```bash
python -m pytest test/test_102_attention.py -q
```

测试脚本会自动核对 RMSNorm 的单位均方根性质、RoPE 的频率与相对位移不变性、`repeat_kv` 的头序、SwiGLU 的形状与数值，以及注意力模块在 SDPA 快路径与手写分步路径下的因果性（修改未来 token 时前面位置的输出完全不变）。

---

## 9. 本讲小结

- **因果自注意力**通过 Query/Key/Value 实现上下文信息聚合：内积除以 $\sqrt{d_h}$ 防止 Softmax 权重坍缩，上三角 $-\infty$ 掩码在并行训练时堵住偷看未来的漏洞。
- **RMSNorm** 省去减均值步骤，在 `float32` 下按均方根缩放向量，同时用于注意力内的 QK-Norm（96 维）与主干归一化（768 维）。
- **RoPE** 把 96 维拆成 48 对不同转速的二维旋转，不改变向量模长，且使查询与键的内积只依赖相对位移 $n - m$。
- **GQA** 用 4 组键值服务 8 个查询头，在 `repeat_kv` 之前缓存 4 头 KV Cache 可省一半推理显存；**SwiGLU** 通过双支路门控为每个位置提供非线性特征加工。

---

## 10. 思考题与练习

1. 取 $\epsilon = 0$、$w = \mathbf{1}$，输入向量为 $(2, 0, 0, 0)$。均方根归一化的输出向量是什么？该输出向量的均方根是多少？
    <details>
    <summary>参考</summary>
    分量平方的均值为 $(4 + 0 + 0 + 0) / 4 = 1$，缩放分母为 $\sqrt{1 + 0} = 1$，因此输出向量仍为 $(2, 0, 0, 0)$，其均方根也是 $1$。
    </details>

2. 当查询为 8 头、键和值为 4 头时，重复倍数 $n_{\mathrm{rep}}$ 是多少？经键值头连续重复后，键张量的形状从 `[B, T, 4, 96]` 变成什么？其中哪两个头与原来的第 0 头完全相同？
    <details>
    <summary>参考</summary>
    $n_{\mathrm{rep}} = 8 / 4 = 2$。张量形状变为 `[B, T, 8, 96]`。由于每个原头沿内侧维度连续重复 2 次，合并后的第 0 头与第 1 头均等于原来的第 0 头。
    </details>

3. 在第 1.2 节 $T = 4$ 的因果掩码矩阵 $M$ 下，位置 2 的查询能够使用哪些位置的键和值？为什么位置 3 不会影响位置 2 的输出？
    <details>
    <summary>参考</summary>
    位置 2 能够使用位置 0、1、2 的键和值。位置 3 对应的掩码项 $M_{23} = -\infty$，加到得分上后经 $\exp(-\infty) = 0$，归一化权重严格为 0。
    </details>

4. 在第 1.3 节的数值算例中，位置 0 的注意力输出是多少？位置 1 对键 0 与键 1 的权重精确表达式是什么？若去掉因果掩码使位置 1 也能看见键 2，位置 1 的权重会集中到哪一个键上？
    <details>
    <summary>参考</summary>
    位置 0 只有自身一个可见位置，权重为 1，输出等于 $v_0 = 10$。位置 1 对键 0 与键 1 的权重分别为 $1/(1+e)$ 与 $e/(1+e)$。若位置 1 也能看见键 2（得分为 5），该得分与次大得分 1 的指数比为 $e^4 \approx 54.6$，权重将高度集中到键 2（约占 $0.976$）。
    </details>

5. 设 $R_m$ 为位置 $m$ 的 RoPE 旋转变换，内积 $\langle R_4 q, R_9 k \rangle$ 等于 $\langle R_0 q, R_s k \rangle$ 中的哪个位置下标 $s$？
    <details>
    <summary>参考</summary>
    RoPE 旋转后的内积仅取决于相对位移 $n - m = 9 - 4 = 5$，且位置 0 的旋转 $R_0$ 为恒等变换，故 $s = 5$。
    </details>

6. 在 SwiGLU 前馈网络中，`SiLU` 激活函数作用在哪一支线性映射的输出上？两支逐元素相乘后的结果在默认规格下是什么形状？
    <details>
    <summary>参考</summary>
    `SiLU` 仅作用在门控支 $W_{\mathrm{gate}}$（代码中为 `gate_proj`）的输出上，候选特征支 $W_{\mathrm{up}}$（代码中为 `up_proj`）保持线性输出。在默认规格下，两支逐元素相乘后的张量形状为 `[B, T, 2432]`。
    </details>

7. 设处于评估模式（或 `dropout = 0`），若只修改输入序列中位置 5 及其后的 token，位置 0 到位置 4 的注意力子层输出是否会改变？位置 5 的输出是否会改变？
    <details>
    <summary>参考</summary>
    由于因果掩码屏蔽了所有 $j > t$ 的未来位置，位置 $t$ 的输出仅依赖位置 0 至 $t$ 的输入，因此位置 0 到 4 的输出完全不变。而位置 5 的查询、键、值均随位置 5 的输入改变，且对角线处权重为正，故位置 5 的输出会改变。
    </details>

8. **动手练习（验证缩放因子 $\sqrt{d_h}$）**：在 Python 中随机生成两个形状为 `[1000, 96]` 的标准正态分布张量 `q`、`k`，分别打印未缩放内积 `(q * k).sum(-1).std()` 与缩放后内积 `((q * k).sum(-1) / 96**0.5).std()`，观察两者的数值是否分别接近 `9.8` 与 `1.0`。
    <details>
    <summary>参考</summary>
    运行 `q, k = torch.randn(1000, 96), torch.randn(1000, 96)` 后，未缩放内积的标准差约为 `9.6–10.0`（理论值 $\sqrt{96} \approx 9.80$），除以 $\sqrt{96}$ 后标准差落回 `1.0` 附近，直接印证了第 1.2 节的方差推导。
    </details>

9. **动手练习（验证 KV Cache 局域掩码）**：假设历史缓存长度 `T_past = 3`、当前步新输入 `seq_len = 1`（逐字生成），此时得分矩阵 `scores` 的形状是 `[B, 8, 1, 4]`。切片 `scores[:, :, :, -1:]` 选中的是哪一列？`torch.full((1, 1), float("-inf")).triu(1)` 的元素值是多少？
    <details>
    <summary>参考</summary>
    `scores[:, :, :, -1:]` 选中最后一列（即当前新 token 自己的键 `k3`）。`triu(1)` 只保留主对角线上方的元素，而 $1 \times 1$ 矩阵没有主对角线上方的元素，因此矩阵唯一的元素是 `0.0`。这意味着新 token 可以看见全部 3 个历史键和它自己。
    </details>
