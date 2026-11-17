# 第 2 讲　注意力、RoPE 与前馈网络

第 1 讲确定了 Transformer Block 的内部组成：每个 Block 包含因果自注意力与前馈网络两个子层，子层入口处作均方根归一化，子层出口处作残差相加。本讲进入 Block 内部，推导并实现这两个子层及其依赖的基础运算组件，子层外围的入口归一化与残差连接则留在第 3 讲组装完整 Block 时实现。

本讲沿用第 1 讲定义的默认规格：隐藏层维度 $d = 768$，Query 头数 $8$，Key 与 Value 头数 $4$，单头维度 $d_h = 96$，前馈网络中间层宽度 $2432$。后文张量形状中的 $B$ 表示批大小，$T$ 表示序列长度。

全讲按计算依赖关系分为六节：第 1 节推导因果自注意力的基本算法与多头结构；第 2 节至第 4 节依次推导并实现内积之前所需的均方根归一化、旋转位置编码与分组查询注意力；第 5 节将上述组件装配为完整的注意力模块；第 6 节推导并实现基于 SwiGLU 的前馈网络。

## 1. 因果自注意力

因果自注意力是 Transformer Block 中负责在不同位置之间传递信息的子层，其输入与输出张量的形状均为 $[B, T, d]$（其中 $d = 768$）。输入与输出保持相同形状，第 3 讲才能将子层的输入直接加到输出上以完成残差连接。

记序列中位置 $t$ 的输入向量为 $x_t \in \mathbb{R}^{d}$。第 1 讲已将 $768$ 维隐藏状态切分为 $8$ 个并行计算的注意力头，每个头的维度为 $d_h = 96$。本节先在一个注意力头上定义基本算法：该头在位置 $t$ 的输出向量记为 $y_t \in \mathbb{R}^{d_h}$，在因果约束下，$y_t$ 仅由当前及之前位置的输入 $x_0, \ldots, x_t$ 共同决定。

### 1.1 查询、键与值

对于同一个输入向量 $x_t$，单头注意力通过三个不含偏置项的线性映射，分别计算出位置 $t$ 的查询向量（Query）$q_t$、键向量（Key）$k_t$ 与值向量（Value）$v_t$，三者均属于 $\mathbb{R}^{d_h}$：

$$
q_t = W_Q x_t, \qquad k_t = W_K x_t, \qquad v_t = W_V x_t.
$$

其中 $W_Q$、$W_K$、$W_V$ 均为形状是 $d_h \times d$ 的参数矩阵。式中不含常数偏置，映射均通过原点；矩阵的每一行与 $x_t$ 作内积即得到输出向量的一个分量，这与第 1 讲将 $768$ 维映射到 $6400$ 维的线性输出层属于同一种运算。由于三组参数矩阵各自独立并在训练中更新，同一个 $x_t$ 映射出的 $q_t$、$k_t$、$v_t$ 一般互不相同；而在同一个头内部，序列的全部位置 $t = 0, \ldots, T-1$ 共用同一组 $W_Q$、$W_K$、$W_V$，不同位置之间的差异仅来自各自的输入 $x_t$。

在信息检索的视角下，这三类向量承担不同的职责：查询 $q_t$ 是当前位置 $t$ 用于主动检索的特征，键 $k_j$ 是历史位置 $j$ 供比对的特征，值 $v_j$ 则是位置 $j$ 被选中后汇入输出的内容表示。位置 $t$ 的单头输出 $y_t$ 定义为各个位置值向量 $v_j$ 的加权平均，而每个位置分得的权重由当前查询 $q_t$ 与该位置键 $k_j$ 的匹配程度决定。

两个 $d_h$ 维向量的匹配程度用内积（点积）度量，即对应分量乘积之和：

$$
q_t^{\mathsf T} k_j = \sum_{i=1}^{d_h} (q_t)_i (k_j)_i.
$$

当两个向量的方向接近且模长较大时，内积取较大的正值；当两向量正交（内积为 $0$）时，这一对查询与键不产生额外的权重偏向。

### 1.2 得分、缩放与因果 mask

位置 $t$ 的查询对位置 $j$ 的键所打出的注意力得分 $s_{tj}$，定义为两者的内积除以 $\sqrt{d_h}$：

$$
s_{tj} = \frac{q_t^{\mathsf T} k_j}{\sqrt{d_h}}.
$$

分母中的 $\sqrt{d_h}$ 用于抵消维度累加带来的方差膨胀。内积是 $d_h$ 项分量乘积 $(q_t)_i (k_j)_i$ 的总和。若假定查询与键的各个分量相互独立、均值均为 $0$、方差均为 $1$，则单次乘积 $(q_t)_i (k_j)_i$ 的均值仍为 $0$，方差仍为 $1$；再假定不同维度上的乘积互不相关，则 $d_h$ 个均值为 $0$ 的不相关随机变量相加后，总和的方差等于各分量方差之和 $d_h$，标准差随之扩大为 $\sqrt{d_h}$。在默认规格 $d_h = 96$ 下，未缩放内积的标准差约为 $\sqrt{96} \approx 9.80$，得分公式除以 $\sqrt{d_h}$ 正是为了将得分的标准差拉回 $1$ 附近。

计算出位置 $t$ 对各个位置的一行得分后，使用与第 1 讲输出层相同的 softmax 函数将其转化为非负且总和为 $1$ 的概率权重。对一行有限实数 $z_0, \ldots, z_{n-1}$，第 $j$ 项的 softmax 值为：

$$
\mathrm{softmax}(z)_j = \frac{\exp(z_j)}{\sum_{i} \exp(z_i)}.
$$

由于指数函数增长极快，当两个得分相差 $10$ 时，较大项与较小项的指数之比高达 $e^{10} \approx 22026$，较小项分得的权重将趋近于 $0$。若不除以 $\sqrt{d_h}$，标准差约为 $9.80$ 的内积很容易产生量级为 $10$ 的差值，使注意力权重退化为只集中在最大的一项上；反之，若将除数误取为 $d_h$，得分的标准差会缩小至 $1/\sqrt{d_h} \approx 0.10$，各位置的指数值几乎相等，权重又会退化为接近均匀分布。因此分母取为标准差 $\sqrt{96}$。

语言模型的自回归性质要求位置 $t$ 的输出不能利用未来位置 $j > t$ 的信息，即 $j > t$ 处的注意力权重必须严格为 $0$。为了在矩阵运算中统一实现这一因果约束，在进入 softmax 之前，向得分矩阵叠加一个形状同为 $T \times T$ 的因果掩码矩阵 $M$：

$$
M_{tj} =
\begin{cases}
0, & j \le t, \\
-\infty, & j > t.
\end{cases}
$$

对于 $j \le t$ 的可见位置，得分加上 $0$ 后保持不变；对于 $j > t$ 的未来位置，得分加上 $-\infty$ 后仍为 $-\infty$，由于 $\exp(-\infty) = 0$，该位置在 softmax 的分子和分母中贡献均为 $0$，所得权重严格为 $0$。由于每一行在对角线 $j = t$ 处所加掩码均为 $0$，每行至少包含位置自身这一个有限得分，softmax 的分母不会出现除以 $0$ 的情况。（若将 $M$ 全取为 $0$，则任意位置均可参考序列的全部位置，称为双向注意力。）叠加掩码后，位置 $t$ 的权重分布与单头输出表示为：

$$
\alpha_{t,\cdot} = \mathrm{softmax}(s_{t,\cdot} + M_{t,\cdot}),
\qquad
y_t = \sum_{j=0}^{t} \alpha_{tj}\, v_j.
$$

由于 $\alpha_{tj} \ge 0$ 且 $\sum_{j=0}^{t} \alpha_{tj} = 1$，输出 $y_t$ 即为位置 $0$ 至位置 $t$ 值向量的加权平均。当序列长度 $T = 4$ 时，掩码矩阵 $M$ 的具体取值如下表所示（表中的 $0$ 与 $-\infty$ 是加在得分上的掩码项，而非归一化后的权重）：

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead>
    <tr>
      <th align="center" style="text-align:center;white-space:nowrap">查询位置 t \ 键位置 j</th>
      <th align="center" style="text-align:center;white-space:nowrap">0</th>
      <th align="center" style="text-align:center;white-space:nowrap">1</th>
      <th align="center" style="text-align:center;white-space:nowrap">2</th>
      <th align="center" style="text-align:center;white-space:nowrap">3</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center">0</td><td align="center">0</td><td align="center">−∞</td><td align="center">−∞</td><td align="center">−∞</td></tr>
    <tr><td align="center">1</td><td align="center">0</td><td align="center">0</td><td align="center">−∞</td><td align="center">−∞</td></tr>
    <tr><td align="center">2</td><td align="center">0</td><td align="center">0</td><td align="center">0</td><td align="center">−∞</td></tr>
    <tr><td align="center">3</td><td align="center">0</td><td align="center">0</td><td align="center">0</td><td align="center">0</td></tr>
  </tbody>
</table>

在第 $0$ 行中，仅第 $0$ 列保留有限得分，其余列均为 $-\infty$，故经 softmax 后位置 $0$ 对自身的权重恒为 $1$，输出 $y_0 = v_0$，与该有限得分的具体数值无关；在第 $2$ 行中，仅键 $0$、$1$、$2$ 获得非零权重。

将一个头上全部 $T$ 个位置的查询、键、值按行排成矩阵 $Q$、$K$、$V$，三者的形状均为 $[T, d_h]$，则全序列的单头因果自注意力可写为紧凑的矩阵形式：

$$
\mathrm{Attention}(Q, K, V)
= \mathrm{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_h}} + M\right) V.
$$

式中 $QK^{\mathsf T}$ 的形状为 $[T, T]$，其第 $t$ 行第 $j$ 列恰为内积 $q_t^{\mathsf T} k_j$；按行执行 softmax 得到形状为 $[T, T]$ 的权重矩阵后，再右乘形状为 $[T, d_h]$ 的值矩阵 $V$，所得结果矩阵的形状仍为 $[T, d_h]$，其第 $t$ 行即为 $y_t$。当输入包含 $B$ 条序列且并列多个注意力头时，矩阵乘法仅作用于最后两维（序列维与头维度）。

### 1.3 数值例子

为具体核对上述矩阵流程，取序列长度 $T = 3$、单头维度 $d_h = 1$（此时 $\sqrt{d_h} = 1$，缩放得分等于内积本身），并直接给定三个位置的标量查询、键与值：

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead>
    <tr>
      <th align="center" style="text-align:center;white-space:nowrap">量</th>
      <th align="center" style="text-align:center;white-space:nowrap">位置 0</th>
      <th align="center" style="text-align:center;white-space:nowrap">位置 1</th>
      <th align="center" style="text-align:center;white-space:nowrap">位置 2</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center"><code>q</code></td><td align="center">1</td><td align="center">1</td><td align="center">0</td></tr>
    <tr><td align="center"><code>k</code></td><td align="center">0</td><td align="center">1</td><td align="center">5</td></tr>
    <tr><td align="center"><code>v</code></td><td align="center">10</td><td align="center">40</td><td align="center">90</td></tr>
  </tbody>
</table>

未加掩码前，由 $s_{tj} = q_t k_j$ 算得的 $3 \times 3$ 原始得分矩阵如下表所示：

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead>
    <tr>
      <th align="center" style="text-align:center;white-space:nowrap">查询 \ 键</th>
      <th align="center" style="text-align:center;white-space:nowrap">0</th>
      <th align="center" style="text-align:center;white-space:nowrap">1</th>
      <th align="center" style="text-align:center;white-space:nowrap">2</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center">0</td><td align="center">0</td><td align="center">1</td><td align="center">5</td></tr>
    <tr><td align="center">1</td><td align="center">0</td><td align="center">1</td><td align="center">5</td></tr>
    <tr><td align="center">2</td><td align="center">0</td><td align="center">0</td><td align="center">0</td></tr>
  </tbody>
</table>

由于位置 $0$ 与位置 $1$ 的查询均为 $1$，前两行得分相同，数值上等于键序列本身；位置 $2$ 的查询为 $0$，故第 $2$ 行得分全为 $0$。加上因果掩码 $M$ 后，位于主对角线上方的未来项 $(0,1)$、$(0,2)$ 与 $(1,2)$ 被替换为 $-\infty$：

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead>
    <tr>
      <th align="center" style="text-align:center;white-space:nowrap">查询 \ 键</th>
      <th align="center" style="text-align:center;white-space:nowrap">0</th>
      <th align="center" style="text-align:center;white-space:nowrap">1</th>
      <th align="center" style="text-align:center;white-space:nowrap">2</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center">0</td><td align="center">0</td><td align="center">−∞</td><td align="center">−∞</td></tr>
    <tr><td align="center">1</td><td align="center">0</td><td align="center">1</td><td align="center">−∞</td></tr>
    <tr><td align="center">2</td><td align="center">0</td><td align="center">0</td><td align="center">0</td></tr>
  </tbody>
</table>

按行执行 softmax 并与值向量 $v = (10, 40, 90)^{\mathsf T}$ 相乘，三个位置的计算结果如下：

位置 $0$ 仅保留 $j = 0$ 处的有限得分 $0$，归一化后权重 $\alpha_{00} = 1$，其余权重为 $0$，因此 $y_0 = 1 \times 10 = 10 = v_0$，未来位置的 $v_1$ 与 $v_2$ 不参与求和。

位置 $1$ 保留 $j = 0$ 与 $j = 1$ 处的得分 $0$ 和 $1$，对应的注意力权重为

$$
\alpha_{10} = \frac{e^0}{e^0 + e^1} = \frac{1}{1+e} \approx 0.269, \qquad
\alpha_{11} = \frac{e^1}{e^0 + e^1} = \frac{e}{1+e} \approx 0.731.
$$

加权平均输出为

$$
y_1 = \alpha_{10} \cdot 10 + \alpha_{11} \cdot 40 = \frac{10 + 40e}{1+e} \approx 31.93.
$$

由于查询 $q_1$ 与键 $k_1$ 的内积更大，$y_1$ 向 $v_1 = 40$ 偏移。若不加因果掩码而让位置 $1$ 看见位置 $2$ 的键 $k_2 = 5$，三个得分将是 $0, 1, 5$，最大项与次大项的指数比达到 $e^4 \approx 54.6$，位置 $2$ 将分走约 $0.976$ 的权重；因果掩码恰好屏蔽了这一未来高分项，保证 $v_2$ 不影响 $y_1$。

位置 $2$ 的三个可见位置得分均为 $0$，指数相等，故权重平分为 $\alpha_{20} = \alpha_{21} = \alpha_{22} = 1/3$，输出为三个值的算术平均：

$$
y_2 = \frac{10 + 40 + 90}{3} = \frac{140}{3} \approx 46.67.
$$

图 2-1 汇总了单头因果自注意力的矩阵计算流与上述数值算例。若将位置 $2$ 的值 $v_2 = 90$ 改为其他数值，$y_0$ 与 $y_1$ 的计算式中均不含 $v_2$，前两个位置的输出保持不变。

<div align="center">
  <img src="./images/102-causal-mech.svg" alt="单头因果自注意力的矩阵计算流程与 T=3 数值算例" width="92%">
  <p>图 2-1　单头因果自注意力的计算与算例</p>
</div>

### 1.4 多头并行与机制演进

单个注意力头在每个位置上只能生成一套权重分布，因而只能按一种匹配模式聚合上下文。为了在同一层内同时捕捉多种关联，模型将 $d = 768$ 维隐藏状态拆分为 $8$ 个注意力头，每个头维度为 $d_h = 96$（满足 $8 \times 96 = 768$）。第 $h$ 个头拥有各自的参数矩阵 $W_Q^{(h)}$、$W_K^{(h)}$、$W_V^{(h)} \in \mathbb{R}^{96 \times 768}$，独立按第 1.2 节算出单头输出 $y_t^{(h)} \in \mathbb{R}^{96}$。随后，将 $8$ 个头的输出按顺序拼接为向量 $z_t \in \mathbb{R}^{768}$，再左乘一个形状为 $768 \times 768$ 的无偏置输出矩阵 $W_O$，将各头提取的特征线性混合回全部 $768$ 个维度，得到注意力子层在位置 $t$ 的最终输出 $W_O z_t$。

将 $8$ 个查询头的参数矩阵 $W_Q^{(0)}, \ldots, W_Q^{(7)}$ 上下叠放为一个 $768 \times 768$ 的合并矩阵后，一次矩阵乘法即可算出全部 $8$ 个头的查询向量，再按每头 $96$ 维切开，形状为 $[B, T, 8, 96]$。若键和值同样设置 $8$ 个独立头，其合并矩阵也都是 $768 \times 768$。

第 1.2 节的基本算法直接将线性映射得到的 $q_t$ 与 $k_j$ 代入内积，并假定了查询、键、值的头数完全相等。在 MiniMind 的注意力模块中，从切分多头到计算内积之间依次引入了三项关键机制：

<table align="center" style="width:auto;max-width:100%;margin:0 auto">
  <thead>
    <tr>
      <th align="center" style="text-align:center;white-space:nowrap">演进机制</th>
      <th align="center" style="text-align:center;white-space:nowrap">解决的问题</th>
      <th align="center" style="text-align:center;white-space:nowrap">具体做法</th>
      <th align="center" style="text-align:center;white-space:nowrap">对应章节</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">1. 头内归一化（QK-Norm）</td>
      <td align="center">训练中查询与键的向量模长可能急剧增大，导致内积过大、softmax 权重饱和</td>
      <td align="center">分头后对每个头的 96 维查询和键分别按均方根缩放至 1 附近（值向量不作缩放）</td>
      <td align="center">第 2 节</td>
    </tr>
    <tr>
      <td align="center">2. 旋转位置编码（RoPE）</td>
      <td align="center">词嵌入仅由 token id 决定，纯内积与因果掩码均无法区分两个可见位置之间的相对距离</td>
      <td align="center">将每个头的 96 维查询和键分成 48 对，按位置编号作正交旋转，使内积仅依赖相对位移</td>
      <td align="center">第 3 节</td>
    </tr>
    <tr>
      <td align="center">3. 分组查询注意力（GQA）</td>
      <td align="center">8 套独立的键和值参数量较大，且逐 token 生成时保存历史键值占用显存过多</td>
      <td align="center">查询保持 8 头，键与值缩减为 4 头（合并矩阵为 384×768），每 2 个查询头共用一组键值</td>
      <td align="center">第 4 节</td>
    </tr>
  </tbody>
</table>

第 1.2 节除以 $\sqrt{d_h}$ 与此处的头内归一化虽然都起到稳定尺度的作用，但作用对象不同：头内归一化约束的是单个 $96$ 维向量自身的均方根长度，而除以 $\sqrt{d_h}$ 抵消的是 $d_h$ 个分量求和带来的方差倍数，两步操作均保留向量的方向信息。

## 2. RMSNorm

均方根层归一化（Root Mean Square Layer Normalization，简称 RMSNorm）用于将向量的分量缩放到均方根为 $1$ 的尺度附近。与传统的层归一化（LayerNorm）不同，RMSNorm 不计算也不减去分量的均值，仅按分量的均方根作除法缩放。设输入张量最后一维的宽度为 $d$，取该维上的一个向量 $x = (x_1, \ldots, x_d) \in \mathbb{R}^{d}$，记可学习的缩放权重向量为 $w \in \mathbb{R}^{d}$，数值稳定项为常数 $\epsilon > 0$，则 RMSNorm 定义为：

$$
\mathrm{RMSNorm}(x)
= w \odot \frac{x}{\sqrt{\displaystyle\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}.
$$

分母根号内的 $\frac{1}{d}\sum_{i=1}^{d} x_i^2$ 是向量各分量平方的算术平均，加上极小正数 $\epsilon$（本模型取 $\epsilon = 10^{-6}$）是为了防止当 $x$ 恰好为全零向量时出现除以 $0$ 的数值异常。权重 $w$ 的长度等于最后一维宽度 $d$，初值为全 $1$ 向量并在训练中更新，符号 $\odot$ 表示逐元素相乘。当 $w = \mathbf{1}$ 且 $\epsilon$ 相对于平方均值可忽略时，缩放后的向量 $y = x / \sqrt{\frac{1}{d}\sum x_i^2}$ 与原向量 $x$ 方向严格一致，且其均方根满足 $\sqrt{\frac{1}{d}\sum y_i^2} = 1$。例如取 $\epsilon = 0$、$w = \mathbf{1}$、输入 $x = (2, 0, 0, 0)$，其分量平方均值为 $(4+0+0+0)/4 = 1$，分母为 $\sqrt{1} = 1$，输出仍为 $(2, 0, 0, 0)$，均方根恰好为 $1$。

在模型中，RMSNorm 作用于两类不同维度的位置，如图 2-2 所示。第一处是注意力内部的头内归一化（QK-Norm）：查询与键按头切分为 $[B, T, 8, 96]$ 与 $[B, T, 4, 96]$ 之后，分别沿最后一维（$d = 96$）做均方根归一化，查询的 $8$ 个头共用同一组长度为 $96$ 的缩放权重，键的 $4$ 个头共用另一组长度为 $96$ 的缩放权重，值向量不作归一化。第二处是 Block 子层入口与模型出口归一化：作用于整条隐藏状态 $[B, T, 768]$，沿最后一维（$d = 768$）做均方根归一化，缩放权重长度为 $768$。

<div align="center">
  <img src="./images/102-rmsnorm.svg" alt="RMSNorm 的计算流程以及在头内 96 维与隐藏层 768 维上的作用位置" width="92%">
  <p>图 2-2　RMSNorm 的计算与作用位置</p>
</div>

本讲实现的全部代码均写入 `model/model_minimind.py`，接在第 1 讲的 `MiniMindConfig` 类之后。文件首部的导入语句及 `RMSNorm` 类的实现如下。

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

构造函数中的 `dim` 对应公式里的最后一维宽度 $d$，`eps` 为数值稳定项。`torch.ones(dim)` 创建长度为 `dim` 的全 $1$ 张量，经 `nn.Parameter` 包装为 `self.weight` 后，PyTorch 才会将其登记为模型的可训练参数并在反向传播中更新。类构造函数的 `eps` 缺省值为 $10^{-5}$，而模型在实例化时均会显式传入配置对象中的 `config.rms_norm_eps`（即 $10^{-6}$），覆盖该缺省值。

在 `forward` 中，由于半精度浮点数（如 `bfloat16` 或 `float16`）在计算平方和时容易发生数值上溢或精度损失，代码先通过 `x.float()` 将输入转为 32 位浮点数（`float32`）。`pow(2).mean(-1, keepdim=True)` 沿最后一维（`-1`）计算平方均值，并通过 `keepdim=True` 保留长度为 $1$ 的尾维（例如将 `[B, T, 8, 96]` 归约为 `[B, T, 8, 1]`），从而能够与形状为 `[B, T, 8, 96]` 的 `x.float()` 按广播规则逐元素相乘。`torch.rsqrt` 直接计算平方根的倒数 $1/\sqrt{\cdot}$，乘以 `x.float()` 后得到单位均方根张量 `y`。最后将长度为 `dim` 的 `self.weight` 沿最后一维广播乘到 `y` 上，并通过 `.type_as(x)` 转回输入张量原本的数据类型。

## 3. 旋转位置编码

第 1 节定义的注意力内积 $q_t^{\mathsf T} k_j$ 仅取决于两个位置的词向量内容：同一个 token 无论出现在序列的第 $1$ 个位置还是第 $100$ 个位置，经过词嵌入和线性映射后产生的查询或键向量完全相同；因果掩码 $M$ 也只能截断未来位置，无法反映两个可见位置之间相距多远。为了将位置信息引入注意力得分，模型采用旋转位置编码（Rotary Position Embedding，简称 RoPE），在计算内积之前对查询和键的分量成对施加二维旋转，旋转角度与所在位置编号成正比，而值向量 $v_j$ 不作旋转。

在每个注意力头的 $d_h = 96$ 个维度中，RoPE 将向量切分为 $48$ 对二维分量。配对方式不是取相邻的 $(2i, 2i+1)$，而是将前半段下标 $i$ 与后半段下标 $i + 48$ 配成第 $i$ 对（其中 $i = 0, 1, \ldots, 47$）。记第 $i$ 对在前半段的分量为 $u = x_i$，在后半段的分量为 $v = x_{i+48}$。当 token 位于序列位置 $m$（$m = 0, 1, \ldots, T-1$）时，将该对分量在二维平面上逆时针旋转角度 $m\theta_i$，其中第 $i$ 对的基础角频率 $\theta_i$ 定义为：

$$
\theta_i = (10^{6})^{-2i/96}.
$$

底数 $10^{6}$ 是位置编码的基础频率常数。由平面三角恒等式，旋转角度 $\varphi = m\theta_i$ 后的新分量 $(u', v')$ 为：

$$
\begin{aligned}
u' &= u \cos m\theta_i - v \sin m\theta_i, \\
v' &= u \sin m\theta_i + v \cos m\theta_i.
\end{aligned}
$$

写成矩阵乘法形式，即左乘一个 $2 \times 2$ 旋转矩阵：

$$
\begin{pmatrix} u' \\ v' \end{pmatrix}
=
\begin{pmatrix}
\cos\varphi & -\sin\varphi \\
\sin\varphi & \cos\varphi
\end{pmatrix}
\begin{pmatrix} u \\ v \end{pmatrix},
\qquad \varphi = m\theta_i.
$$

将上式两行分别平方相加，交叉项 $\pm 2uv\cos\varphi\sin\varphi$ 正好抵消，利用 $\cos^2\varphi + \sin^2\varphi = 1$ 可得：

$$
u'^2 + v'^2 = u^2 + v^2.
$$

这表明二维旋转是等距变换，不会改变任意一对分量的欧氏长度（从而也不会改变整个 $96$ 维向量的均方根长度，不破坏前一步头内归一化建立的尺度）。例如取 $(u, v) = (1, 0)$、转角 $\varphi = 1$ 弧度，旋转后的新分量为 $(\cos 1, \sin 1) \approx (0.540, 0.841)$，模长仍为 $1$。

记位置 $m$ 处作用于全部 $48$ 对分量的分块旋转变换为 $R_m$。由于上述 $2 \times 2$ 旋转矩阵的两个列向量模长均为 $1$ 且彼此正交，该矩阵是正交矩阵。几何上，将两个二维向量同时旋转相同的角度，它们之间的夹角与内积保持不变。因此，当位置 $m$ 的查询分量旋转 $m\theta_i$、位置 $n$ 的键分量旋转 $n\theta_i$ 后，若将两者同时反向旋转 $-m\theta_i$，查询分量即回到未旋转状态，而键分量的净转角变为 $(n - m)\theta_i$。将全部 $48$ 对分量的内积相加，整个头的内积满足：

$$
\langle R_m q,\, R_n k \rangle = \langle q,\, R_{n-m} k \rangle.
$$

上式表明，经过 RoPE 旋转后，位置 $m$ 的查询与位置 $n$ 的键之间的内积不再依赖绝对位置 $m$ 和 $n$ 各自的值，而只依赖两者的相对位移 $n - m$。特别地，在位置 $0$ 处转角为 $0$，旋转矩阵退化为单位矩阵（$R_0 = I$），故 $\langle R_m q, R_n k \rangle = \langle R_0 q, R_{n-m} k \rangle$。

为了避免对 $48$ 对分量逐一执行 $2 \times 2$ 矩阵乘法，观察前面 $u'$ 与 $v'$ 的展开式，可以将长度为 $96$ 的向量写为前后两半拼接的形式 $\mathbf{x} = [\mathbf{u}, \mathbf{v}]$（其中 $\mathbf{u}$ 为前 $48$ 维，$\mathbf{v}$ 为后 $48$ 维），并将后半段取负号移至前半段之前，构造重排向量 $[-\mathbf{v}, \mathbf{u}]$。与此同时，将长度为 $48$ 的余弦向量 $\cos(m\boldsymbol{\theta})$ 与正弦向量 $\sin(m\boldsymbol{\theta})$ 各自沿尾维复制拼接一次，扩充为长度为 $96$ 的向量（使得下标 $i$ 与下标 $i+48$ 处存放相同的 $\cos m\theta_i$ 与 $\sin m\theta_i$）。如此一来，整条 $96$ 维向量的旋转即可转化为两次逐元素乘法与一次加法：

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

图 2-3 展示了二维平面上的等长旋转几何关系、$96$ 维向量的跨半区配对方式，以及通过半段交换与复制角度表一次性完成旋转的整向量合成过程。

<div align="center">
  <img src="./images/102-rope.svg" alt="RoPE 的二维旋转几何性质、96 维跨半区配对与整向量旋转合成" width="92%">
  <p>图 2-3　一对分量的旋转与向量化计算</p>
</div>

对基础频率公式 $\theta_i = (10^6)^{-2i/96}$ 两端取以 $10$ 为底的常用对数，可得：

$$
\log_{10}\theta_i = \log_{10}\!\big((10^{6})^{-2i/96}\big) = -6 \times \frac{2i}{96} = -\frac{i}{8}.
$$

$\log_{10}\theta_i$ 是配对序号 $i$ 的线性函数，随着 $i$ 从 $0$ 增加到 $47$，$\log_{10}\theta_i$ 从 $0$ 均匀下降至 $-47/8 = -5.875$，即 $\theta_i$ 随 $i$ 呈指数衰减。如图 2-4 所示，不同序号 $i$ 的分量对构成了不同尺度的位置时钟：$i = 0$ 时 $\theta_0 = 1$ 弧度/位置，位置每前进 $1$ 步就旋转 $1$ 弧度（约 $2\pi \approx 6.28$ 个位置转完一整圈），余弦值 $\cos(m\theta_0)$ 在相邻位置之间剧烈变化，对局部近邻次序高度敏感；$i = 8$ 时 $\theta_8 = 0.1$ 弧度/位置，周期约为 $62.8$ 个位置，用于刻画中等距离的相对位置；当 $i$ 增大到 $16, 24, \ldots, 47$ 时，$\theta_i$ 降至 $10^{-2}$ 乃至 $10^{-5.875}$ 弧度/位置，单步转角极小，余弦曲线在数百至数万个 token 的跨度内保持平滑单调变化，使模型能够分辨长距离的相对次序。

<div align="center">
  <img src="./images/102-rope-freq.svg" alt="RoPE 对数频率直线衰减与不同维度对随位置变化的余弦波形" width="92%">
  <p>图 2-4　RoPE 频率与位置波形</p>
</div>

### 3.1 频率表

由于角度 $m\theta_i$ 仅取决于位置下标 $m$、配对序号 $i$ 以及超参数，与输入文本的具体内容无关，模型可以预先算出位置 $m = 0, 1, \ldots, L-1$（$L$ 为预设的最大序列长度，默认取 $32768$）的余弦表与正弦表。将 $48$ 个角度的余弦和正弦沿尾维复制拼接一次后，两张表的形状均为 $[L, 96]$。其中第 $m = 0$ 行对应零角度，余弦全为 $1$、正弦全为 $0$。设头维度记为 $\mathrm{dim}$，基础频率记为 $\mathrm{base}$，则一般形式写作 $\theta_i = \mathrm{base}^{-2i/\mathrm{dim}}$。

在预训练阶段，模型直接使用上述 $\theta_i$ 生成频率表。若在推理阶段需要处理超出原始训练长度 $\mathrm{orig}$（默认 $2048$）的超长文本，直接代入更大的位置编号 $m$ 会使低频分量进入训练时未曾见过的角度区间。为此，YaRN 长度外推方法在 $L > \mathrm{orig}$ 时按维度序号对 $\theta_i$ 作分段缩放：高频分量（小 $i$）在原始长度内已经转过多圈，无需缩放（乘数为 $1$）；低频分量（大 $i$）则需将频率乘上 $1/\mathrm{factor}$（$\mathrm{factor}$ 默认为 $16$）以拉长周期。高低频的分界位置由波长比参数 $\beta_{\mathrm{fast}} = 32$ 与 $\beta_{\mathrm{slow}} = 1$ 通过反函数

$$
\mathrm{inv}(\beta)
= \mathrm{dim}\cdot
\frac{\log\big(\mathrm{orig}/(\beta\cdot 2\pi)\big)}{2\log(\mathrm{base})}
$$

确定：将 $\mathrm{inv}(\beta_{\mathrm{fast}})$ 向下取整、$\mathrm{inv}(\beta_{\mathrm{slow}})$ 向上取整，并限制在 $[0, \mathrm{dim}/2 - 1]$ 范围内，得到分界下标 $\mathrm{low}$ 与 $\mathrm{high}$。序号 $i \le \mathrm{low}$ 时乘数为 $1$，$i \ge \mathrm{high}$ 时乘数为 $1/\mathrm{factor}$，介于两者之间时按线性斜坡平滑过渡；最后再将整张余弦表和正弦表乘上一个注意力温度系数（默认 $1.0$）。实现如下。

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

参数 `dim` 为单头维度 $96$，`end` 为最大位置数 $L = 32768$（写作 `32 * 1024`），`rope_base` 为 $10^6$。`torch.arange(0, dim, 2)[: dim // 2].float() / dim` 生成偶数序列 $0, 2, \ldots, 94$ 并除以 $96$，即公式中的 $2i/\mathrm{dim}$；计算 `1.0 / (rope_base ** ...)` 后得到长度为 $48$ 的一维频率张量 `freqs`。随后，`torch.outer(torch.arange(end, ...), freqs)` 计算位置向量 $[0, 1, \ldots, \mathrm{end}-1]$ 与频率向量 `freqs` 的外积，一步生成形状为 $[\mathrm{end}, 48]$ 的二维角度矩阵 `angles`，其第 $m$ 行第 $i$ 列恰好是 $m\theta_i$。最后对 `angles` 分别求余弦和正弦，并用 `torch.cat(..., dim=-1)` 沿最后一维自身拼接两次，返回形状均为 $[\mathrm{end}, 96]$ 的 `cos` 与 `sin` 张量。

外推参数通过字典 `rope_scaling` 传入。前 7 讲预训练中该参数为 `None`，`if rope_scaling is not None:` 分支不执行，`attn_factor` 保持 $1.0$。当传入字典且 `end / orig_max > 1.0` 时，匿名函数 `inv_dim` 算出分界下标 `low` 与 `high`（此处字典读取的键名为 `"max_position_embeddings"`，与 `MiniMindConfig` 中保存的 `"original_max_position_embeddings"` 缺省值均为 `2048`）。接着 `(torch.arange(dim // 2, ...) - low) / max(high - low, 0.001)` 将维度序号线性映射到 $[0, 1]$ 区间（分母取 `max(..., 0.001)` 防止 `high == low` 时除以 $0$），再由 `torch.clamp(..., 0, 1)` 截断到 $[0, 1]$ 得到斜坡张量 `ramp`。式 `1 - ramp + ramp / factor` 在 `ramp = 0` 时等于 $1$，在 `ramp = 1` 时等于 $1/\mathrm{factor}$，与 `freqs` 逐元素相乘即完成频率修正。

### 3.2 旋转查询与键

在前向计算时，注意力层只取当前序列长度对应的前 $T$ 行余弦表与正弦表，形状均为 $[T, 96]$；而分头后的查询张量与键张量形状分别为 $[B, T, 8, 96]$ 与 $[B, T, 4, 96]$。由于同一批内的不同样本、同一位置上的不同注意力头共用相同的旋转角度，只需在余弦表与正弦表的序列维和特征维之间插入一个长度为 $1$ 的维度，将其形状变为 $[T, 1, 96]$，即可与 $[B, T, H, 96]$ 从尾维开始按广播规则对齐相乘。实现如下。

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

内部函数 `rotate_half(x)` 先算出最后一维的中点 `half = 48`，再通过切片将后半段取负号 `-x[..., half:]` 与前半段 `x[..., :half]` 沿尾维拼接，生成重排向量 $[-\mathbf{v}, \mathbf{u}]$。`unsqueeze_dim` 缺省为 $1$，`cos.unsqueeze(unsqueeze_dim)` 在下标 $1$ 处插入长度为 $1$ 的维度，使 `[T, 96]` 变为 `[T, 1, 96]`，与 `[B, T, H, 96]` 从最后一维对齐广播。由于频率表在构造时为 `float32` 类型，相乘相加后通过 `.to(q.dtype)` 与 `.to(k.dtype)` 将结果还原为查询和键原本的数据类型。

## 4. 分组查询注意力

完成头内归一化与位置旋转后，查询张量的形状为 $[B, T, 8, 96]$，而键张量与值张量的形状均为 $[B, T, 4, 96]$。为了在全部 $8$ 个查询头上并行执行第 1 节定义的点积注意力，需要将 $4$ 组键值头扩展为与查询头数量一致的 $8$ 个头。

分组查询注意力（Grouped-Query Attention，简称 GQA）将 $8$ 个查询头按相邻顺序均分为 $4$ 组：第 $g$ 组（$g = 0, 1, 2, 3$）包含第 $2g$ 个与第 $2g+1$ 个查询头，这两个查询头共用第 $g$ 组键头 $K_g$ 与值头 $V_g$。每个键值头需要重复的倍数记为 $n_{\mathrm{rep}}$，其值为查询头数除以键值头数：

$$
n_{\mathrm{rep}} = \frac{8}{4} = 2.
$$

对齐时，沿头维度将每个键值头连续重复 $n_{\mathrm{rep}} = 2$ 次，使键头的排列顺序由原来的 $(K_0, K_1, K_2, K_3)$ 变为 $(K_0, K_0, K_1, K_1, K_2, K_2, K_3, K_3)$，值头的顺序同样变为 $(V_0, V_0, V_1, V_1, V_2, V_2, V_3, V_3)$，张量形状随之从 $[B, T, 4, 96]$ 变为 $[B, T, 8, 96]$。如图 2-5 所示，这一重排过程通过“在头维内侧插入长度为 $1$ 的新轴 → 沿新轴广播重复 $2$ 次 → 将组维与重复维合并”三步完成；当查询头数与键值头数相等（$n_{\mathrm{rep}} = 1$）时，张量保持原状不变。

<div align="center">
  <img src="./images/102-gqa.svg" alt="分组查询注意力中 8 个 Query 头与 4 组 KV 的映射关系及键值头连续重复过程" width="92%">
  <p>图 2-5　分组查询注意力</p>
</div>

实现如下。

```python
def repeat_kv(x, n_rep):
    """[B, T, H_kv, D] → [B, T, H_kv * n_rep, D]。头的顺序是每头连续重复 n_rep 次。"""
    if n_rep == 1:
        return x
    bsz, seq_len, n_kv, head_dim = x.shape
    return x[:, :, :, None, :].expand(bsz, seq_len, n_kv, n_rep, head_dim).reshape(bsz, seq_len, n_kv * n_rep, head_dim)
```

当 `n_rep == 1` 时，查询头数与键值头数相等，函数直接返回原张量 `x`。当 `n_rep > 1` 时，`x[:, :, :, None, :]` 利用 `None` 索引在头维度 `n_kv`（第 $2$ 维）与特征维度 `head_dim`（第 $3$ 维）之间插入一个长度为 $1$ 的新轴，使形状变为 `[bsz, seq_len, 4, 1, 96]`。接着 `.expand(bsz, seq_len, n_kv, n_rep, head_dim)` 将该新轴扩展为长度 `n_rep = 2`，形状变为 `[bsz, seq_len, 4, 2, 96]`；`expand` 只修改张量视图的步长（stride）元数据，不在显存中复制底层存储。最后 `.reshape(bsz, seq_len, n_kv * n_rep, head_dim)` 将长度为 $4$ 的组维与紧邻其内侧长度为 $2$ 的重复维合并为长度 $8$ 的头维。由于合并相邻两维时内侧下标先递增，同一头的两份数据在合并后必然相邻，头序即为 `K0, K0, K1, K1, K2, K2, K3, K3`。

## 5. 注意力模块

具备了均方根归一化、旋转位置编码与键值头分组重复三个基础组件后，即可按计算顺序装配完整的因果自注意力模块。如图 2-6 所示，给定形状为 $[B, T, 768]$ 的输入隐藏状态以及当前序列步的旋转角度表（形状为 $[T, 96]$），模块的主干数据流依次经过以下七个步骤：

1. 将输入 $[B, T, 768]$ 分别通过无偏置参数矩阵 $W_Q$（$768 \to 768$）、$W_K$（$768 \to 384$）与 $W_V$（$768 \to 384$）映射为查询、键、值的合并向量。
2. 将查询切分为 $8$ 个头（形状 $[B, T, 8, 96]$），将键和值各自切分为 $4$ 个头（形状 $[B, T, 4, 96]$）。
3. 对查询和键各自的每个 $96$ 维头独立执行均方根归一化（$\epsilon = 10^{-6}$），值向量保持原值。
4. 使用当前步的余弦和正弦表对归一化后的查询和键施加旋转位置编码，值向量仍保持原值。
5. 将键和值的每个头连续重复 $2$ 次扩展为 $8$ 个头，随后将查询、键、值的头维度（长度 $8$）均移到序列维度之前，使三者的最后两维统一成为 `[序列长度, 96]`。
6. 在每个头的最后两维上计算缩放内积得分、叠加掩码、按行求 softmax 权重并右乘值矩阵，得到形状为 $[B, 8, T, 96]$ 的各头输出。
7. 将头维度移回序列维之后，把 $8$ 个 $96$ 维向量拼接回 $[B, T, 768]$，最后乘以 $768 \times 768$ 的无偏置输出矩阵 $W_O$ 得到子层输出。

<div align="center">
  <img src="./images/102-attention.svg" alt="注意力模块从输入线性映射到多头合并输出的完整数据流与张量形状变化" width="94%">
  <p>图 2-6　因果自注意力的数据流</p>
</div>

除上述七步主干外，完整的注意力模块还包含历史键值缓存、填充位置掩码与 Dropout、以及双计算路径切换三项机制。

在逐 token 自回归生成过程中，每生成一个新 token，前面历史位置的键向量和值向量都已经计算完毕。为了避免每一步重算历史位置，模块支持传入历史键值缓存，并在完成位置旋转之后、键值头重复扩展之前，将历史键值沿序列维度拼接在当前步的键、值之前（拼接后的键值序列总长记为 $T_k$）。若需要保存缓存供下一步生成使用，保存节点同样设在键值头重复扩展之前，即只保存 $4$ 个头的键值 $[B, T_k, 4, 96]$：这不仅节省一半缓存显存，而且防止下一步将已扩展为 $8$ 头的缓存传回后再次重复成 $16$ 头。当带有历史缓存时，历史位置对当前所有查询均可见，因此 $T \times T$ 的上三角 $-\infty$ 因果掩码只加在得分矩阵最后新增的 $T$ 列上。预训练阶段一次处理整段序列，不使用键值缓存（此时 $T_k = T$）。

当同一个批次内的文本长度不一、短句末尾补有填充 token 时，模块接收一个形状为 $[B, T_k]$ 的二值掩码矩阵，其中 $1$ 代表有效 token，$0$ 代表填充位置。在 softmax 之前，将填充位置（掩码值为 $0$）对应的得分列加上一个极大的负数 $-10^9$，使其经指数运算后的注意力权重趋近于 $0$，从而屏蔽填充位的信息干扰；有效位置（掩码值为 $1$）所加项为 $0$，得分保持不变。此外，在注意力权重矩阵与输出矩阵 $W_O$ 之后各设有一层 Dropout：训练阶段以概率 $p$ 随机将元素置零并将剩余元素乘以 $1/(1-p)$；评估阶段或预训练配置 $p = 0$ 时保持原值不变。

缩放点积注意力有两种求法。当运行环境支持底层融合算子、序列长度 $T > 1$、无历史键值缓存、且无需要屏蔽的填充位置时，直接调用底层融合算子完成因果注意力计算，省去在显存中显式构造 $[B, 8, T, T]$ 得分矩阵的开销；其余情形（如单步生成 $T = 1$、带有历史缓存或带有填充掩码）则按公式分步计算得分、叠加掩码、求 softmax 并右乘值矩阵。两条路径数学公式完全相同，仅因浮点数累加顺序不同存在微小的舍入差异。实现如下。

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
```

构造函数 `__init__` 中，`self.n_local_heads` 读取查询头数 $8$；若 `config.num_key_value_heads` 为 `None` 则键值头数默认与查询头数相同，否则读取配置值 $4$，整数商 `self.n_rep` 为 $8 // 4 = 2$。`q_proj`、`k_proj`、`v_proj`、`o_proj` 分别对应第 1 节的合并矩阵 $W_Q, W_K, W_V, W_O$，均使用 `nn.Linear(..., bias=False)` 关闭偏置项，其中 `q_proj` 与 `o_proj` 的输出/输入宽度为 $8 \times 96 = 768$，而 `k_proj` 与 `v_proj` 的输出宽度为 $4 \times 96 = 384$。`self.q_norm` 与 `self.k_norm` 实例化第 2 节的 `RMSNorm`，宽度设为单头维度 `self.head_dim = 96`，稳定项传入 `config.rms_norm_eps = 1e-6`。`self.flash` 通过 `hasattr(F, "scaled_dot_product_attention")` 检查当前 PyTorch 版本是否提供融合注意力函数，并与配置开关 `config.flash_attn` 取逻辑与。

`forward` 前半段中，线性投影后通过 `.view(bsz, seq_len, 头数, self.head_dim)` 在不拷贝数据的情况下将最后一维拆分为“头数 $\times 96$”，随后依次对 `q` 和 `k` 调用 `self.q_norm`、`self.k_norm` 与第 3 节的 `apply_rotary_pos_emb`（其中 `position_embeddings` 解包为 `(cos, sin)` 元组）。若传入了历史缓存元组 `past_key_value`，代码通过 `torch.cat((past_key_value[0], k), dim=1)` 沿序列维（第 $1$ 维）将历史键、值拼接在前面；紧接着的一行 `past_kv = (k, v) if use_cache else None` 赶在调用 `repeat_kv` 之前将 $4$ 头的键值缓存保存下来。在进入注意力计算前，`q`、`k`（经 `repeat_kv` 扩展为 $8$ 头后）、`v`（同样经 `repeat_kv` 后）均调用 `.transpose(1, 2)` 交换第 $1$ 维（序列维）与第 $2$ 维（头维），形状统一变为 `[B, 8, 序列长, 96]`，使后续的矩阵乘法 `@` 作用于最后两维。

`forward` 后半段中，布尔变量 `use_flash` 要求同时满足四个条件：`self.flash` 为真、`seq_len > 1`、`past_key_value is None`，且 `attention_mask` 为空或所有元素全为 $1$（`torch.all(attention_mask == 1)`）。满足时直接调用 `F.scaled_dot_product_attention`，其中 `dropout_p` 仅在训练模式（`self.training` 为真）下传入 `self.dropout`，评估模式下传入 `0.0`。当任一条件不满足时，进入 `else` 分支手写计算：`k.transpose(-2, -1)` 将键的最后两维从 `[T_k, 96]` 转置为 `[96, T_k]`，与 `q`（`[T, 96]`）作矩阵乘法 `@` 并转为 `float32` 除以 `math.sqrt(self.head_dim)`，得到形状为 `[B, 8, T, T_k]` 的得分张量 `scores`。接着，`torch.full((seq_len, seq_len), float("-inf"), ...).triu(1)` 先创建元素全为 $-\infty$ 的 $T \times T$ 方阵，再调用 `.triu(1)` 保留主对角线上方第 $1$ 条对角线起的严格上三角部分，而将主对角线及其下方全部置为 $0$，通过切片 `scores[:, :, :, -seq_len:] += ...` 加在 `scores` 的最后 `seq_len` 列上。若传入了形状为 `[B, T_k]` 的 `attention_mask`，两次调用 `.unsqueeze(1).unsqueeze(2)` 将其形状扩充为 `[B, 1, 1, T_k]`，从而能够与 `[B, 8, T, T_k]` 广播相加，式 `(1.0 - mask) * -1e9` 将值为 $0$ 的填充位变为 $-10^9$、值为 $1$ 的有效位变为 $0$。随后 `F.softmax(scores, dim=-1).type_as(q)` 沿最后一维求权重并转回 `q` 的精度，经 `self.attn_dropout` 后右乘 `v`。

最后，注意力输出形状为 `[B, 8, T, 96]`，先调用 `.transpose(1, 2)` 变回 `[B, T, 8, 96]`（使同一位置上的 $8$ 个头在内存中相邻），再调用 `.reshape(bsz, seq_len, -1)` 将最后两维合并为 `768`（`-1` 由总元素数自动推断为 $8 \times 96 = 768$），经 `self.o_proj` 与 `self.resid_dropout` 后，与 `past_kv` 组成二元元组返回。

## 6. 前馈网络

因果自注意力子层负责将上下文不同位置的信息汇聚到当前位置，但其核心加权求和与输出映射均为线性组合。紧随其后的前馈网络（Feed-Forward Network，简称 FFN）是 Transformer Block 的第二个子层：它不在不同位置之间传递信息，而是对序列中每个位置的 $768$ 维向量独立执行相同的非线性特征变换。

本模型的前馈网络采用 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）结构。记 Sigmoid 函数为 $\sigma(z) = 1 / (1 + e^{-z})$，其取值严格介于 $0$ 与 $1$ 之间；SiLU（Sigmoid Linear Unit，又称 Swish）激活函数定义为输入 $z$ 与其 Sigmoid 值的乘积：

$$
\mathrm{SiLU}(z) = z\,\sigma(z) = \frac{z}{1 + e^{-z}}.
$$

当 $z$ 为较大的正数时，$\sigma(z) \approx 1$，$\mathrm{SiLU}(z) \approx z$，近似于恒等线性通过；当 $z$ 为绝对值较大的负数时，$\sigma(z) \approx 0$，$\mathrm{SiLU}(z) \approx 0$，响应被抑制；在 $z = 0$ 附近函数平滑过渡且处处可导（在 $z \approx -1.28$ 处达到极小值约 $-0.28$）。

基于 SiLU 激活，SwiGLU 使用三个不含偏置项的线性参数矩阵：门控映射矩阵 $W_{\mathrm{gate}} \in \mathbb{R}^{d_{\mathrm{ff}} \times d}$、候选特征映射矩阵 $W_{\mathrm{up}} \in \mathbb{R}^{d_{\mathrm{ff}} \times d}$ 与压缩映射矩阵 $W_{\mathrm{down}} \in \mathbb{R}^{d \times d_{\mathrm{ff}}}$（默认规格下 $d = 768$，中间层宽度 $d_{\mathrm{ff}} = 2432$）。对于单个位置的输入向量 $x \in \mathbb{R}^{d}$，计算公式为：

$$
\mathrm{SwiGLU}(x)
= W_{\mathrm{down}}\big(\mathrm{SiLU}(W_{\mathrm{gate}} x) \odot W_{\mathrm{up}} x\big).
$$

如图 2-7 所示，输入 $x$ 首先分两路并行扩展至 $2432$ 维：左路经门控矩阵 $W_{\mathrm{gate}}$ 映射后送入 SiLU 激活函数，生成各维度的非线性门控信号；右路经候选特征矩阵 $W_{\mathrm{up}}$ 映射后保持纯线性输出。随后，门控信号与候选特征按位置逐元素相乘（$\odot$，注意不是矩阵乘法），由门控支动态调节每个中间维度的特征通过量，最后经压缩矩阵 $W_{\mathrm{down}}$ 从 $2432$ 维映射回隐藏层维度 $768$。相比传统两层前馈网络，SwiGLU 包含三个参数矩阵，这也是第 1 讲将中间层宽度设定为约 $\pi d \approx 2432$（而非传统两层网络的 $4d = 3072$）以平衡总参数量的原因。

<div align="center">
  <img src="./images/102-swiglu.svg" alt="SwiGLU 前馈网络的双支路门控结构与 SiLU 激活函数曲线" width="92%">
  <p>图 2-7　SwiGLU 与门控曲线</p>
</div>

实现如下。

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

构造函数中，`intermediate_size = intermediate_size or config.intermediate_size` 利用逻辑或提供默认值回退：当调用方未传入 `intermediate_size`（即默认为 `None`）时，自动取配置中的 `config.intermediate_size`（即 $2432$）；保留该可选参数是为了后续扩展混合专家（MoE）结构时允许传入不同的专家中间层宽度。`self.gate_proj`、`self.up_proj`、`self.down_proj` 分别对应公式中的 $W_{\mathrm{gate}}$、$W_{\mathrm{up}}$、$W_{\mathrm{down}}$，三者均为 `bias=False` 的无偏置线性层。`ACT2FN` 是 `transformers.activations` 提供的激活函数字典，根据配置字符串 `config.hidden_act`（默认值为 `"silu"`）查表取出 `SiLU` 激活函数并赋给 `self.act_fn`。在 `forward` 中，输入 `x`（形状 `[B, T, 768]`）先并行通过 `self.gate_proj(x)` 和 `self.up_proj(x)` 变为两个形状同为 `[B, T, 2432]` 的张量；前者经 `self.act_fn` 激活后，使用 `*` 运算符与后者作逐元素相乘，最后传入 `self.down_proj` 映射回 `[B, T, 768]`。

## 7. 运行测试

在仓库根目录运行第 2 讲的配套测试脚本：

```bash
python -m pytest test/test_102_attention.py -q
```

测试脚本核对均方根归一化的公式与单位均方根性质、旋转位置编码的频率与相对位移内积性质、`repeat_kv` 的头顺序、SwiGLU 的形状与公式，以及注意力模块在显式分步路径与融合算子路径下修改未来位置 token 均不改变前面位置输出的因果性。

## 思考题

1. 取 $\epsilon = 0$、$w = \mathbf{1}$，输入向量为 $(2, 0, 0, 0)$。均方根归一化的输出向量是什么？该输出向量的均方根是多少？
    <details>
    <summary>参考</summary>
    分量平方的均值为 $(4 + 0 + 0 + 0) / 4 = 1$，缩放分母为 $\sqrt{1 + 0} = 1$，因此输出向量仍为 $(2, 0, 0, 0)$，其均方根也是 $1$。
    </details>

2. 当查询为 $8$ 头、键和值为 $4$ 头时，重复倍数 $n_{\mathrm{rep}}$ 是多少？经键值头连续重复后，键张量的形状从 `[B, T, 4, 96]` 变成什么？其中哪两个头与原来的第 $0$ 头完全相同？
    <details>
    <summary>参考</summary>
    $n_{\mathrm{rep}} = 8 / 4 = 2$。张量形状变为 `[B, T, 8, 96]`。由于每个原头沿内侧维度连续重复 $2$ 次，合并后的第 $0$ 头与第 $1$ 头均等于原来的第 $0$ 头。
    </details>

3. 在第 1.2 节 $T = 4$ 的因果掩码矩阵 $M$ 下，位置 $2$ 的查询能够使用哪些位置的键和值？为什么位置 $3$ 不会影响位置 $2$ 的输出？
    <details>
    <summary>参考</summary>
    位置 $2$ 能够使用位置 $0$、$1$、$2$ 的键和值。位置 $3$ 对应的掩码项 $M_{23} = -\infty$，加到得分上后经 $\exp(-\infty) = 0$，归一化权重严格为 $0$。
    </details>

4. 在第 1.3 节的数值算例中，位置 $0$ 的注意力输出是多少？位置 $1$ 对键 $0$ 与键 $1$ 的权重精确表达式是什么？若去掉因果掩码使位置 $1$ 也能看见键 $2$，位置 $1$ 的权重会集中到哪一个键上？
    <details>
    <summary>参考</summary>
    位置 $0$ 只有自身一个可见位置，权重为 $1$，输出等于 $v_0 = 10$。位置 $1$ 对键 $0$ 与键 $1$ 的权重分别为 $1/(1+e)$ 与 $e/(1+e)$。若位置 $1$ 也能看见键 $2$（得分为 $5$），该得分与次大得分 $1$ 的指数比为 $e^4 \approx 54.6$，权重将高度集中到键 $2$（约占 $0.976$）。
    </details>

5. 设 $R_m$ 为位置 $m$ 的 RoPE 旋转变换，内积 $\langle R_4 q, R_9 k \rangle$ 等于 $\langle R_0 q, R_s k \rangle$ 中的哪个位置下标 $s$？
    <details>
    <summary>参考</summary>
    RoPE 旋转后的内积仅取决于相对位移 $n - m = 9 - 4 = 5$，且位置 $0$ 的旋转 $R_0$ 为恒等变换，故 $s = 5$。
    </details>

6. 在 SwiGLU 前馈网络中，`SiLU` 激活函数作用在哪一支线性映射的输出上？两支逐元素相乘后的结果在默认规格下是什么形状？
    <details>
    <summary>参考</summary>
    `SiLU` 仅作用在门控支 $W_{\mathrm{gate}}$（代码中为 `gate_proj`）的输出上，候选特征支 $W_{\mathrm{up}}$（代码中为 `up_proj`）保持线性输出。在默认规格下，两支逐元素相乘后的张量形状为 `[B, T, 2432]`。
    </details>

7. 设处于评估模式（或 `dropout = 0`），若只修改输入序列中位置 $5$ 及其后的 token，位置 $0$ 到位置 $4$ 的注意力子层输出是否会改变？位置 $5$ 的输出是否会改变？
    <details>
    <summary>参考</summary>
    由于因果掩码屏蔽了所有 $j > t$ 的未来位置，位置 $t$ 的输出仅依赖位置 $0$ 至 $t$ 的输入，因此位置 $0$ 到 $4$ 的输出完全不变。而位置 $5$ 的查询、键、值均随位置 $5$ 的输入改变，且对角线处权重为正，故位置 $5$ 的输出会改变。
    </details>
