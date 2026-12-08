# 附录 B　必要的线性代数与概率直觉

> **本附录目标**：面向忘记或未系统学过线性代数与概率论的读者，把 MiniMind 系列笔记里真正用到的 6 个数学概念讲清。不堆抽象定理证明，每一节都按「直觉 → 小数字手算 → 公式 → 5 行 PyTorch 验证」的节奏帮你把符号恐惧彻底拆掉。
>
> **使用方式**：在主线遇到点积、Softmax、交叉熵、$\sqrt{d_h}$ 缩放、二维旋转或困惑度时，按锚点跳过来花 2 分钟看懂即可。

---

## B.1 向量、点积与矩阵乘法

在神经网络里，**向量**就是一排有序的数字（例如 `[1.0, 2.0, 0.0]`），你可以把它想成空间里的一根箭头。

- **点积（内积）**：把两个长度相同的向量对应位置相乘再相加：

$$
a^{\mathsf T} b = \sum_{i=1}^{d} a_i b_i.
$$

  点积自带一个极有用的几何性质：**两根箭头方向越接近，点积正值越大；方向垂直（正交），点积恰好为 0；方向相反，点积为负**。举个 3 维小例子：
  - $a = [1, 2, 0]$，$b = [2, 1, 0]$（方向接近）：$a^{\mathsf T} b = 1 \times 2 + 2 \times 1 + 0 \times 0 = 4 > 0$；
  - $a = [1, 2, 0]$，$c = [-2, 1, 0]$（相互垂直）：$a^{\mathsf T} c = 1 \times (-2) + 2 \times 1 + 0 \times 0 = 0$。
  这就是第 2 讲注意力机制拿查询向量 $q$ 与键向量 $k$ 做点积的原因——点积天然衡量「两个词有多匹配」。

- **矩阵乘法**：把矩阵 $W$（形状 `[out, in]`）乘以向量 $x$（长度 `in`），本质就是拿 $W$ 的每一行去和 $x$ 算一次点积，把 `in` 维向量投影成 `out` 维向量。

| 运算 | 输入形状 | 输出形状 | 一句话直觉 |
| :-: | :-: | :-: | :-: |
| 向量点积 $q^{\mathsf T} k$ | `[d]` 与 `[d]` | 标量 | 衡量两根箭头的匹配程度 |
| 线性投影 $Wx$ | `[out, in]` 与 `[in]` | `[out]` | 把向量映射到新的特征空间 |
| 矩阵乘矩阵 $QK^{\mathsf T}$ | `[T, d]` 与 `[d, T]` | `[T, T]` | 一次性算出所有词两两之间的匹配分 |

```python
import torch

a = torch.tensor([1.0, 2.0, 0.0])
b = torch.tensor([2.0, 1.0, 0.0])
c = torch.tensor([-2.0, 1.0, 0.0])
print(torch.dot(a, b).item(), torch.dot(a, c).item())  # 4.0 0.0
```

---

## B.2 Softmax 与 Log-Sum-Exp 数值稳定

模型输出层和注意力打分算出来的都是任意实数（称为 **logits** 或原始得分，可正可负）。但我们需要的是「所有项都大于 0、总和恰好等于 1」的概率分布，**Softmax** 就是完成这个转换的函数：

$$
\mathrm{softmax}(z)_j = \frac{e^{z_j}}{\sum_{i} e^{z_i}}.
$$

用 3 个数字手算一遍：`z = [2.0, 1.0, 0.0]`。先取指数得到 `[7.389, 2.718, 1.000]`，总和为 `11.107`，逐项相除就得到概率 `[0.665, 0.245, 0.090]`。

读懂 Softmax 要记住两个在工程里极其重要的性质：

1. **指数放大效应与温度缩放**：因为用了 $e^z$，如果两项得分相差 10，指数之比高达 $e^{10} \approx 22026$，大项会几乎独占 100% 权重。第 7 讲的**温度缩放**把 $z$ 先除以温度 $T$：当 $T < 1$ 时差距被拉大，分布更尖锐（更保守）；当 $T > 1$ 时差距被压扁，分布更平缓（更有创造力）。
2. **减去最大值防溢出（Log-Sum-Exp 技巧）**：在 `float32` 中，$e^{89}$ 就会溢出变成 `inf`，导致 `inf / inf = NaN`。但给每个得分同时减去常数 $m = \max(z)$，分子分母同除 $e^m$，数学结果完全不变，却能保证最大指数永远不超过 $e^0 = 1$：

$$
\frac{e^{z_j}}{\sum_i e^{z_i}} = \frac{e^{z_j - m}}{\sum_i e^{z_i - m}}.
$$

```python
import torch

z = torch.tensor([2.0, 1.0, 0.0])
print(torch.softmax(z, dim=-1).round(decimals=3))  # tensor([0.6650, 0.2450, 0.0900])

# 演示直接算 exp 溢出 vs 减去最大值的安全写法
big = torch.tensor([100.0, 99.0, 98.0])
naive = torch.exp(big) / torch.exp(big).sum()  # 溢出 -> nan
safe = torch.exp(big - big.max()) / torch.exp(big - big.max()).sum()
print(naive)  # tensor([nan, nan, nan])
print(safe.round(decimals=3))  # tensor([0.6650, 0.2450, 0.0900])
```

> **常见误区**：Softmax 输出 `0.95` 只说明这个词的原始得分比其他候选词高，**并不等同于模型在现实世界里有 95% 的把握说对了**（模型胡说八道时也可能给出 `0.95` 的概率）。

---

## B.3 条件概率链式法则与交叉熵

大模型怎么给一整句话打分？假设一句话切分后有 3 个词：「太阳」「从」「东边」。整句话同时出现的联合概率，可以拆成「一步一步在前文已知条件下猜中当前词」的概率连乘起来：

$$
P(\text{太阳}, \text{从}, \text{东边}) = P(\text{太阳}) \cdot P(\text{从} \mid \text{太阳}) \cdot P(\text{东边} \mid \text{太阳}, \text{从}).
$$

推广到任意长度 $T$ 的序列 $x_1, x_2, \dots, x_T$，这就是**条件概率链式法则**：

$$
P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1}).
$$

- 大写 $\prod$ 读作「连乘」，和求和符号 $\sum$ 类似，只是把加号换成乘号；
- 竖线 $\mid$ 读作「在……已知的条件下」。

直接把几百个小于 1 的概率连乘起来，数值会迅速下溢成 `0`（例如 $0.1^{512}$ 早已超出 `float32` 精度）。解决办法是**两边取自然对数 $\ln$ 并加负号**：乘法变成了加法，「最大化联合概率」等价于「最小化平均负对数概率」，这就是**交叉熵损失（Cross-Entropy Loss）**。

如果当前步标准答案是词 $y$，模型给词 $y$ 分配的概率是 $p_y$，那么这一步的损失就是 $-\ln p_y$：

| 模型给正确答案的概率 $p_y$ | 交叉熵损失 $-\ln p_y$ | 直觉解读 |
| :-: | :-: | :-: |
| $1.0$（百分百猜对） | $0.00$ | 零惩罚 |
| $0.5$（五五开） | $0.69$ | 轻度惩罚 |
| $0.01$（几乎猜错） | $4.61$ | 重度惩罚 |
| $1/6400$（6400 词表盲猜） | $\ln 6400 \approx 8.76$ | 未训练 MiniMind 的初始损失基准 |

```python
import math
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 1.0, 0.0]])  # 3 词表，索引 0 的 Softmax 概率约 0.6652
target = torch.tensor([0])  # 标准答案是词 0
ce = F.cross_entropy(logits, target).item()
manual = -math.log(torch.softmax(logits, dim=-1)[0, 0].item())
print(round(ce, 4), round(manual, 4))  # 0.4076 0.4076
```

---

## B.4 方差、标准差与缩放直觉

**方差（Variance）**衡量一组数字偏离平均值的离散程度，**标准差（Std）**是方差的平方根（和原数据单位一致）。

第 2 讲中，注意力点积为什么必须除以 $\sqrt{d_h}$？用随机求和的规律就能秒懂：

- 假设 $q$ 和 $k$ 的每个分量都是均值为 0、方差为 1 的独立随机数，那么每一项乘积 $q_i k_i$ 的方差也是 1。
- 独立随机数相加，**方差直接相加**。把 $d_h$ 项加起来，点积 $q^{\mathsf T} k = \sum_{i=1}^{d_h} q_i k_i$ 的方差就膨胀成了 $d_h$，标准差（典型波动幅度）扩大成了 $\sqrt{d_h}$ 倍。
- 在 MiniMind 中，$d_h = 96$，波动幅度会扩大 $\sqrt{96} \approx 9.8$ 倍。结合 B.2 节的指数放大效应，点积动辄落到 $\pm 20$，送进 Softmax 后权重会直接塌缩成非 0 即 1、梯度几乎消失。除以 $\sqrt{d_h}$ 刚好把方差拉回 $1$ 附近。

```python
import math
import torch

torch.manual_seed(42)
d_h = 96
q = torch.randn(10000, d_h)
k = torch.randn(10000, d_h)
dot = (q * k).sum(dim=-1)
print(round(dot.std().item(), 2), round((dot / math.sqrt(d_h)).std().item(), 2))  # ~9.8 ~1.0
```

---

## B.5 二维旋转矩阵与保长性质（RoPE 铺垫）

把二维平面上的点 $(u, v)$ 逆时针旋转角度 $\varphi$，新坐标 $(u', v')$ 满足：

$$
u' = u\cos\varphi - v\sin\varphi, \qquad v' = u\sin\varphi + v\cos\varphi.
$$

拿最简单的点验证：把指向东方的 $(1, 0)$ 逆时针转 $90^\circ$（$\cos 90^\circ = 0, \sin 90^\circ = 1$），代入公式立刻得到 $(0, 1)$（指向北方）。

二维旋转有两个黄金性质，正好支撑了第 2 讲的旋转位置编码（RoPE）：

1. **保长（等距）**：$u'^2 + v'^2 = u^2 + v^2$，旋转只改方向，不改变向量长度，不会破坏数值尺度；
2. **点积只看角度差**：把位置 $m$ 的向量转 $m\theta$、位置 $n$ 的向量转 $n\theta$ 后，两者的点积只取决于相对角度差 $(n - m)\theta$，从而让模型天然感知相对距离 $n - m$。

```python
import math
import torch

def rot2d(v, deg):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return torch.tensor([v[0] * c - v[1] * s, v[0] * s + v[1] * c])

q = torch.tensor([1.0, 2.0])
k = torch.tensor([3.0, -1.0])
# (30° vs 75°) 与 (0° vs 45°) 的角度差都是 45°，点积完全相等
dot1 = torch.dot(rot2d(q, 30), rot2d(k, 75)).item()
dot2 = torch.dot(rot2d(q, 0), rot2d(k, 45)).item()
print(round(dot1, 4), round(dot2, 4))  # 两个结果精确相等
```

---

## B.6 香农熵与困惑度（PPL）

这两个指标都用来衡量概率分布的「不确定程度」，但用途不同：

- **香农熵（Shannon Entropy）**：定义为一个概率分布 $p$ 的期望惊讶度：

$$
H(p) = -\sum_{i=1}^{E} p_i \ln p_i.
$$

  对 $E$ 个选项，若所有概率全压在一个选项上（确定无疑），熵为 $0$；若 $E$ 个选项完全平分（最均匀），熵达到最大值 $\ln E$。
  - 小例子：2 个专家若平分流量 `[0.5, 0.5]`，熵 $H = \ln 2 \approx 0.693$，归一化熵 $H / \ln 2 = 1.0$；若严重偏科 `[0.9, 0.1]`，熵降为 $0.325$，归一化熵只有 $0.469$。第 10 讲正是用归一化路由熵 $H / \ln E \in [0, 1]$ 监控 MoE 专家有没有偷懒坍缩。

- **困惑度（Perplexity，简称 PPL）**：定义为平均交叉熵损失的自然指数 $\mathrm{PPL} = e^{\bar{\mathcal{L}}}$。
  - 你可以直接把它读作：**「模型每猜下一个词时，平均在多少个等概率候选词里犹豫」**。
  - 小例子：若模型给两个真实词的概率分别是 $0.5$ 和 $0.25$，平均损失 $\bar{\mathcal{L}} = (-\ln 0.5 - \ln 0.25)/2 \approx 1.04$，$\mathrm{PPL} = e^{1.04} \approx 2.83$。第 7 讲中，64M MiniMind 预训练后在验证集上把 PPL 从初始的约 `6400`（全词表盲猜）压到了 `6.36`，意味着候选范围缩小了上千倍。

```python
import math
import torch

def norm_entropy(probs):
    p = torch.tensor(probs)
    h = -(p * torch.log(p)).sum().item()
    return h / math.log(len(probs))

print(round(norm_entropy([0.5, 0.5]), 3), round(norm_entropy([0.9, 0.1]), 3))  # 1.0 0.469
avg_loss = (-math.log(0.5) - math.log(0.25)) / 2
print(round(math.exp(avg_loss), 2))  # 2.83
```

> **注意对数底数**：信息论教材里常用 $\log_2$（单位为 bit），但 PyTorch 的 `F.cross_entropy` 与本仓全部公式统一使用自然对数 $\ln$（单位为 nat）。只要损失和 PPL 同时用 $\ln$ 与 $e^{\bar{\mathcal{L}}}$，对应关系完全自洽。

---

## B.7 自测小练习

1. 如果一组 logits `[1.0, 1.0, 1.0]` 全部加上 `1000.0` 变成 `[1001.0, 1001.0, 1001.0]`，经过 Softmax 后的概率分布会变吗？
   <details><summary>参考</summary>不会变，仍然是 <code>[1/3, 1/3, 1/3]</code>。因为 Softmax 具有平移不变性：给所有项同时加减同一个常数，分子分母会约掉相同的指数因子。</details>

2. 如果某一步交叉熵损失从 `8.76` 降到了 `1.85`，对应地，模型给正确答案分配的平均概率大约提升了多少倍？
   <details><summary>参考</summary>初始等效概率约 $e^{-8.76} \approx 1/6400$，训练后约 $e^{-1.85} \approx 1/6.36$，平均概率提升了约 $6400 / 6.36 \approx 1000$ 倍。</details>
