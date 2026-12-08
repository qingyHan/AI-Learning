# 附录 A　PyTorch 张量与自动求导速查

> **本附录目标**：面向只学过基础 Python 的读者，把 MiniMind 系列笔记中反复出现的 7 组 PyTorch 核心操作讲透。每一节都配齐「为什么需要 → 直觉 → 规则表 → 可直接运行的最小代码 → 常见坑」，确保你读主线代码时不再被张量形状、内存报错或梯度截断卡住。
>
> **使用方式**：不需要从头背诵。阅读各讲笔记遇到不熟悉的张量操作时，直接点正文里的锚点跳到对应小节，花 2 分钟看懂再返回主线。

---

## A.1 张量与形状（Tensor & Shape）

在纯 Python 里，我们用嵌套列表存数字；但在大模型里，动辄要同时对几百万个浮点数做矩阵乘法，Python 循环会慢几千倍。PyTorch 提供的核心容器叫**张量（Tensor）**——你可以把它理解成「能放进 GPU 一次性并行计算的多维数字表格」。

读懂大模型代码，最重要的一个习惯是：**每读一行代码，都在脑子里标出张量的形状（`shape`）**。在 MiniMind 中，你会反复见到下面 4 种形状：

| 维度数 | 常见形状 | MiniMind 中的含义 |
| :-: | :-: | :-: |
| 1 维（向量） | `[768]` | 单个 token 的特征向量，或 RMSNorm 的缩放权重 |
| 2 维（矩阵） | `[B, T]` | 一批文本的 token id（`B` 条句子，每条长 `T`） |
| 3 维 | `[B, T, 768]` | 每个 token 查表变成 768 维向量后的隐藏状态 |
| 4 维 | `[B, 8, T, 96]` | 把 768 维拆成 8 个注意力头，每头 96 维 |

除了形状，每个张量还有两个同样关键的属性：**数据类型（`dtype`）**与**所在设备（`device`）**：

| 属性 / 类型 | 常见取值 | MiniMind 中的典型用途 |
| :-: | :-: | :-: |
| `torch.float32` | 32 位浮点数（4 字节） | 模型主权重、梯度、AdamW 优化器状态 |
| `torch.bfloat16` / `torch.float16` | 16 位浮点数（2 字节） | 混合精度（AMP）前向计算与半精度推理权重 |
| `torch.long`（`int64`） | 64 位整数（8 字节） | token id、`nn.Embedding` 查表下标、交叉熵标签 |
| `device` | `cpu` 或 `cuda:0` | 参与同一运算的两个张量必须在**同一设备**上 |

```python
import torch

x = torch.zeros(2, 4, 768)  # 形状 [B=2, T=4, d=768]
print(x.shape)  # torch.Size([2, 4, 768])
print(x.dtype, x.device)  # torch.float32 cpu

ids = torch.tensor([[1, 5640, 3660, 2]], dtype=torch.long)  # 查表下标必须用 int64
print(ids.shape, ids.dtype)  # torch.Size([1, 4]) torch.int64
```

> **常见错误**：
> 1. 把 token id 存成默认 `float32` 或 `int32` 送进 `nn.Embedding`，PyTorch 会直接报类型错误。凡是做查表下标和分类标签的整数张量，统一写 `dtype=torch.long`。
> 2. 报错 `Expected all tensors to be on the same device` 时，说明模型在 `cuda:0` 上而输入张量还在 `cpu` 上，把输入加上 `.to(device)` 即可。

---

## A.2 维度变换与内存连续性（`view` / `transpose` / `contiguous`）

在第 2 讲的注意力模块里，输入隐藏状态的形状是 `[B, T, 768]`。为了做 8 头并行注意力，我们需要先把它拆成 `[B, T, 8, 96]`，再把「序列长度 `T`」和「头数 `8`」两个轴换位置变成 `[B, 8, T, 96]`。这类不改变元素总数、只改变观察角度的操作叫**维度变换**。

| 方法 | 作用 | 是否复制底层数据 |
| :-: | :-: | :-: |
| `x.view(新形状)` | 重排形状，`-1` 表示让 PyTorch 自动推算该维大小 | 否（要求内存连续） |
| `x.reshape(新形状)` | 重排形状，内存不连续时自动复制一份 | 视情况 |
| `x.transpose(d1, d2)` | 交换第 `d1` 与 `d2` 两个轴 | 否（只改步长元数据） |
| `x.unsqueeze(dim)` | 在 `dim` 处插入一个长度为 1 的新轴 | 否 |
| `x.squeeze(dim)` | 去掉长度为 1 的指定轴 | 否 |
| `x.contiguous()` | 把打乱顺序的视图重新按行排整齐 | 不连续时会复制 |

为什么刚调用完 `transpose`，直接调 `view` 就会报错？用一个小矩阵就能一眼看懂：

- 假设 `a` 是形状 `[2, 3]` 的矩阵 `[[0, 1, 2], [3, 4, 5]]`，它在物理内存里就是紧挨着的一排数字：`[0, 1, 2, 3, 4, 5]`。
- 调用 `b = a.transpose(0, 1)` 变成 `[3, 2]` 的 `[[0, 3], [1, 4], [2, 5]]` 时，PyTorch **并没有真的搬动内存**，只是改了读取步长（`stride`），好比按行摆好的书架，改口说「现在按列去读」。
- 此时按行读 `b` 需要跳着读内存（`0 → 3 → 1 → 4 → 2 → 5`），不再连续，所以 `b.is_contiguous()` 为 `False`，直接调用 `b.view(-1)` 会抛 `RuntimeError`。
- 先调用 `b.contiguous()`，PyTorch 才会按新顺序把数字重新排整齐，之后再调 `.view(...)` 就万无一失。

```python
import torch

# 1. 直观感受 transpose 后的内存不连续
a = torch.arange(6).view(2, 3)
b = a.transpose(0, 1)
print(a.is_contiguous(), b.is_contiguous())  # True False
print(b.contiguous().view(-1))  # tensor([0, 3, 1, 4, 2, 5])

# 2. MiniMind 注意力分头与拼回的标准写法
x = torch.randn(2, 4, 768)  # [B, T, d]
q = x.view(2, 4, 8, 96).transpose(1, 2)  # [B, H, T, d_h] -> [2, 8, 4, 96]
out = q.transpose(1, 2).contiguous().view(2, 4, 768)  # 拼回 [B, T, d]
print(out.shape)  # torch.Size([2, 4, 768])
```

---

## A.3 广播机制（Broadcasting）

在注意力打分矩阵 `[B, 8, T, T]` 上叠加一张所有样本、所有头共用的因果掩码 `[1, 1, T, T]` 时，我们不需要手动把掩码复制 `B × 8` 份。PyTorch 会自动把长度为 `1` 的轴「虚拟拉长」以对齐另一个张量，且几乎不占额外显存——这套规则叫**广播（Broadcasting）**。

判断两个形状能不能广播，只需记住**从最右边（最后一维）往左逐位对齐**，每一位满足下面两条之一即可：

1. 两边数字相等；
2. 其中一边为 `1`（或短的一边在这一位缺失，视为 `1`）。

| 左侧形状 | 右侧形状 | 能否广播 | 结果形状 | MiniMind 中的典型场景 |
| :-: | :-: | :-: | :-: | :-: |
| `[B, 8, T, T]` | `[1, 1, T, T]` | 能 | `[B, 8, T, T]` | 因果掩码加到注意力得分上 |
| `[B, T, 8, 96]` | `[T, 1, 96]` | 能 | `[B, T, 8, 96]` | RoPE 的 `cos`/`sin` 乘到所有头 |
| `[B, T, 768]` | `[768]` | 能 | `[B, T, 768]` | RMSNorm 乘以可学习缩放权重 |
| `[B, 8, T, 96]` | `[B, 4, T, 96]` | **不能** | 报错 | GQA 4 头不能直接和 8 头运算，需先 `repeat_interleave` |

```python
import torch

# 1. 合法广播：掩码自动扩展到全部样本与全部头
scores = torch.zeros(2, 8, 4, 4)  # [B, H, T, T]
mask = torch.ones(1, 1, 4, 4)  # [1, 1, T, T]
print((scores + mask).shape)  # torch.Size([2, 8, 4, 4])

# 2. GQA 场景：4 个 KV 头无法直接广播到 8 个 Q 头，需用 repeat_interleave 翻倍
k_4head = torch.zeros(2, 4, 4, 96)  # [B, 4, T, d_h]
k_8head = k_4head.repeat_interleave(2, dim=1)  # 沿头维每个头复制 2 次 -> [2, 8, 4, 96]
print(k_8head.shape)  # torch.Size([2, 8, 4, 96])
```

---

## A.4 批量矩阵乘法与 `torch.matmul`

初学者最容易混淆的两个运算符是 **`*`（逐元素相乘）** 和 **`@`（矩阵乘法，等价于 `torch.matmul`）**：

- `A * B`：要求形状相同或可广播，把对应位置的两个数字直接相乘，例如 SwiGLU 的门控阀门 `F.silu(gate) * up`、RoPE 的 `x * cos`。
- `A @ B`：做真正的线性代数矩阵乘法。在二维时 `[M, K] @ [K, N] -> [M, N]`；当张量超过二维（例如注意力里的四维张量）时，PyTorch 遵循一条统一规则：**只拿最后两维做矩阵乘法，前面所有维度当作「并行批处理外框」**（前导维支持广播）。

```python
import torch

q = torch.randn(2, 8, 4, 96)  # [B, H, T, d_h]
k = torch.randn(2, 8, 4, 96)  # [B, H, T, d_h]

# 把 k 的最后两维转置为 [B, H, d_h, T]，再做批量矩阵乘法
scores = q @ k.transpose(-2, -1)  # 最后两维：[4, 96] @ [96, 4] -> [4, 4]
print(scores.shape)  # torch.Size([2, 8, 4, 4])

# 对比逐元素相乘 *：形状保持不变
gate = torch.ones(2, 4, 2432)
up = torch.full((2, 4, 2432), 3.0)
print((gate * up).shape)  # torch.Size([2, 4, 2432])
```

> **常见错误**：对 4 维张量写 `k.T` 会把全部 4 个轴反序（`[96, 4, 8, 2]`）并触发弃用警告。只要想交换最后两维，始终写 `k.transpose(-2, -1)`。

---

## A.5 掩码与索引操作（`triu` / `masked_fill` / 布尔索引）

MiniMind 在因果注意力、数据填充掩码与 MoE 专家聚合中，高频使用下面三类索引与掩码工具：

1. **生成上三角因果掩码（`torch.triu`）**：保留主对角线以上的「未来位置」（`diagonal=1`），其余置 0，加到注意力得分上就能把未来词的概率压成 0。
2. **按条件替换（`masked_fill` 或布尔索引）**：把满足条件的位置统一替换成 $-\infty$（屏蔽注意力）或 `-100`（让交叉熵跳过不计损失）。
3. **按行号累加（`index_add_`）**：在第 8 讲的 MoE 路由中，每个专家只算分配给自己的那几条 token，算完后用 `index_add_` 把结果按原始下标加回输出矩阵对应行（同一 token 选了 2 个专家时，结果会自动相加）。

```python
import torch

# 1. 上三角因果掩码（diagonal=1 表示不含主对角线）
mask = torch.full((4, 4), float("-inf"))
mask = torch.triu(mask, diagonal=1)
print(mask[0])  # tensor([0., -inf, -inf, -inf])

# 2. 布尔索引：把所有 pad_id=0 的标签改成 -100（交叉熵自动忽略）
labels = torch.tensor([1, 5640, 0, 0])
labels[labels == 0] = -100
print(labels)  # tensor([   1, 5640, -100, -100])

# 3. index_add_：把专家输出按 token 下标累加回输出张量（MoE 聚合核心写法）
out = torch.zeros(3, 2)  # 3 个 token，每个 2 维
token_idx = torch.tensor([0, 2, 0])  # token 0 被两个专家同时命中
expert_vals = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.5, 0.5]])
out.index_add_(0, token_idx, expert_vals)
print(out)  # token 0 累加得到 [1.5, 2.5]，token 1 为 [0., 0.]，token 2 为 [3., 4.]
```

---

## A.6 `nn.Module` 与权重字典（`state_dict`）

PyTorch 中所有神经网络层和完整模型都继承自 `nn.Module`。写一个自定义模块只需要关注两件事：

- `__init__`：把需要用到的子层（如 `nn.Linear`、`nn.Embedding`）挂在 `self` 上；
- `forward`：规定输入张量怎么依次穿过这些子层。

模块里存的张量分成两类，千万别混用：

| 注册方式 | 是否参与反向传播更新 | 是否随 `model.to(device)` 迁移 | 是否保存进 `state_dict()` | MiniMind 典型例子 |
| :-: | :-: | :-: | :-: | :-: |
| `nn.Parameter` / 子层权重 | **是** | 是 | 是 | `q_proj.weight`、RMSNorm 缩放向量 |
| `register_buffer(..., persistent=False)` | **否**（固定常量） | 是 | 否（按需重建） | 第 2 讲 RoPE 预计算的 `freqs_cos` / `freqs_sin` |

所有可训练权重和持久缓冲区都统一存放在 `model.state_dict()` 这个普通字典里（键是层名字符串，值是张量）。保存和加载模型本质上就是读写这份字典。

```python
import torch
import torch.nn as nn

class TinyLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        # 注册不参与训练的固定常量表，但会自动跟随 model.to(device)
        self.register_buffer("scale", torch.ones(d), persistent=False)

    def forward(self, x):
        return self.proj(x) * self.scale

layer = TinyLayer(4)
print(list(layer.state_dict().keys()))  # ['proj.weight']（不含 persistent=False 的 scale）
print(layer.proj.weight.shape)  # torch.Size([4, 4]) -> [out_features, in_features]
```

> **注意**：`nn.Linear(in_features, out_features)` 的权重矩阵形状始终是 `[out_features, in_features]`，与数学上的左乘 $y = W x$ 一致。加载纯权重文件时用 `torch.load(..., weights_only=True)` 更安全；加载包含优化器状态的完整续训检查点时，必须传 `weights_only=False`。

---

## A.7 自动求导、`detach()` 与 `torch.no_grad()`

训练模型时，我们不用手写求导公式：只要对最终的标量损失调用 `loss.backward()`，PyTorch 就会沿着前向计算图自动算出每个参数的梯度，存入 `param.grad`。

控制梯度与显存的 4 个高频工具在 MiniMind 中反复出现，务必分清它们的职责：

| 工具 | 作用 | MiniMind 中的典型用途 |
| :-: | :-: | :-: |
| `optimizer.zero_grad(set_to_none=True)` | 清空上一步残留的 `.grad` | PyTorch 默认**累加**梯度，每次参数更新后必须清零 |
| `x.detach()` | 返回数值相同、但**切断反向传播**的新张量 | 第 8 讲 MoE 的直通梯度估计器（STE） |
| `with torch.no_grad():` | 块内所有计算不建计算图，大幅省显存并提速 | 第 7/10 讲困惑度评测与自回归文本生成 |
| `model.eval()` | 切换为推理模式（关闭 Dropout 等训练行为） | 与 `torch.no_grad()` 成对使用，二者互不替代 |

```python
import torch

# 1. 自动求导：计算 d/dw[(3w - 1)^2] 在 w=2 处的梯度
w = torch.tensor([2.0], requires_grad=True)
loss = (w * 3.0 - 1.0) ** 2  # (6 - 1)^2 = 25
loss.backward()
print(w.grad)  # tensor([30.])，因为 6 * (3*2 - 1) = 30

# 2. 用 detach 切断梯度（直通估计器核心技巧：前向恒为 1，反向梯度仍流过 w）
p = torch.sigmoid(w)
ste = p - p.detach() + 1.0  # 前向值精确等于 1.0，反向对 w 求导等价于对 p 求导
print(round(ste.item(), 4))  # 1.0

# 3. 推理阶段关闭计算图，节省显存
with torch.no_grad():
    y = w * 3.0
print(y.requires_grad)  # False
```

> **显存释放小贴士**：评测脚本（如第 10 讲 `eval/eval_moe.py`）在同一张显卡上串行评测 Dense 和 MoE 两个模型时，测完第一个模型后执行 `del model` 再调用 `torch.cuda.empty_cache()`，可以把空闲显存归还给 CUDA 分配器，避免单张消费级显卡爆显存。

---

## A.8 常见错误与小练习

1. **只调 `model.eval()` 却忘了包 `with torch.no_grad():`**：结果是推理时仍然默默建了整张反向计算图，生成几十个 token 就把显存撑爆。记住：**评测和推理永远同时写 `model.eval()` 和 `@torch.no_grad()`**。
2. **忘了 `optimizer.zero_grad()`**：PyTorch 会把上一轮的梯度直接加到这一轮上，导致梯度越来越大、损失剧烈震荡甚至变成 `NaN`（梯度累积期间则是故意延迟清零，攒够 `accumulation_steps` 步再统一更新并清零）。

**自测小练习**：

1. 假设张量 `x` 的形状是 `[4, 16, 768]`，你想把它拆成 8 个头并转成 `[4, 8, 16, 96]`，写出完整的一行链式调用。如果要再拼回 `[4, 16, 768]`，为什么中间必须多写一个 `.contiguous()`？
   <details><summary>参考</summary>拆头：<code>x.view(4, 16, 8, 96).transpose(1, 2)</code>。拼回：<code>q.transpose(1, 2).contiguous().view(4, 16, 768)</code>。因为 <code>transpose</code> 只改步长元数据、不重排物理内存，直接调用 <code>view</code> 会报内存不连续错误，必须先用 <code>contiguous()</code> 排整齐。</details>

2. 形状 `[2, 8, 16, 96]` 和 `[16, 1, 96]` 能否广播？结果形状是什么？如果换成 `[2, 8, 16, 96]` 和 `[2, 4, 16, 96]` 呢？
   <details><summary>参考</summary>前者可以广播：从右往左逐位对齐为 <code>96==96</code>、<code>16 vs 1</code>（可拉长）、<code>8 vs 16</code>？注意！<code>[16, 1, 96]</code> 只有 3 维，右对齐后对应的是 <code>[8, 16, 96]</code>——第 2 维 <code>8</code> 对 <code>16</code> <strong>不能广播</strong>！第 2 讲中 RoPE 的 <code>cos</code>/<code>sin</code> 之所以能广播，是因为输入在转置前形状是 <code>[B, T, H, d_h] = [2, 16, 8, 96]</code>，与 <code>[16, 1, 96]</code> 逐位对齐才合法。后者 <code>8</code> 对 <code>4</code> 同样不能广播，需要先 <code>repeat_interleave(2, dim=1)</code>。</details>
