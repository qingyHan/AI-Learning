# 附录 C　Colab、本地环境与常见排错

> **本附录目标**：帮你把「本地写代码 + 跑单元测试」与「Colab 云端 GPU 全量训练」两条工作流一次配顺，汇总 Windows / Linux 常见报错、不同显存显卡的批大小配比、多卡分布式（DDP）核心名词，以及 Colab 断线续训避坑清单。
>
> **硬件分工原则**：本地电脑（哪怕只有普通 CPU）专门用于读代码、跑全部单元测试与轻量推理验收；全量预训练与 SFT 统一放到 Colab 云端 GPU（T4 / L4 / A100）执行，**不要在无独立显卡的本机跑全量训练**。

---

## C.1 本地环境检查与 `pytest` 验收

首次克隆仓库后，建议按下面 3 步完成环境验收：

1. **安装依赖**：使用独立的 Python 虚拟环境（推荐 Python 3.10+），在仓库根目录执行 `pip install -r requirements.txt`（或 `uv pip install -r requirements.txt`）。
2. **确认分词器文件完整**：检查 `model/tokenizer.json` 与 `model/tokenizer_config.json` 是否存在且体积正常（`tokenizer.json` 约数百 KB，若只有几 KB 往往是下载到了错误网页）。
3. **运行基础体检与全量测试**：

```bash
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
python -m pytest test/ -q
```

只要 `test/` 下全部绿点通过，就说明本地模型代码、数据集管线、训练脚本逻辑与分词器配置全部就绪。

---

## C.2 Windows / Linux 常见依赖与下载排错

<div class="table-wrap">

| 常见报错 / 现象 | 根本原因 | 解决方法 |
| :-: | :-: | :-: |
| `ModuleNotFoundError: No module named 'model'` | 未在仓库根目录运行，或直接调用 `pytest` 导致根目录未加入 `sys.path` | 先 `cd` 到仓库根目录，改用 `python -m pytest ...` |
| Windows 下 `curl -L -o ...` 参数报错 | 旧版 PowerShell 把 `curl` 映射成了 `Invoke-WebRequest` 别名 | 改写为 `curl.exe -L -o ...` 或用浏览器手动下载到 `model/` |
| `Tokenizer` 加载时报 JSON 解析失败 | 原始文件下载中断，保存下来的其实是 HTML 404 报错页 | 删除残缺文件重新下载，确认文件头是 `{` 而不是 `<!DOCTYPE html>` |
| `torch.load` 报 `WeightsUnpicklingError` | PyTorch 2.6+ 默认 `weights_only=True`，而续训字典含优化器等非张量状态 | 纯权重推理用 `weights_only=True`；加载 `*_resume.pth` 必须显式传 `weights_only=False` |
| Windows 下导入 `torch` 后再导 `datasets` 崩溃 | `pyarrow` 与 `torch` 的底层 C++ 动态库加载顺序冲突 | 按 `eval/eval_sft.py` 的做法，在文件顶部先 `import datasets` 再 `import torch` |
| 读取 JSONL 报 `UnicodeDecodeError` | Windows 默认打开文件编码为 GBK，遇到 UTF-8 中文报错 | 所有 `open(...)` 显式指定 `encoding="utf-8"` |

</div>

---

## C.3 GPU 显存不足（OOM）与显存配比调参

训练时显存主要被 4 块内容瓜分：**模型参数**、**梯度**、**AdamW 优化器一二阶动量**（这三块合称「静态显存」，在 PyTorch 原生 AMP 下合计 **16 字节/参数**），以及随 `batch_size × max_seq_len` 线性增长的**前向激活值**。

遇到 `CUDA out of memory`（爆显存）时，**不要轻易改变总有效批大小** `B_eff = batch_size × accumulation_steps`（否则会改变梯度噪声尺度与收敛节奏），而是按等比代换压低激活值显存：

- 把 `--batch_size` 减半，同时把 `--accumulation_steps` 翻倍；
- 单步前向显存占用近似减半，但每更新一次参数看过的样本总量保持完全一致。

下表汇总 MiniMind 常见显卡的推荐起步配比（以预训练 `B_eff = 256`、`max_seq_len = 512` 与 SFT `B_eff = 64`、`max_seq_len = 768` 为例）：

| 显卡（显存） | 推荐精度 | 预训练 Dense / MoE (`B_eff=256`) | SFT Dense / MoE (`B_eff=64`) |
| :-: | :-: | :-: | :-: |
| 消费级 8 GB | `bfloat16` / `float16` | Dense `32×8`；MoE `8×32` | Dense `8×8`；MoE `4×16` |
| T4（16 GiB） | `float16` | Dense `32×8`；MoE `16×16` | `16×4`（`num_workers=2`） |
| L4（24 GiB） | `bfloat16` | Dense `32×8`；MoE `32×8` | `16×4`（`num_workers=4`） |
| A100（40 GiB） | `bfloat16` | `64×4` 或 `32×8` | `32×2`（`num_workers=4`） |

> **MoE 特别提醒**：第 8–10 讲的 198.42M MoE 模型比 64M Dense 模型多出约 `2.15 GB` 静态显存（`3.17 GB` vs `1.02 GB`）。在 8 GB 显卡上运行 MoE 预训练时，务必按上表把 `--batch_size` 降至 `8`、设 `--accumulation_steps 32`。

---

## C.4 分布式训练（DDP）基础概念速查

第 6 讲和第 12 讲的训练脚本同时支持单卡与多卡**分布式数据并行（DDP, DistributedDataParallel）**。它的核心思路很直观：每张卡各放一份完整模型，把一个大批次的数据切分给不同卡并行算梯度，反向传播结束时把各卡梯度汇总求平均，保证所有卡的参数步调完全一致。

即使你目前只用单卡，认识下面 5 个名词也能顺畅读通训练脚本：

<div class="table-wrap">

| 术语 / 环境变量 | 一句话白话 |
| :-: | :-: |
| `torchrun` | PyTorch 官方启动器，如 `torchrun --nproc_per_node=2 trainer/train_pretrain.py`，自动拉起多张卡对应的独立进程 |
| `RANK` / `WORLD_SIZE` | 当前进程的全局编号（从 0 开始）与总 GPU 数；脚本里只有 `RANK == 0` 的主进程负责打印日志和存盘，避免重复写文件 |
| `LOCAL_RANK` | 当前进程在本机对应第几张 GPU，用来执行 `torch.cuda.set_device(local_rank)` 绑定显卡 |
| `DistributedSampler` | 多卡数据切分器，确保不同卡读到互不重叠的样本；每轮开始前必须调用 `sampler.set_epoch(epoch)` 保证每轮洗牌不同 |
| `nccl` / `All-Reduce` | NVIDIA 多卡高速通信后端；每步反向传播后各卡通过 `All-Reduce` 把梯度汇总求平均，同步更新权重 |

</div>

---

## C.5 Colab 云端断线续训避坑清单

Colab 免费或 Pro 运行时随时可能因超时或配额被回收，按下面 5 条操作可确保训练既快又稳、断线不丢进度：

1. **大语料拷到 `/content/` 读，检查点直写 Google Drive**：Google Drive 挂载盘属于网络虚拟文件系统，直接从 Drive 随机读 `1.62 GiB（1.74 GB）` 的 SFT JSONL 语料极慢且容易触发限流。正确做法是**开跑前先把语料拷到 Colab 虚拟机本地高速盘 `/content/` 读取**，而把 `--save_dir` 指向持久化目录 `/content/drive/MyDrive/...`，保证断线后权重与续训文件依然健在。
2. **断线重连后只重跑环境与续训格**：重连后重新挂载 Google Drive、安装依赖，然后在训练命令加上 `--from_resume 1`。脚本会自动加载上次存盘的 `*_resume.pth`，完整恢复模型权重、优化器动量、学习率步数与数据跳过进度。
3. **续训中途禁止修改 `--batch_size` 或 `--max_seq_len`**：因为 `SkipBatchSampler` 按「已完成的批次序号」跳过已训样本，中途改 `batch_size` 会导致跳过位置整体错位。
4. **核对评测权重路径**：云端下载权重到本地 `./out/` 后，第 13 讲评测命令的 `--base_weight_path` 应直接指向 `./out/pretrain_768.pth`（不含多余的 `pretrain/` 子目录）。
5. **警惕浏览器休眠**：长时间训练时保持 Colab 标签页处于活跃状态，定期查看日志是否持续输出；若页面卡死，先去 Google Drive 确认最新 `*_resume.pth` 的修改时间，再安全重启运行时续训。
