# AI Learning — 从零实现与训练大语言模型

以 [MiniMind](https://github.com/jingyaogong/minimind) 为蓝本，从数学原理、底层算子推导到工程脚本实现，循序渐进复现完整的大语言模型训练与评测全流程。每一讲均配套详尽的推导讲义、数据流矢量配图、完整源码与自动化单元测试。

## 目录结构

```text
.
├── model/                      # 模型配置、核心算子与因果语言模型结构
│   ├── __init__.py
│   ├── model_minimind.py
│   ├── tokenizer.json          # 6400 词表分词器
│   └── tokenizer_config.json
├── dataset/                    # 各阶段数据集加载与预处理
│   ├── __init__.py
│   └── lm_dataset.py
├── trainer/                    # 训练工具与各阶段训练入口脚本
│   ├── trainer_utils.py
│   └── train_pretrain.py
├── eval/                       # 评测指标、采样解码原语与各阶段评测脚本
│   ├── __init__.py
│   ├── eval_utils.py
│   ├── eval_pretrain.py
│   └── eval_moe.py
├── colab/                      # Google Colab 云端 GPU 预训练标准实验本
│   ├── pretrain_mini.ipynb
│   └── pretrain_moe.ipynb
├── notes/                      # 分讲课程讲义与 SVG 技术插图
└── test/                       # 逐讲对应的 Pytest 自动化单元测试
```

## 环境配置

在仓库根目录下安装依赖（默认安装 CUDA GPU 版 `torch`）：

```bash
uv sync
```

或使用 `pip`：

```bash
pip install -r requirements.txt
```

## 课程目录

### 第一部分：预训练基座模型（共 7 讲）

| 讲次 | 讲义 | 核心代码落点 | 配套测试 |
| :---: | --- | --- | --- |
| 第 1 讲 | [认识 MiniMind：模型结构与项目搭建](./notes/101-认识MiniMind-模型结构与项目搭建.md) | `model/model_minimind.py` (`MiniMindConfig`) | `test/test_101_config.py` |
| 第 2 讲 | [注意力、RoPE 与前馈网络](./notes/102-注意力、RoPE与前馈网络.md) | `model/model_minimind.py` (`RMSNorm` / `Attention` / `FeedForward`) | `test/test_102_attention.py` |
| 第 3 讲 | [模型组装与参数核对](./notes/103-模型组装与参数核对.md) | `model/model_minimind.py` (`MiniMindBlock` / `MiniMindModel` / `MiniMindForCausalLM`) | `test/test_103_model.py` |
| 第 4 讲 | [预训练数据处理](./notes/104-预训练数据处理.md) | `dataset/lm_dataset.py` (`PretrainDataset`) | `test/test_104_dataset.py` |
| 第 5 讲 | [损失函数与参数更新](./notes/105-损失函数与参数更新.md) | `trainer/trainer_utils.py`、`trainer/train_pretrain.py` (`train_epoch`) | `test/test_105_training.py` |
| 第 6 讲 | [训练脚本与断点续训](./notes/106-训练脚本与断点续训.md) | `trainer/trainer_utils.py` (`lm_checkpoint` / `SkipBatchSampler`)、`trainer/train_pretrain.py` | `test/test_106_checkpoint.py` |
| 第 7 讲 | [预训练实战与效果评测](./notes/107-预训练实战与效果评测.md) | `eval/eval_utils.py`、`eval/eval_pretrain.py`、`colab/pretrain_mini.ipynb` | `test/test_107_eval.py` |

### 第二部分：混合专家模型 MoE（共 3 讲）

| 讲次 | 讲义 | 核心代码落点 | 配套测试 |
| :---: | --- | --- | --- |
| 第 8 讲 | [稀疏混合专家与门控路由](./notes/201-稀疏混合专家与门控路由.md) | `model/model_minimind.py` (`MOEFeedForward`) | `test/test_201_moe_layer.py` |
| 第 9 讲 | [MoE 模型组装、参数账本与训练链路](./notes/202-MoE模型组装、参数账本与训练链路.md) | `model/model_minimind.py` (`MiniMindBlock` / `MiniMindModel`)、`trainer/` | `test/test_202_moe_model.py` |
| 第 10 讲 | [MoE 预训练实战与同算力对比评测](./notes/203-MoE预训练实战与同算力对比评测.md) | `eval/eval_moe.py`、`colab/pretrain_moe.ipynb` | `test/test_203_moe_eval.py` |

### 第三部分：监督微调与对话对齐（进行中）

| 讲次 | 讲义 | 核心代码落点 | 配套测试 |
| :---: | --- | --- | --- |
| 第 11 讲 | [对话模板、损失掩码与 SFT 数据集](./notes/301-对话模板、损失掩码与SFT数据集.md) | `dataset/lm_dataset.py` (`SFTDataset`) | `test/test_301_sft_dataset.py` |
| 第 12 讲 | [全量监督微调链路与超参设计](./notes/302-全量监督微调链路与超参设计.md) | `trainer/train_full_sft.py`、`trainer/trainer_utils.py` | `test/test_302_sft_trainer.py` |
| 第 13 讲 | [SFT 云端实战、多轮对话引擎与评测](./notes/303-SFT云端实战、多轮对话引擎与评测.md) | `eval/eval_utils.py`、`eval/eval_sft.py`、`colab/sft_mini.ipynb` | `test/test_303_sft_eval.py` |

## 快速验证与运行

在仓库根目录下运行全套单元测试（纯 CPU 轻量模型即可在约 1 分钟内跑通全部检查）：

```bash
python -m pytest test/ -q
```

启动 64M 模型全量预训练与效果对比评测（需提前将预训练语料置于 `./dataset/pretrain_t2t_mini.jsonl`）：

```bash
# 启动 2 轮预训练（支持 --from_resume 1 断点续训）
python trainer/train_pretrain.py --data_path ./dataset/pretrain_t2t_mini.jsonl --tokenizer_path ./model --save_dir ./out --checkpoint_dir ./checkpoints --save_weight pretrain --epochs 2 --batch_size 32 --accumulation_steps 8 --learning_rate 5e-4 --max_seq_len 340

# 评测预训练完成后的 64M 基座模型困惑度与文本续写
python eval/eval_pretrain.py --weight_path ./out/pretrain_768.pth --tokenizer_path ./model --data_path ./dataset/pretrain_smoke_128.jsonl
```
