import math
import os
import random
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler
from transformers import AutoTokenizer

from model.model_minimind import MiniMindForCausalLM


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0  # 单卡或分布式主进程返回 True


def Logger(content):
    if is_main_process():
        print(content)


def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and current_step < warmup_steps:
        return lr * (current_step / warmup_steps)  # 线性预热：从 0 平滑爬升至初始学习率 lr
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = (current_step - warmup_steps) / decay_steps
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))  # 余弦退火：从 1.0·lr 平滑衰减至 0.1·lr


def get_model_params(model, config):
    total = sum(p.numel() for p in model.parameters()) / 1e6  # 模型总参数量（百万）
    n_routed = getattr(config, "n_routed_experts", getattr(config, "num_experts", 0))
    n_active = getattr(config, "num_experts_per_tok", 0)
    n_shared = getattr(config, "num_shared_experts", 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if "mlp.experts.0." in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if "mlp.experts.1." in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total:
        Logger(f"Model Params: {total:.2f}M-A{active:.2f}M")
    else:
        Logger(f"Model Params: {total:.2f}M")


def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 未设置 RANK 环境变量时为单卡或 CPU 模式
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True  # 启用确定性卷积与底层算子
    torch.backends.cudnn.benchmark = False


def lm_checkpoint(lm_config, weight="full_sft", model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir="./checkpoints", **kwargs):
    os.makedirs(save_dir, exist_ok=True)
    moe_path = "_moe" if lm_config.use_moe else ""
    ckp_path = f"{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}.pth"
    resume_path = f"{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth"
    if model is not None:  # 传入了 model 时执行保存操作
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model  # 剥离 DDP 包装
        raw_model = getattr(raw_model, "_orig_mod", raw_model)  # 剥离 torch.compile 包装
        state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        ckp_tmp = ckp_path + ".tmp"
        torch.save({k: v.half() for k, v in state_dict.items()}, ckp_tmp)  # 推理权重转为 float16 先写临时文件
        os.replace(ckp_tmp, ckp_path)  # 原子替换正式权重文件

        wandb_id = None
        if wandb:
            if hasattr(wandb, "get_run"):
                run = wandb.get_run()
                wandb_id = getattr(run, "id", None) if run else None
            else:
                wandb_id = getattr(wandb, "id", None)

        resume_data = {
            "model": state_dict,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "wandb_id": wandb_id,
        }
        for key, value in kwargs.items():  # 保存额外传入的组件状态（如 scaler）
            if value is not None:
                if hasattr(value, "state_dict"):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, "_orig_mod", raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + ".tmp"
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)  # 原子替换续训状态文件
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # 未传入 model 时执行读取操作
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location="cpu", weights_only=False)
            saved_ws = ckp_data.get("world_size", 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:  # 若 GPU 卡数变化，按比例换算已完成的 step
                ckp_data["step"] = ckp_data["step"] * saved_ws // current_ws
                Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
            return ckp_data
        return None


def init_model(lm_config, from_weight="pretrain", tokenizer_path="./model", save_dir="./out", device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = MiniMindForCausalLM(lm_config)
    if from_weight != "none":  # 为 "none" 时保留随机初始化权重从头训练
        moe_suffix = "_moe" if lm_config.use_moe else ""
        weight_path = f"{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
        weights = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(weights, strict=False)
    get_model_params(model, lm_config)
    Logger(f"Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M")
    return model.to(device), tokenizer


class SkipBatchSampler(Sampler):
    """批次跳过采样器：在断点续训时跳过本轮前 skip_batches 个已训批次。"""

    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:  # 前 skip_batches 个完整批次直接丢弃跳过
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:  # 产出末尾不足 batch_size 的余数批次
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size  # 向上取整计算总批次数
        return max(0, total_batches - self.skip_batches)
