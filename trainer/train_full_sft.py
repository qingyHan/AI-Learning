import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import datasets  # noqa: F401  # 避免 Windows 下 pyarrow 与 torch 的动态库加载冲突
import argparse
import time
import warnings
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from dataset.lm_dataset import SFTDataset
from model.model_minimind import MiniMindConfig
from trainer.trainer_utils import (
    Logger,
    SkipBatchSampler,
    get_lr,
    init_distributed_mode,
    init_model,
    is_main_process,
    lm_checkpoint,
    setup_seed,
)

warnings.filterwarnings("ignore")


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)  # 按全局步数计算学习率
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        with autocast_ctx:  # 混合精度前向传播，交叉熵仅在非 -100 的助手回复位计算
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps  # 按梯度累积步数缩放损失

        scaler.scale(loss).backward()  # 缩放损失并反向传播，梯度累加在各参数 .grad 中

        if step % args.accumulation_steps == 0 or step == iters:  # 满累积步数或到达轮末时更新参数
            scaler.unscale_(optimizer)  # 还原梯度真实尺度
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 按全局 L2 范数裁剪梯度
            scaler.step(optimizer)  # 执行 AdamW 参数更新
            scaler.update()  # 动态更新梯度缩放因子
            optimizer.zero_grad(set_to_none=True)  # 清空梯度缓冲

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps  # 乘回累积步数还原真实日志损失
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]["lr"]
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}) "
                f"loss: {current_loss:.4f} "
                f"logits_loss: {current_logits_loss:.4f} "
                f"aux_loss: {current_aux_loss:.4f} "
                f"lr: {current_lr:.8f} "
                f"epoch_time: {eta_min:.1f}min"
            )
            if wandb:
                wandb.log(
                    {
                        "loss": current_loss,
                        "logits_loss": current_logits_loss,
                        "aux_loss": current_aux_loss,
                        "learning_rate": current_lr,
                        "epoch_time": eta_min,
                    }
                )

        if (step % args.save_interval == 0 or step == iters) and is_main_process():  # 定期或在轮末保存模型与续训状态
            model.eval()
            moe_suffix = "_moe" if lm_config.use_moe else ""
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
            ckp_tmp = ckp + ".tmp"
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, "_orig_mod", raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp_tmp)  # 先写临时文件再原子替换至 save_dir
            os.replace(ckp_tmp, ckp)
            lm_checkpoint(
                lm_config,
                weight=args.save_weight,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                step=step,
                wandb=wandb,
                save_dir=args.checkpoint_dir,
            )
            model.train()
            del state_dict

        del input_ids, labels, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Full SFT")
    parser.add_argument("--save_dir", type=str, default="./out", help="模型权重保存目录")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="续训检查点保存目录")
    parser.add_argument("--save_weight", default="full_sft", type=str, help="保存权重的前缀名")
    parser.add_argument("--tokenizer_path", type=str, default="./model", help="分词器目录路径")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16, help="微批量大小")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="初始学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性预热占总步数比例，0 表示关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == "nt" else 8, help="数据加载进程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔步数")
    parser.add_argument("--save_interval", type=int, default=1000, help="检查点保存间隔步数")
    parser.add_argument("--hidden_size", default=768, type=int, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=8, type=int, help="Transformer Block 层数")
    parser.add_argument("--max_seq_len", default=768, type=int, help="训练序列最大截断长度")
    parser.add_argument("--use_moe", default=0, type=int, choices=[0, 1], help="是否使用 MoE 架构（0=否，1=是）")
    parser.add_argument("--seed", default=42, type=int, help="随机种子")
    parser.add_argument("--data_path", type=str, default="./dataset/sft_t2t_mini.jsonl", help="监督微调数据路径")
    parser.add_argument("--from_weight", default="pretrain", type=str, help="热启动基座权重前缀，none 表示随机初始化")
    parser.add_argument("--from_resume", default=0, type=int, choices=[0, 1], help="是否自动检测并续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否启用实验追踪")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Full-SFT", help="实验追踪项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用 torch.compile 加速（0=否，1=是）")
    args = parser.parse_args()

    # 1. 初始化分布式环境与进程随机种子
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))

    # 2. 创建保存目录、构建模型配置并读取续训检查点
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
    )
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir=args.checkpoint_dir) if args.from_resume == 1 else None

    # 3. 设置混合精度上下文
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast("cuda", dtype=dtype)

    # 4. 配置实验追踪日志
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb

        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None
        wandb_run_name = f"MiniMind-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # 5. 热启动加载预训练基座，构建 SFT 数据集、采样器与优化器
    model, tokenizer = init_model(
        lm_config,
        args.from_weight,
        tokenizer_path=args.tokenizer_path,
        save_dir=args.save_dir,
        device=args.device,
    )
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.amp.GradScaler("cuda" if device_type == "cuda" else "cpu", enabled=(args.dtype == "float16"))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # 6. 从检查点恢复模型、优化器、缩放器与训练进度
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        if "scaler" in ckp_data and ckp_data["scaler"] is not None:
            scaler.load_state_dict(ckp_data["scaler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    # 7. 图编译与多卡 DDP 包装
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger("torch.compile enabled")
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # 8. 按轮次循环训练，首轮续训时通过 SkipBatchSampler 跳过已训批次
    for epoch in range(start_epoch, args.epochs):
        if train_sampler:
            train_sampler.set_epoch(epoch)
        setup_seed(args.seed + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=(device_type == "cuda"))
        if skip > 0:
            Logger(f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始")
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)

    # 9. 清理分布式进程组
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
