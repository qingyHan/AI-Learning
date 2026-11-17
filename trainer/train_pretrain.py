import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import torch
from trainer.trainer_utils import Logger, get_lr


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)  # 按全局步数计算当前步学习率
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        with autocast_ctx:  # 混合精度前向传播
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps  # 按梯度累积步数缩小损失，使累加后的梯度等于大批量平均梯度

        scaler.scale(loss).backward()  # 缩放损失并反向传播，梯度累加在各参数的 .grad 中

        if step % args.accumulation_steps == 0 or step == iters:  # 满累积步数或到达本轮最后一步时更新参数
            scaler.unscale_(optimizer)  # 将梯度除以缩放因子，还原真实尺度
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 按全局 L2 范数裁剪梯度
            scaler.step(optimizer)  # 若梯度无 Inf/NaN，执行 AdamW 参数更新
            scaler.update()  # 动态调整下一步的梯度缩放因子
            optimizer.zero_grad(set_to_none=True)  # 清空梯度并将 .grad 置为 None

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps  # 乘回累积步数，还原用于日志显示的真实损失值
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
        del input_ids, labels, res, loss
