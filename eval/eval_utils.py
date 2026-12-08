import math
import torch
from torch.nn import functional as F


@torch.no_grad()
def evaluate_perplexity(model, loader, device):
    """在验证集上按有效预测步汇总负对数似然，计算单 token 平均损失与困惑度 PPL。"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for input_ids, labels in loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        logits = model(input_ids).logits  # [B, T, V]
        shift_logits = logits[:, :-1, :].contiguous().float()  # 转为 float32 保证负对数似然累加精度
        shift_labels = labels[:, 1:].contiguous()
        valid_tokens = (shift_labels != -100).sum().item()
        if valid_tokens == 0:
            continue
        step_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )  # 累加本批次内全部非 -100 有效位置的损失总和
        total_loss += step_loss.item()
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("验证集中不存在有效预测 token（数据集为空或标签全为 -100）")

    avg_loss = total_loss / total_tokens  # 全局单 token 平均交叉熵损失
    ppl = math.inf if avg_loss >= 709.0 else math.exp(avg_loss)  # 困惑度 PPL = exp(L_avg)，超双精度上限返回 inf
    return avg_loss, ppl, total_tokens


def sample_top_p(probs, top_p=0.85):
    """核采样（Top-p）：保留降序排列后累积概率首次达到 top_p 的最小候选集并重新归一化采样。"""
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p 必须在 (0, 1] 区间内，当前值为 {top_p}")
    if top_p == 1.0:
        return torch.multinomial(probs, num_samples=1)  # 不截断时直接按完整分布采样
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)  # 按概率从大到小排序
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)  # 计算降序累积概率
    mask = (cumulative_probs - sorted_probs) >= top_p  # 标记累积概率已达标之后的尾部低概率词
    sorted_probs[mask] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)  # 候选核集合重新归一化
    next_sorted_idx = torch.multinomial(sorted_probs, num_samples=1)
    return torch.gather(sorted_indices, -1, next_sorted_idx)  # 映射回原始词表编号


@torch.no_grad()
def generate_text(model, tokenizer, prompt, max_new_tokens=64, temperature=0.85, top_p=0.85, device="cuda"):
    """使用增量键值缓存（KV Cache）执行自回归文本续写，遇到 EOS 标记提前终止。"""
    if temperature < 0.0:
        raise ValueError(f"temperature 必须大于或等于 0.0，当前值为 {temperature}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens 必须大于或等于 0，当前值为 {max_new_tokens}")
    if max_new_tokens == 0:
        return ""

    model.eval()
    tokens = [tokenizer.bos_token_id] + tokenizer(prompt, add_special_tokens=False).input_ids  # 首位拼接开始标记 BOS(1)
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)  # [1, T_prompt]
    past_key_values = None
    generated_ids = []

    for _ in range(max_new_tokens):
        cur_input = input_ids if past_key_values is None else input_ids[:, -1:]  # 首步预填充完整提示词，后续仅输入最新 1 个词
        out = model(cur_input, past_key_values=past_key_values, use_cache=True, logits_to_keep=1)
        past_key_values = out.past_key_values
        next_logits = out.logits[:, -1, :].float()  # 取出序列末尾位置的预测得分 [1, V]
        if temperature == 0.0:  # 温度等于 0 时执行确定性贪心解码（取最大得分词）
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)  # 温度缩放后求归一化概率
            next_id = sample_top_p(probs, top_p=top_p)
        token_id = next_id.item()
        if token_id == tokenizer.eos_token_id:  # 遇到序列结束标记 EOS(2) 停止生成
            break
        generated_ids.append(token_id)
        input_ids = torch.cat([input_ids, next_id], dim=-1)

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def apply_repetition_penalty(logits, seen_ids, penalty=1.0):
    """对已出现过的词元施加重复惩罚：正得分除以 penalty，负得分乘以 penalty。"""
    if penalty < 1.0:
        raise ValueError(f"repetition_penalty 必须大于或等于 1.0，当前值为 {penalty}")
    if penalty == 1.0 or not seen_ids:
        return logits
    penalized = logits.clone()
    unique_ids = list(set(seen_ids))
    scores = penalized[:, unique_ids]
    penalized[:, unique_ids] = torch.where(scores > 0, scores / penalty, scores * penalty)
    return penalized


@torch.no_grad()
def chat_generate(
    model,
    tokenizer,
    messages,
    max_new_tokens=128,
    temperature=0.85,
    top_p=0.85,
    repetition_penalty=1.1,
    open_thinking=False,
    device="cuda",
):
    """基于 ChatML 模板与增量 KV Cache 执行多轮对话生成，返回正文、停机标记状态与生成词元数。"""
    if temperature < 0.0:
        raise ValueError(f"temperature 必须大于或等于 0.0，当前值为 {temperature}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens 必须大于或等于 0，当前值为 {max_new_tokens}")
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty 必须大于或等于 1.0，当前值为 {repetition_penalty}")
    if max_new_tokens == 0:
        return {"text": "", "raw_text": "", "stopped_by_eos": False, "generated_tokens": 0}

    model.eval()
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        open_thinking=open_thinking,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)  # [1, T_prompt]
    past_key_values = None
    generated_ids = []
    stopped_by_eos = False

    for _ in range(max_new_tokens):
        cur_input = input_ids if past_key_values is None else input_ids[:, -1:]  # 首步预填充完整多轮上下文，后续增量步进
        out = model(cur_input, past_key_values=past_key_values, use_cache=True, logits_to_keep=1)
        past_key_values = out.past_key_values
        next_logits = out.logits[:, -1, :].float()  # [1, V]
        next_logits = apply_repetition_penalty(next_logits, generated_ids, penalty=repetition_penalty)
        if temperature == 0.0:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            next_id = sample_top_p(probs, top_p=top_p)
        token_id = next_id.item()
        if token_id == tokenizer.eos_token_id:  # 命中 <|im_end|>(2) 精准停机
            stopped_by_eos = True
            break
        generated_ids.append(token_id)
        input_ids = torch.cat([input_ids, next_id], dim=-1)

    raw_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    clean_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return {
        "text": clean_text,
        "raw_text": raw_text,
        "stopped_by_eos": stopped_by_eos,
        "generated_tokens": len(generated_ids),
    }
