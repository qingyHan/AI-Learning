"""第 4 讲的检查：PretrainDataset、分词器特殊标记、定长截断与补齐、以及 -100 标签屏蔽。

在仓库根目录运行：python -m pytest test/test_104_dataset.py -q
"""
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset.lm_dataset import PretrainDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = ROOT / "model"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))


def write_jsonl(path: Path, texts: list[str]):
    with path.open("w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")


def test_tokenizer_special_tokens_and_roundtrip():
    tokenizer = load_tokenizer()
    assert tokenizer.pad_token_id == 0
    assert tokenizer.bos_token_id == 1
    assert tokenizer.eos_token_id == 2
    assert len(tokenizer) == 6400

    text = "今天天气很好"
    ids = tokenizer(text, add_special_tokens=False).input_ids
    assert ids == [5640, 3660, 1574, 658]
    assert tokenizer.decode(ids, skip_special_tokens=True) == text


def test_short_text_padding_and_labels_mask(tmp_path):
    tokenizer = load_tokenizer()
    data_file = tmp_path / "short.jsonl"
    write_jsonl(data_file, ["今天天气很好"])

    ds = PretrainDataset(str(data_file), tokenizer, max_length=8)
    assert len(ds) == 1

    input_ids, labels = ds[0]
    assert input_ids.dtype == torch.long
    assert labels.dtype == torch.long
    assert input_ids.shape == (8,)
    assert labels.shape == (8,)

    # 笔记第 3 节算例精确核对：[BOS=1, 5640, 3660, 1574, 658, EOS=2, PAD=0, PAD=0]
    expected_in = torch.tensor([1, 5640, 3660, 1574, 658, 2, 0, 0], dtype=torch.long)
    expected_lbl = torch.tensor([1, 5640, 3660, 1574, 658, 2, -100, -100], dtype=torch.long)
    assert torch.equal(input_ids, expected_in)
    assert torch.equal(labels, expected_lbl)

    # 验证 clone() 保证了 input_ids 与 labels 内存独立
    labels[0] = -999
    assert input_ids[0].item() == 1


def test_long_text_truncation_keeps_bos_and_eos(tmp_path):
    tokenizer = load_tokenizer()
    long_text = "今天天气很好，春风拂面，阳光明媚，非常适合出门散步和远足。" * 4
    raw_ids = tokenizer(long_text, add_special_tokens=False).input_ids
    max_len = 12
    assert len(raw_ids) > max_len - 2

    data_file = tmp_path / "long.jsonl"
    write_jsonl(data_file, [long_text])

    ds = PretrainDataset(str(data_file), tokenizer, max_length=max_len)
    input_ids, labels = ds[0]

    assert input_ids.shape == (max_len,)
    assert input_ids[0].item() == tokenizer.bos_token_id
    assert input_ids[-1].item() == tokenizer.eos_token_id
    assert input_ids[1:-1].tolist() == raw_ids[: max_len - 2]

    # 无填充位时，labels 与 input_ids 在所有位置均相等，不含 -100
    assert torch.equal(labels, input_ids)
    assert (labels == -100).sum().item() == 0


def test_empty_and_exact_boundary_texts(tmp_path):
    tokenizer = load_tokenizer()
    # "今天天气很好" 正文恰好 4 个 token，在 max_length=6 时正好填满 (4 + 2 = 6)
    data_file = tmp_path / "boundary.jsonl"
    write_jsonl(data_file, ["", "今天天气很好"])

    ds = PretrainDataset(str(data_file), tokenizer, max_length=6)
    assert len(ds) == 2

    in_empty, lbl_empty = ds[0]
    assert in_empty.tolist() == [1, 2, 0, 0, 0, 0]
    assert lbl_empty.tolist() == [1, 2, -100, -100, -100, -100]

    in_exact, lbl_exact = ds[1]
    assert in_exact.tolist() == [1, 5640, 3660, 1574, 658, 2]
    assert lbl_exact.tolist() == [1, 5640, 3660, 1574, 658, 2]


def test_dataloader_batch_and_causal_lm_loss_alignment(tmp_path):
    torch.manual_seed(7)
    tokenizer = load_tokenizer()
    texts = [
        "今天天气很好",
        "语言模型是 token 序列上的概率分布，通过预测下一个词来学习语言规律。",
        "短句",
    ]
    data_file = tmp_path / "batch.jsonl"
    write_jsonl(data_file, texts)

    max_len = 12
    ds = PretrainDataset(str(data_file), tokenizer, max_length=max_len)
    loader = DataLoader(ds, batch_size=3, shuffle=False)
    input_ids, labels = next(iter(loader))

    assert input_ids.shape == (3, max_len)
    assert labels.shape == (3, max_len)

    config = MiniMindConfig(
        vocab_size=6400,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=192,
        max_position_embeddings=64,
        dropout=0.0,
    )
    model = MiniMindForCausalLM(config).eval()
    out = model(input_ids, labels=labels)

    # 手工收集所有非 -100 的有效预测步，验证与模型算出的平均交叉熵完全一致
    valid_step_losses = []
    for b in range(3):
        for t in range(max_len - 1):
            target = labels[b, t + 1].item()
            if target != -100:
                step_loss = F.cross_entropy(out.logits[b, t].unsqueeze(0), labels[b, t + 1].unsqueeze(0))
                valid_step_losses.append(step_loss)

    manual_mean_loss = torch.stack(valid_step_losses).mean()
    assert torch.allclose(out.loss, manual_mean_loss, atol=1e-6)

    # 验证右侧填充位（如第 0 条样本位置 6、7 的 PAD）即使改为其他 token id，也不会影响左侧有效位置的损失
    perturbed_in = input_ids.clone()
    perturbed_in[0, 6:] = 1234
    out_perturbed = model(perturbed_in, labels=labels)
    assert torch.allclose(out.loss, out_perturbed.loss, atol=1e-6)

