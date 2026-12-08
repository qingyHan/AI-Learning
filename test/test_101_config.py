"""第 1 讲的检查：目录是否建好，配置与分词器是否正确。

在仓库根目录运行：python -m pytest test/test_101_config.py -q
"""
import importlib
import math
import os

import pytest
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(ROOT, "model")


# ---------- 目录结构 ----------

@pytest.mark.parametrize(
    "path",
    [
        "model/__init__.py",
        "model/model_minimind.py",
        "model/tokenizer.json",
        "model/tokenizer_config.json",
        "dataset/__init__.py",
        "dataset/lm_dataset.py",
        "trainer/trainer_utils.py",
        "trainer/train_pretrain.py",
        "eval/__init__.py",
        "eval/eval_utils.py",
        "eval/eval_pretrain.py",
    ],
)
def test_project_files_exist(path):
    # 笔记中的目录树里列出的文件都必须存在
    assert os.path.isfile(os.path.join(ROOT, path)), f"缺少文件：{path}"


@pytest.mark.parametrize("module", ["model.model_minimind", "dataset.lm_dataset", "trainer.trainer_utils", "eval.eval_utils"])
def test_modules_importable(module):
    # 能导入说明包结构（__init__.py）和文件名都没有写错
    importlib.import_module(module)


# ---------- 配置 ----------

def test_default_values():
    # 默认值对应 MiniMind 的规格：768 维、8 层、词表 6400、8 个 Query 头、4 个 Key/Value 头
    c = MiniMindConfig()
    assert (c.hidden_size, c.num_hidden_layers) == (768, 8)
    assert c.vocab_size == 6400
    assert (c.num_attention_heads, c.num_key_value_heads) == (8, 4)
    assert c.head_dim == 96
    assert c.hidden_act == "silu"
    assert c.rope_theta == 1e6
    assert c.max_position_embeddings == 32768
    assert c.tie_word_embeddings is True
    assert c.use_moe is False
    assert c.rope_scaling is None


def test_intermediate_size_formula():
    # 768 * pi / 64 = 37.7，向上取整为 38，再乘 64 得 2432
    assert MiniMindConfig().intermediate_size == 2432
    assert MiniMindConfig(hidden_size=512).intermediate_size == math.ceil(512 * math.pi / 64) * 64


def test_head_layout_is_consistent():
    c = MiniMindConfig()
    # 多头拼接之后要回到 hidden_size
    assert c.num_attention_heads * c.head_dim == c.hidden_size
    # Query 头数必须能被 Key/Value 头数整除，否则 GQA 无法分组
    assert c.num_attention_heads % c.num_key_value_heads == 0


def test_overrides_take_effect():
    # 后面的测试会用这种小配置来加快运行
    c = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    assert c.head_dim == 16
    assert c.num_hidden_layers == 2


def test_yarn_only_when_enabled():
    c = MiniMindConfig(inference_rope_scaling=True)
    assert c.rope_scaling["type"] == "yarn" and c.rope_scaling["factor"] == 16


def test_config_round_trip(tmp_path):
    # 保存再读取，字段不能丢，派生字段（intermediate_size）与 YaRN 配置要一致
    c = MiniMindConfig(hidden_size=128, num_hidden_layers=3, inference_rope_scaling=True)
    c.save_pretrained(tmp_path)
    c2 = MiniMindConfig.from_pretrained(tmp_path)
    assert (c2.hidden_size, c2.num_hidden_layers, c2.intermediate_size) == (128, 3, c.intermediate_size)
    assert c2.rope_scaling is not None and c2.rope_scaling["factor"] == 16


# ---------- 分词器 ----------

def test_tokenizer_matches_config():
    # 词表大小、BOS、EOS 必须与配置一致，否则输出层的宽度和特殊 token 会对不上
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    c = MiniMindConfig()
    assert len(tok) == c.vocab_size
    assert tok.bos_token_id == c.bos_token_id
    assert tok.eos_token_id == c.eos_token_id


def test_tokenizer_round_trip():
    # 编码后再解码应还原原文
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    text = "你好，MiniMind！"
    ids = tok(text, add_special_tokens=False).input_ids
    assert tok.decode(ids) == text


def test_tokenizer_example_in_note():
    # 笔记第 2 节中使用的例子
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tok("今天天气很好", add_special_tokens=False).input_ids
    assert ids == [5640, 3660, 1574, 658]
    assert [tok.decode([i]) for i in ids] == ["今天", "天气", "很", "好"]
