"""A tiny random Qwen2 model with a byte-level tokenizer, made locally.

These tests use the CPU so that every machine gives the same result. Set
ENGINE_TEST_MLX_DEVICE=gpu to use Metal, which also enables the tests marked `metal`.
"""

import importlib
import importlib.util
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from engine_app.contracts.requests import ModelRef

ON_GPU = os.environ.get("ENGINE_TEST_MLX_DEVICE") == "gpu"

if importlib.util.find_spec("mlx") is not None and not ON_GPU:
    # MLX-LM picks its device when first imported, so this cannot wait for a fixture.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TEMPLATE = (
    "{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
CONFIG: dict[str, Any] = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "vocab_size": 256 + len(SPECIAL),
    "max_position_embeddings": 4096,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "eos_token_id": 258,
}


def write_tokenizer(path: Path) -> None:
    # Looked up at run time, because the package is absent where MLX is not installed.
    library: Any = importlib.import_module("tokenizers")
    byte_level = library.pre_tokenizers.ByteLevel
    letters = sorted(byte_level.alphabet())
    tokenizer = library.Tokenizer(
        library.models.BPE(vocab={c: i for i, c in enumerate(letters)}, merges=[])
    )
    tokenizer.pre_tokenizer = byte_level(add_prefix_space=False)
    tokenizer.decoder = library.decoders.ByteLevel()
    tokenizer.add_special_tokens([library.AddedToken(text, special=True) for text in SPECIAL])
    tokenizer.save(str(path / "tokenizer.json"))
    settings = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "<|im_end|>",
        "chat_template": TEMPLATE,
    }
    (path / "tokenizer_config.json").write_text(json.dumps(settings))


def write_model(path: Path, dtype: str = "float32", **changes: Any) -> ModelRef:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen2

    library: Any = qwen2
    path.mkdir(parents=True, exist_ok=True)
    config = {**CONFIG, **changes}
    (path / "config.json").write_text(json.dumps(config))
    model = library.Model(library.ModelArgs.from_dict(config))
    key = mx.random.key(11)
    weights = {}
    parameters: Any = tree_flatten(model.parameters())
    for name, value in parameters:
        key, part = mx.random.split(key)
        ones = "norm" in name
        # Large enough that every reply differs, so mixed-up rows cannot go unnoticed.
        random = mx.random.normal(value.shape, scale=0.15, key=part)
        weights[name] = (mx.ones(value.shape) if ones else random).astype(getattr(mx, dtype))
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    write_tokenizer(path)
    return ModelRef(alias="tiny", backend="mlx", path=path, revision="0")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.get_closest_marker("metal") and not ON_GPU:
            item.add_marker(pytest.mark.skip(reason="set ENGINE_TEST_MLX_DEVICE=gpu on a Mac"))


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> ModelRef:
    pytest.importorskip("mlx_lm", reason="MLX-LM is not installed")
    return write_model(tmp_path_factory.mktemp("mlx") / "tiny")


@pytest.fixture
def make_model(tmp_path: Path) -> Callable[..., ModelRef]:
    pytest.importorskip("mlx_lm", reason="MLX-LM is not installed")

    def make(dtype: str = "float32", **changes: Any) -> ModelRef:
        return write_model(tmp_path / "model", dtype, **changes)

    return make
