"""Loads a model from a local folder and measures its cache."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import utils
from mlx_lm.models.cache import KVCache, make_prompt_cache

from engine_app.contracts.errors import BackendError
from engine_app.contracts.memory import CacheGeometry, PoolId

from .cache import BLOCK_TOKENS, BlockBatchCache
from .tokenizer import MlxTokenizer


@dataclass(frozen=True, slots=True)
class LoadedModel:
    model: Any
    tokenizer: MlxTokenizer
    geometry: CacheGeometry
    context_tokens: int
    vocabulary: int


def weight_bytes(path: Path) -> int:
    return sum(file.stat().st_size for file in path.glob("model*.safetensors"))


def load_local(path: Path, pool: PoolId) -> LoadedModel:
    # MLX-LM treats a path that does not exist as a repository to download.
    if not path.is_dir():
        raise BackendError("the model folder does not exist")
    library: Any = utils
    model, config = library.load_model(path, trust_remote_code=False)
    # Without an explicit False, Transformers may ask on the terminal.
    options = {"trust_remote_code": False, "local_files_only": True}
    wrapper = library.load_tokenizer(path, options, eos_token_ids=config.get("eos_token_id"))
    text_config = {**config, **config.get("text_config", {})}
    for name in ("max_position_embeddings", "vocab_size"):
        if not isinstance(text_config.get(name), int):
            raise BackendError(f"config.json has no usable {name}")
    return LoadedModel(
        model=model,
        tokenizer=MlxTokenizer(wrapper),
        geometry=measure_geometry(model, text_config, pool),
        context_tokens=text_config["max_position_embeddings"],
        vocabulary=text_config["vocab_size"],
    )


def measure_geometry(model: Any, config: Mapping[str, Any], pool: PoolId) -> CacheGeometry:
    """Run one token and read the size of the cache it fills."""
    unsupported = {type(c).__name__ for c in make_prompt_cache(model) if type(c) is not KVCache}
    if unsupported:
        raise BackendError(f"unsupported cache type: {', '.join(sorted(unsupported))}")
    caches = [BlockBatchCache([0]) for _ in model.layers]
    mx.eval(model(mx.array([[0]]), cache=caches))
    if any(cache.keys is None for cache in caches):
        raise BackendError("the model does not use its cache as expected")
    mx.eval([cache.state for cache in caches])
    measured = sum(cache.nbytes for cache in caches) // BLOCK_TOKENS

    expected = _expected_bytes(config, caches[0].keys.dtype.size)
    if expected is not None and expected != measured:
        raise BackendError(
            f"the cache uses {measured} bytes per token but config.json implies {expected}"
        )
    return CacheGeometry("dense", measured, BLOCK_TOKENS, pool)


def _expected_bytes(config: Mapping[str, Any], value_bytes: int) -> int | None:
    """2 x layers x KV heads x head width x bytes per value, or None if not described."""
    layers, heads = config.get("num_hidden_layers"), config.get("num_attention_heads")
    if not layers or not heads:
        return None
    kv_heads = config.get("num_key_value_heads") or heads
    width = config.get("head_dim") or config.get("hidden_size", 0) // heads
    return int(2 * layers * kv_heads * width * value_bytes) or None
