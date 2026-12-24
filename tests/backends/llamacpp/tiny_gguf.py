"""TEST ONLY. Writes a small random Qwen2 model with a byte-level vocabulary as GGUF.

The format is simple, so the tests need neither a download nor another package.
"""

import math
import random
import struct
from array import array
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

ALIGNMENT = 32
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
TEMPLATE = (
    "{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
CONFIG = {
    "context_length": 4096,
    "embedding_length": 64,
    "block_count": 2,
    "feed_forward_length": 128,
    "attention.head_count": 4,
    "attention.head_count_kv": 2,
    "attention.layer_norm_rms_epsilon": 1e-6,
    "rope.freq_base": 10000.0,
}


def byte_letters() -> list[str]:
    """The printable letter that stands for each byte in this kind of vocabulary."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = iter(range(256, 512))
    return [chr(byte) if byte in plain else chr(next(extra)) for byte in range(256)]


def write_gguf(
    path: Path,
    template: str | None = TEMPLATE,
    silent: Collection[int] = (),
    seed: int = 11,
    **changes: Any,
) -> Path:
    """`silent` lists tokens that a greedy reply never contains."""
    config = {**CONFIG, **{k.replace("__", "."): v for k, v in changes.items()}}
    tokens = [*byte_letters(), *SPECIAL]
    fields: dict[str, Any] = {
        "general.architecture": "qwen2",
        **{f"qwen2.{name}": value for name, value in config.items()},
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": [1] * 256 + [3] * len(SPECIAL),
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.eos_token_id": 258,
        "tokenizer.ggml.add_bos_token": False,
    }
    if template is not None:
        fields["tokenizer.chat_template"] = template
    tensors = _tensors(config, len(tokens), silent, seed)

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(fields))
    header += b"".join(_text(name) + _value(value) for name, value in fields.items())
    offset, body = 0, b""
    for name, (shape, data) in tensors.items():
        header += _text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, 0, offset)
        body += _padded(data)
        offset = len(body)
    path.write_bytes(_padded(header) + body)
    return path


def _tensors(
    config: Mapping[str, Any], vocabulary: int, silent: Collection[int], seed: int
) -> dict[str, tuple[list[int], bytes]]:
    width, heads = config["embedding_length"], config["attention.head_count"]
    small = width // heads * config["attention.head_count_kv"]
    inner = config["feed_forward_length"]
    shapes = {"token_embd.weight": [width, vocabulary], "output.weight": [width, vocabulary]}
    shapes["output_norm.weight"] = [width]
    for layer in range(config["block_count"]):
        shapes |= {
            f"blk.{layer}.{name}": shape
            for name, shape in {
                "attn_norm.weight": [width],
                "attn_q.weight": [width, width],
                "attn_q.bias": [width],
                "attn_k.weight": [width, small],
                "attn_k.bias": [small],
                "attn_v.weight": [width, small],
                "attn_v.bias": [small],
                "attn_output.weight": [width, width],
                "ffn_norm.weight": [width],
                "ffn_gate.weight": [width, inner],
                "ffn_up.weight": [width, inner],
                "ffn_down.weight": [inner, width],
            }.items()
        }
    source = random.Random(seed)

    def data(name: str, size: int) -> bytes:
        if "norm" in name:
            return array("f", [1.0] * size).tobytes()
        # Large enough that every reply differs, so mixed-up rows cannot go unnoticed.
        values = array("f", [source.gauss(0, 0.15) for _ in range(size)])
        if name == "output.weight":
            for token in silent:
                # Its score is then 0, and that of the best other token is far above.
                values[token * width : (token + 1) * width] = array("f", bytes(4 * width))
        return values.tobytes()

    return {name: (shape, data(name, math.prod(shape))) for name, shape in shapes.items()}


def _padded(data: bytes) -> bytes:
    return data + bytes(-len(data) % ALIGNMENT)


def _text(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def _value(value: Any) -> bytes:
    """The type number, then the value."""
    match value:
        case bool():
            return struct.pack("<I?", 7, value)
        case int():
            return struct.pack("<II", 4, value)
        case float():
            return struct.pack("<If", 6, value)
        case str():
            return struct.pack("<I", 8) + _text(value)
        case _:
            return struct.pack("<I", 9) + _array(value)


def _array(values: Sequence[Any]) -> bytes:
    if isinstance(values[0], str):
        return struct.pack("<IQ", 8, len(values)) + b"".join(map(_text, values))
    return struct.pack(f"<IQ{len(values)}i", 5, len(values), *values)
