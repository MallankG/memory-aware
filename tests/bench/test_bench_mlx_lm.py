"""Unmodified MLX-LM on the CPU with a tiny random model."""

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from bench.metrics import RunResult
from bench.runner import benchmark, model_revision, replay
from bench.target import RequestRecord
from bench.targets import Spec
from bench.targets.mlx_lm import MlxLmTarget
from bench.timing import RealClock
from bench.trace import After, Trace, TraceEvent, TraceRequest
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.memory import UNIFIED
from engine_app.contracts.requests import Limits

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

CONTEXT = 1024
TEMPLATE = "{% for m in messages %}[user] {{ m['content'] }} {% endfor %}[assistant]"


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Looked up at run time, so types are the same where these are not installed.
    flatten: Any = importlib.import_module("mlx.utils").tree_flatten
    qwen: Any = importlib.import_module("mlx_lm.models.qwen2")
    tokenizers: Any = importlib.import_module("tokenizers")
    transformers: Any = importlib.import_module("transformers")

    path = tmp_path_factory.mktemp("tiny")
    # One token per byte. Transformers insists on byte-level BPE for this model type.
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    vocabulary = {letter: i for i, letter in enumerate([*alphabet, "<|endoftext|>"])}
    raw = tokenizers.Tokenizer(tokenizers.models.BPE(vocabulary, []))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = tokenizers.decoders.ByteLevel()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, eos_token="<|endoftext|>"
    )
    tokenizer.chat_template = TEMPLATE
    tokenizer.save_pretrained(path)

    config = {
        "model_type": "qwen2",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": len(vocabulary),
        "max_position_embeddings": CONTEXT,
        "eos_token_id": vocabulary["<|endoftext|>"],
    }
    mx.random.seed(0)
    model = qwen.Model(qwen.ModelArgs.from_dict(config))
    (path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / "model.safetensors"), dict(flatten(model.parameters())))
    return path


def ask(id: str, prompt: int, reply: int, at_s: float = 0.0) -> TraceRequest:
    return TraceRequest(id, ServiceClass.INTERACTIVE, prompt, reply, 1, at_s=at_s)


def run(
    path: Path, trace: Trace, target: MlxLmTarget | None = None
) -> tuple[RunResult, dict[str, RequestRecord]]:
    target = target or MlxLmTarget(path, Limits(max_active=2), prefill_step_tokens=64)
    result = replay(target, trace, RealClock(), "mlx_lm", 0)
    assert result.error == ""
    return result, {r.id: r for r in result.requests}


def test_replays_with_real_time_and_memory(model_path: Path) -> None:
    trace = Trace(
        "t",
        "",
        0,
        (ask("long", 300, 8), ask("b", 20, 4), ask("c", 20, 4), ask("huge", CONTEXT, 1)),
    )
    result, r = run(model_path, trace)
    assert [r[i].outcome for i in ("long", "b", "c")] == ["finished"] * 3
    assert [r[i].output_tokens for i in ("long", "b", "c")] == [8, 4, 4]
    assert r["huge"].reason == "reject_context"
    for id in ("long", "b", "c"):
        times = [r[id].scheduled_s, r[id].submitted_s, r[id].admitted_s, r[id].first_chunk_s]
        times += [r[id].first_text_s, r[id].ended_s]
        known = [t for t in times if t is not None]
        assert len(known) == 6 and known == sorted(known)
    assert not result.simulated
    assert max(s.peak[UNIFIED] for s in result.memory) > 0
    # "c" joins "long" in the prompt batch while "b" is already writing. MLX-LM does not count
    # rows that are still reading against its limit, so three rows run with a limit of two.
    assert max(s.reserved for s in result.layout) == 2 * 512 + 256
    assert result.settings == {"max_active": 2, "chunk_tokens": 64}


def test_cancel_removes_the_request(model_path: Path) -> None:
    cancel = TraceEvent("cancel", "a", at_s=0.0)
    _, r = run(model_path, Trace("t", "", 0, (ask("a", 50, 900), ask("b", 20, 3)), (cancel,)))
    assert (r["a"].outcome, r["b"].outcome) == ("canceled", "finished")


def test_device_failure_is_reported_and_later_work_runs(model_path: Path) -> None:
    class Failing(MlxLmTarget):
        def run(self, clock: Any, recorder: Any) -> None:
            broken, whole = self._generator, self._generator.next

            def fail() -> None:
                broken.next = whole
                raise RuntimeError("[malloc] Unable to allocate 1 bytes.")

            broken.next = fail
            super().run(clock, recorder)

    trace = Trace("t", "", 0, (ask("a", 20, 3), ask("b", 20, 3, at_s=0.3)))
    result, r = run(model_path, trace, Failing(model_path))
    assert (r["a"].outcome, r["b"].outcome) == ("failed", "finished")
    assert result.allocation_failures == 1


def test_whole_benchmark_in_separate_processes(model_path: Path) -> None:
    second = TraceRequest(
        "b", ServiceClass.INTERACTIVE, 20, 3, 2, after=After("a", "first_chunk", 0.01)
    )
    trace = Trace("t", "", 0, (ask("a", 100, 5), second))
    revision = model_revision(model_path)
    spec = Spec("mlx_lm", "mlx", model_path, "tiny", revision)
    report = benchmark(trace, ["mlx_lm"], spec, 1)
    assert report.kind == "measured" and report.notice == ""
    assert report.metrics[0].outcomes["finished"] == 2
    assert report.trace.is_resolved
    assert report.trace.resolution is not None and not report.trace.resolution.simulated
