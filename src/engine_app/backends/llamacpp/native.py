"""Every call into llama.cpp. Written for llama-cpp-python 0.3.38 and no other version.

The low-level API changes between releases, so nothing outside this module may use it. The
older `llama_decode` and `llama_batch` are deprecated in this release. This module uses their
replacements, `llama_process` and `llama_batch_ext`.

A wrong argument can end the process instead of raising, because llama.cpp checks many of them
with an assertion. Callers must pass valid tokens, sequences and positions.
"""

import ctypes
import importlib
import re
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine_app.contracts.errors import AllocationFailed, BackendError, DeviceLost
from engine_app.contracts.memory import MIB

# Loaded by name, so that type checks give the same result with and without the package.
lib: Any = importlib.import_module("llama_cpp.llama_cpp")
np: Any = importlib.import_module("numpy")

VERSION = "0.3.38"
if (_found := importlib.import_module("llama_cpp").__version__) != VERSION:
    raise ImportError(f"this backend needs llama-cpp-python {VERSION}, not {_found}")

BATCH_TOKENS = 2048
"""Most tokens in one call. llama.cpp ends the process if a batch is larger."""
CELL_STEP = 256
"""llama.cpp rounds the number of cells up to a multiple of this."""

_BUFFER = re.compile(r"(\S+)\s+(\w+) buffer size\s*=\s*([\d.]+) MiB")
_NO_MEMORY = re.compile(
    r"failed to allocate|unable to allocate|failed to reserve|out of memory|bad_alloc",
    re.IGNORECASE,
)


# Messages


class _Log:
    """Keeps messages while something is recording them, and drops all others.

    llama.cpp gives no promise that its messages never quote input.
    """

    def __init__(self) -> None:
        self._lines: list[str] | None = None

    def __call__(self, level: int, text: bytes, _: object) -> None:
        if self._lines is not None:
            self._lines.append(text.decode("utf-8", "replace").strip())

    @contextmanager
    def record(self) -> Iterator[list[str]]:
        lines: list[str] = []
        self._lines = lines
        try:
            yield lines
        finally:
            self._lines = None


log = _Log()
_log_callback = lib.llama_log_callback(log)
"""Must stay referenced for as long as the library is loaded."""
lib.llama_log_set(_log_callback, None)
lib.llama_backend_init()


def buffer_bytes(lines: Sequence[str]) -> dict[tuple[str, str], int]:
    """Buffers by place and use, such as ("CUDA0", "KV").

    The library has no C function for this. It prints sizes with two decimals, so each one is
    exact to about 5 KiB.
    """
    found: dict[tuple[str, str], int] = {}
    for line in lines:
        if match := _BUFFER.search(line):
            place, use, size = match.groups()
            found[place, use] = found.get((place, use), 0) + round(float(size) * MIB)
    return found


def _failure(lines: Sequence[str], path: Path, message: str) -> BackendError:
    if any(_NO_MEMORY.search(line) for line in lines):
        return AllocationFailed(f"{message}: the device is out of memory")
    reason = next((line for line in reversed(lines) if "error" in line or "failed" in line), "")
    reason = reason.replace(str(path), path.name)
    return BackendError(f"{message}: {reason}" if reason else message)


# Devices


@dataclass(frozen=True, slots=True)
class Device:
    name: str
    pci_id: str | None
    handle: int
    model: str = "unknown GPU"
    total: int = 0


class _Props(ctypes.Structure):
    """`ggml_backend_dev_props`, which the Python package does not define."""

    _fields_ = [
        ("name", ctypes.c_char_p),
        ("description", ctypes.c_char_p),
        ("memory_free", ctypes.c_size_t),
        ("memory_total", ctypes.c_size_t),
        ("type", ctypes.c_int),
        ("device_id", ctypes.c_char_p),
        # Larger than the real field, so that a write can never pass the end.
        ("capabilities", ctypes.c_uint8 * 64),
    ]


def _ggml(name: str, result: Any, *arguments: Any) -> Any:
    """A function of the tensor library, which has two parts."""
    loader: Any = importlib.import_module("llama_cpp._ctypes_extensions")
    folder: Path = Path(lib.__file__).parent / "lib"
    for part in ("ggml", "ggml-base"):
        function = getattr(loader.load_shared_library(part, folder), name, None)
        if function is not None:
            function.restype, function.argtypes = result, list(arguments)
            return function
    raise AttributeError(f"llama.cpp has no function {name}")


def cuda_device() -> Device | None:
    """The first NVIDIA GPU that llama.cpp can use."""
    count = _ggml("ggml_backend_dev_count", ctypes.c_size_t)
    get = _ggml("ggml_backend_dev_get", ctypes.c_void_p, ctypes.c_size_t)
    name_of = _ggml("ggml_backend_dev_name", ctypes.c_char_p, ctypes.c_void_p)
    describe = _ggml("ggml_backend_dev_get_props", None, ctypes.c_void_p, ctypes.POINTER(_Props))
    for index in range(count()):
        handle = get(index)
        name = name_of(handle).decode()
        if name.startswith("CUDA"):
            props = _Props()
            describe(handle, ctypes.byref(props))
            return Device(
                name,
                props.device_id.decode() if props.device_id else None,
                handle,
                (props.description or b"unknown GPU").decode(errors="replace"),
                props.memory_total,
            )
    return None


def device_memory(device: Device) -> tuple[int, int]:
    """Free and total bytes, as the CUDA driver tells this process."""
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    size = ctypes.POINTER(ctypes.c_size_t)
    read = _ggml("ggml_backend_dev_memory", None, ctypes.c_void_p, size, size)
    read(device.handle, ctypes.byref(free), ctypes.byref(total))
    return free.value, total.value


# Models


class Model:
    """An open GGUF file. With `vocab_only` it holds no weights."""

    def __init__(self, path: Path, device: Device | None = None, vocab_only: bool = False) -> None:
        params = lib.llama_model_default_params()
        # An empty list keeps every other device out, such as Metal.
        devices = (ctypes.c_void_p * 2)(device.handle if device else None, None)
        params.devices = ctypes.addressof(devices)
        params.n_gpu_layers = -1 if device else 0
        params.split_mode = lib.LLAMA_SPLIT_MODE_NONE
        params.vocab_only = vocab_only
        with log.record() as lines:
            handle = lib.llama_model_load_from_file(str(path).encode(), params)
        if not handle:
            raise _failure(lines, path, "the model could not be loaded")
        self.path = path
        self.buffers = buffer_bytes(lines)
        self.handle = handle
        self.vocab = lib.llama_model_get_vocab(handle)
        self.free = weakref.finalize(self, lib.llama_model_free, handle)

    def text(self, key: str) -> str | None:
        """A single metadata value. Arrays are not supported by llama.cpp."""
        size = lib.llama_model_meta_val_str(self.handle, key.encode(), None, 0)
        if size < 0:
            return None
        buffer = ctypes.create_string_buffer(size + 1)
        lib.llama_model_meta_val_str(self.handle, key.encode(), buffer, size + 1)
        return buffer.value.decode("utf-8", "replace")

    def number(self, key: str) -> int | None:
        value = self.text(key)
        return int(value) if value is not None and value.isdecimal() else None

    @property
    def is_plain_decoder(self) -> bool:
        """False for models that keep something other than a cache of keys and values."""
        handle = self.handle
        return bool(lib.llama_model_has_decoder(handle)) and not (
            lib.llama_model_has_encoder(handle)
            or lib.llama_model_is_recurrent(handle)
            or lib.llama_model_is_hybrid(handle)
            or lib.llama_model_is_diffusion(handle)
        )

    @property
    def context_tokens(self) -> int:
        return int(lib.llama_model_n_ctx_train(self.handle))

    # Vocabulary. llama.cpp allows these calls from any thread.

    @property
    def vocabulary(self) -> int:
        return int(lib.llama_vocab_n_tokens(self.vocab))

    @property
    def chat_template(self) -> str | None:
        template = lib.llama_model_chat_template(self.handle, None)
        return template.decode("utf-8", "replace") if template else None

    def end_tokens(self) -> frozenset[int]:
        ends = lib.llama_vocab_is_eog
        return frozenset(token for token in range(self.vocabulary) if ends(self.vocab, token))

    def first_token(self) -> int | None:
        """The token that must start every prompt, if the model wants one."""
        if not lib.llama_vocab_get_add_bos(self.vocab):
            return None
        token = int(lib.llama_vocab_bos(self.vocab))
        return token if token >= 0 else None

    def special_text(self, name: str) -> str:
        """The text of the "bos" or "eos" token, for chat templates."""
        token = int(getattr(lib, f"llama_vocab_{name}")(self.vocab))
        text = lib.llama_vocab_get_text(self.vocab, token) if token >= 0 else None
        return text.decode("utf-8", "replace") if text else ""

    def tokenize(self, text: bytes) -> list[int]:
        size = len(text) + 8
        while True:
            tokens = (lib.llama_token * size)()
            count = lib.llama_tokenize(self.vocab, text, len(text), tokens, size, False, True)
            if count >= 0:
                return list(tokens[:count])
            if -count <= size:
                raise BackendError("the text could not be turned into tokens")
            size = -count

    def piece(self, token: int) -> bytes:
        """The bytes of a token. Control tokens have none."""
        size = 64
        while True:
            buffer = ctypes.create_string_buffer(size)
            count = lib.llama_token_to_piece(self.vocab, token, buffer, size, 0, False)
            if count >= 0:
                return bytes(buffer.raw[:count])
            size = -count


# Running


class Sampler:
    """Chooses tokens for one row."""

    def __init__(self, temperature: float, top_p: float) -> None:
        self._chain: Any = None
        # The smallest nucleus is the best token alone.
        if temperature < 1e-4 or top_p <= 0:
            return
        chain = lib.llama_sampler_chain_init(lib.llama_sampler_chain_default_params())
        if top_p < 1:
            lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_top_p(top_p, 1))
        lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_temp(temperature))
        lib.llama_sampler_chain_add(chain, lib.llama_sampler_init_dist(lib.LLAMA_DEFAULT_SEED))
        self._chain = chain
        weakref.finalize(self, lib.llama_sampler_free, chain)

    def pick(self, context: Any, index: int, vocabulary: int) -> int:
        if self._chain is not None:
            return int(lib.llama_sampler_sample(self._chain, context, index))
        logits = lib.llama_get_logits_ith(context, index)
        if not logits:
            raise BackendError("llama.cpp returned no scores for a finished prompt")
        return int(np.ctypeslib.as_array(logits, shape=(vocabulary,)).argmax())


@dataclass(frozen=True, slots=True)
class Feed:
    """Tokens to add to one sequence, starting at `position`."""

    sequence: int
    position: int
    tokens: Sequence[int]
    sampler: Sampler | None = None
    """Set if the next token is wanted."""


class Context:
    """One cache with a fixed number of cells, shared by all sequences."""

    def __init__(self, model: Model, cells: int, sequences: int, threads: int) -> None:
        params = lib.llama_context_default_params()
        params.n_ctx = cells
        params.n_batch, params.n_ubatch = BATCH_TOKENS, 512
        params.n_seq_max = sequences
        # The default makes room for the scores of every prompt token. Less than one per
        # sequence ends the process.
        params.n_outputs_max = sequences
        params.n_threads = params.n_threads_batch = threads
        # Any sequence may use any free cell. The other layout gives each one a fixed share.
        params.kv_unified = True
        params.swa_full = True
        params.no_perf = True
        with log.record() as lines:
            handle = lib.llama_init_from_model(model.handle, params)
        if not handle:
            raise _failure(lines, model.path, "the cache could not be created")
        self.buffers = buffer_bytes(lines)
        self.cells = int(lib.llama_n_ctx(handle))
        self._handle = handle
        self._memory = lib.llama_get_memory(handle)
        self._batch = lib.llama_batch_ext_init(handle)
        self._batch_tokens = int(lib.llama_n_batch(handle))
        self._vocabulary = model.vocabulary

    def run(self, feeds: Sequence[Feed]) -> Mapping[int, int]:
        """Process all feeds and return the next token of each sequence that wants one."""
        chosen: dict[int, int] = {}
        wanted: list[tuple[int, Feed]] = []
        filled = 0

        def flush() -> None:
            nonlocal filled
            self._process()
            for index, feed in wanted:
                assert feed.sampler is not None
                chosen[feed.sequence] = feed.sampler.pick(self._handle, index, self._vocabulary)
            wanted.clear()
            filled = 0

        lib.llama_batch_ext_clear(self._batch)
        for feed in feeds:
            last = len(feed.tokens) - 1
            for offset, token in enumerate(feed.tokens):
                if filled == self._batch_tokens:
                    flush()
                    lib.llama_batch_ext_clear(self._batch)
                index = self._add(feed.sequence, token, feed.position + offset)
                filled += 1
                if offset == last and feed.sampler is not None:
                    lib.llama_batch_ext_set_output_logits(self._batch, index, True)
                    wanted.append((index, feed))
        if filled:
            flush()
        return chosen

    def _add(self, sequence: int, token: int, position: int) -> int:
        index = int(lib.llama_batch_ext_add_token(self._batch, sequence, token))
        if index < 0:
            raise BackendError(f"llama.cpp refused a token with code {index}")
        lib.llama_batch_ext_set_pos(self._batch, index, ctypes.byref(lib.llama_pos(position)))
        return index

    def _process(self) -> None:
        check(lib.llama_process(self._handle, lib.LLAMA_PROCESS_TYPE_DECODE, self._batch))

    def remove(self, sequence: int) -> None:
        """Free the cells of a sequence."""
        if not lib.llama_memory_seq_rm(self._memory, sequence, -1, -1):
            raise BackendError("llama.cpp could not remove a row")

    def held(self, sequence: int) -> int:
        """Cells of a sequence. Nothing is shared, so this is also its length."""
        return int(lib.llama_memory_seq_pos_max(self._memory, sequence)) + 1

    def synchronize(self) -> None:
        lib.llama_synchronize(self._handle)

    def close(self) -> list[str]:
        """Free everything. Returns the messages, which compare planned and real buffers."""
        with log.record() as lines:
            lib.llama_batch_ext_free(self._batch)
            lib.llama_free(self._handle)
        return lines


def check(status: int) -> None:
    """Turn the result of `llama_process` into a contract error."""
    if status == 0:
        return
    if status == 1:
        raise AllocationFailed("no free cells are left in the cache")
    if status == -2:
        raise AllocationFailed("the device is out of memory")
    if status == -3:
        raise DeviceLost("the device failed while computing")
    raise BackendError(f"llama.cpp failed with code {status}")
