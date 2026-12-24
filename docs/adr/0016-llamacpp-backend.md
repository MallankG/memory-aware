# 0016 llama.cpp backend

Status: accepted for the backend. The change to CI is a proposal.

Everything here was read in the source of llama-cpp-python 0.3.38, or run on a Linux CPU with a tiny random model. No GPU has run this code, and nothing here is about speed.

## Interface to the library

| Topic | Decision |
| --- | --- |
| Deprecated calls | The pinned header deprecates `llama_batch`, `llama_decode` and `llama_encode`. The backend uses their replacements, `llama_batch_ext` and `llama_process` |
| Isolation | All calls are in `native.py`, which refuses any other version of the package |
| Checks before each call | The library ends the process on many wrong arguments, such as an unknown token or a batch that is too large. The backend checks them first |
| Messages of the library | Kept only while a model or cache is created, and only sizes and the last failure are used. All others are dropped |
| Errors | No free cell and failed allocation become `AllocationFailed`. A failed computation becomes `DeviceLost`. Anything else is a `BackendError` |

**A lost GPU will probably end the worker.** The CUDA part of the library aborts the process on a driver error instead of returning a code. So `DeviceLost` may never be raised on NVIDIA hardware, and the restart of the worker is the real protection.

## Cell accounting

PRD section 7 treats the cache as a fixed supply, without margin or temporary memory. The pinned release confirms this, under the settings below.

| Question | Finding |
| --- | --- |
| When is the cache reserved? | All of it when the context is created. It never grows. The buffer size reported by the library matched cells x bytes per token |
| Unified or split? | Split gives every sequence an equal, fixed share, so short rows would waste most of theirs. The backend uses one unified cache, where any row can use any cell |
| What does a row cost? | One cell per position. The last reply token never enters the cache, so a row uses one cell less than its reservation |
| Shared cells | Only an explicit copy between sequences shares a cell. The backend never copies, so the sum over rows is exact |
| Fragmentation | Free cells are taken one by one and need not be neighbors, so scattered cells are as good as others |
| Removing a row | Frees its cells at once and cannot fail for a whole sequence |
| Temporary memory | The working buffers are created with the context, for the largest step. They stay, so they belong to the baseline, and later steps did not raise them |
| Rounding | The number of cells is rounded up to a multiple of 256. The backend asks only for multiples |

**Evidence.** In three runs, 1,452 rows of random size joined, ran in three groups with changing chunk sizes and left, some of them early. The cache had 2,048 cells and up to 1,919 were in use. After each of the 4,500 steps the library's own count of every row was equal to the backend's. No allocation failed. At the end the library reported that its working buffers still had the planned size.

A row is refused before it starts if the positions promised to all rows would exceed the supply. Otherwise a cache could fill up in the middle of a reply and cost a whole group.

### Number of cells

The cache may not take the whole budget, because the engine keeps the safety margin and at least 256 MiB of temporary memory free. The backend subtracts both, the weights and the working buffers, and uses at most 65,536 cells. On a CPU it also leaves 512 MiB for the Python process. Fewer than 1,024 cells is an `AllocationFailed`.

After loading, the real cache size is compared with the price of a cell. A model whose cache is built differently is refused, because every reservation would be wrong. Models with a recurrent state, an encoder or diffusion are refused as well.

## GPU memory

NVML gives the total, the use by all programs and the use by this process. The library's own buffer sizes are the fallback. The driver's share is then measured once during loading, because later on other programs change the total. On Windows and in containers the size per process is often missing, so the fallback matters.

`measure` reports the memory of this process only, because another worker may share the GPU. `device_pools` reports what all other programs use as `used_by_others`. One weak spot remains: without a size per process, the driver's share is the change of the whole device during loading. If another program takes or frees GPU memory in those seconds, that share is wrong until the model is loaded again. Loading one worker at a time avoids it.

## Grouped and separate replies

192 rows with fixed random prompts of 1 to 600 tokens, 24 reply tokens each, greedy, in groups that rows joined one step apart, with chunks of 50 and 256 tokens. One thread.

| Measure | Result |
| --- | --- |
| Rows with the same reply | 192 of 192 |
| Reply tokens with a different score | 4,598 of 4,608 |
| Largest difference in log probability | 0.0005 |

The differences are explained: rows sit in other cells and other batch shapes, so sums are rounded in another order. With a real model, two almost equal candidates can therefore swap, and a reply can differ from there on. That is not a mixing of rows. It has to be checked with a real model in the final test.

## Proposed change to CI

Without this, the tests of this backend are skipped in CI.

```diff
     runs-on: ${{ matrix.os }}
-    timeout-minutes: 20
+    timeout-minutes: 45
     env:
       UV_LOCKED: "1"
+      # llama.cpp is compiled here and cached. The next machine can have another processor.
+      CMAKE_ARGS: -DGGML_NATIVE=OFF
     steps:
       - uses: actions/checkout@v5
       - uses: astral-sh/setup-uv@v7
-      - run: uv sync --extra mlx
+      - run: uv sync --extra mlx --extra llamacpp
```

| Topic | Finding |
| --- | --- |
| Prebuilt packages | PyPI has only the source, 79 MB. Any other source would change `uv.lock` |
| Compiler | Needs C and C++ compilers. CMake and Ninja come from PyPI if missing. The three runner images include compilers |
| Time | About 5 minutes here, twice, with 2 compiler jobs on 4 shared cores (5:26 with the default, 4:59 with the setting above). The runners were not measured |
| Cache | `setup-uv` keeps wheels that were built from source, with a key that contains `uv.lock`. So only the first run after a lock change should compile |
| `GGML_NATIVE=OFF` | All tests of this backend also passed on a build with this setting. By default the library is built for the processor of the build machine. A cached copy could then crash on another runner |

Unknown until it runs: the time on each runner, and whether the long paths inside the archive are a problem on Windows. If the build proves too slow, use a separate job for this backend so that the other checks stay fast.

A build for NVIDIA GPUs needs the CUDA toolkit and `CMAKE_ARGS=-DGGML_CUDA=on`. uv does not notice a change of that variable, so add `--reinstall-package llama-cpp-python --no-cache`.

## MLX on CUDA as a second option for Linux

Decision: **not now.** PRD section 14 adds it only if it passes conformance and is clearly faster. Neither can be tested without an NVIDIA GPU. Adding it would mean a second GPU library to package and support, without known benefit. llama.cpp also covers Windows.

Look at it again when an NVIDIA machine is available. Add it only if both are true there:

1. The shared conformance suite passes unchanged on MLX with CUDA.
2. It is clearly faster than this backend, with the same model size and precision and the traces of `bench/`. The owner sets the threshold before the first run.
