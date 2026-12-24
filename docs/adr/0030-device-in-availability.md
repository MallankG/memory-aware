# 0030 The device in Availability

Status: accepted. Needed by WP-16.

| Change | Reason | Written by | Used by |
| --- | --- | --- | --- |
| `Availability.device`, empty by default | Measured memory must not be used with another GPU. The facts it was stored with had the computer, the processor and the library, but not the GPU | The backend's `probe` | The source text of measured memory, in the worker, `engine calibrate`, `engine doctor` and the benchmarks |

- The text must be the same at every start, so it has the total memory and never the free memory.
- It is not in `reason`, because `engine doctor` shows a reason of a working backend as a warning.
- A backend that leaves it empty is described by its `reason`, as before. Tables that were measured on a CPU or with MLX stay valid. Tables measured on an NVIDIA GPU must be measured again.
