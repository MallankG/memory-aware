# Benchmark: speed-check (measured)

- Model: coder-7b, revision files-d0d28795e667bd3e, backend mlx
- Machine: Mac16,13, Apple M4, 10 cores, 16,384 MiB
- System: Darwin 27.2.1, arm64, Python 3.12.13
- Packages: memory-aware-engine 0.1.0, mlx 0.33.0, mlx-lm 0.32.2, transformers 5.27.1
- Code: 37b2f5d4db7ce1795de93000f6ae66b1caa642e6
- Pause before every run: 60 s
- Trace: seed 0, SHA-256 `e54a9aba620924ce3c2749971b1723cd96469f7d574049cf458d705242a5b3f2`
- Run order: 0:mlx_lm, 1:mlx_lm, 2:mlx_lm
- Created: 2026-12-24T02:49:50+00:00

## Outcomes

| Run | Target | finished | failed | rejected | canceled | expired | missing | allocation failures | power | thermal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | mlx_lm | 1 | 0 | 0 | 0 | 0 | 0 | 0 | normal, battery | no warning |
| 1 | mlx_lm | 1 | 0 | 0 | 0 | 0 | 0 | 0 | normal, battery | no warning |
| 2 | mlx_lm | 1 | 0 | 0 | 0 | 0 | 0 | 0 | normal, battery | no warning |

## Values per run

| Value | 0:mlx_lm | 1:mlx_lm | 2:mlx_lm |
| --- | ---: | ---: | ---: |
| completion_s.interactive | 5.037 | 5.070 | 5.477 |
| output_tokens_per_s | 12.707 | 12.623 | 11.686 |
| padding_share | 0.0% | 0.0% | 0.0% |
| peak_bytes.unified | 4,511 MiB | 4,511 MiB | 4,511 MiB |
| ttft_p50_s.interactive | 2.392 | 2.421 | 2.434 |
| ttft_p95_s.interactive | 2.392 | 2.421 | 2.434 |

## Drift

Median of the later runs divided by the earlier ones.

| Value | mlx_lm |
| --- | ---: |
| completion_s.interactive | 1.087 |
| output_tokens_per_s | 0.920 |
| peak_bytes.unified | 1.000 |
| ttft_p50_s.interactive | 1.018 |
| ttft_p95_s.interactive | 1.018 |

Percentiles use the nearest-rank method. A request that did not finish counts as infinitely slow. `none` means the value could not be measured.
