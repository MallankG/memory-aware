# 0019 How gate G3 is decided, and what happens with measured pressure marks

Status: accepted.

## One computer never passes the gate

G3 is about three systems, and no computer has all of them. The part of the final test therefore reports one system and names the others as open. A second command combines the result files of three computers. It passes only if all three are complete, have the same clean commit, and nothing failed.

| Question | Decision |
| --- | --- |
| Does a skipped test count? | No. It is a gap. Only tests meant for another system are left out |
| Does a CPU run count on Linux and Windows? | No. PRD section 14 says that CPU results do not replace the GPU. The checks still run, and the GPU stays open |
| "Both conformance suites" on Windows | The platform suite and the backend suite, the latter with llama.cpp only. PRD section 4 says that MLX has no GPU build for Windows, and the project does not install it there |
| Which model? | The smallest in the catalog. The gate is about function. Speed belongs to G1 |
| "No change to policy" | Checked by searching the policy for names of operating systems |

## Marks are measured and proposed, never applied

The low, critical and recovery marks of all systems are starting values. WP-19 should calibrate them, but that needs real computers under real pressure. The final test measures them and proposes values. The shipped values stay until the owner changes them, for two reasons:

- One computer on one day says little about others. A mark that is too low cancels requests late, and one that is too high refuses work without need.
- The measurement stops at a floor to keep the computer safe. Where the system did not react before the floor, there is no evidence for a lower mark, only for the lack of a warning.

A change of the marks belongs in `pressure_marks()` of the platform, with the samples in `bench/results/`.

The thresholds of the stall counters on Linux are not proposed automatically. Filling memory without working on it causes few stalls, so it cannot show what a busy engine does. The counters are recorded for a person to read.

## Simulated pressure on a real platform

The demonstration needs pressure on demand. Real pressure would slow the whole computer and could not be repeated. The test therefore replaces only the level inside the real events. Their times, their source and all memory readings stay real.
